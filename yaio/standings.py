"""팀 순위 예측. 피타고리안 승률과 몬테카를로 시뮬레이션."""

import numpy as np
import pandas as pd

# 구단 이름이 바뀐 경우 현재 이름으로 잇는다. 쌍방울과 현대는 뒤를 이은 구단이 없다.
FRANCHISE = {"해태": "KIA", "OB": "두산", "SK": "SSG", "우리": "키움", "히어로즈": "키움", "넥센": "키움"}


def pythagorean(rs, ra, exponent: float = 1.83):
    """득점과 실점으로 기대 승률을 구한다."""
    return rs**exponent / (rs**exponent + ra**exponent)


def simulate_season(win_pct: pd.Series, n_sims: int = 10_000, games_per_pair: int = 16, seed=None) -> pd.DataFrame:
    """구단별 실력(승률)으로 한 시즌을 n_sims번 돌린다. 무승부는 없다고 본다.

    두 구단의 맞대결 승률은 log5로 구한다. 승수가 같으면 순위를 무작위로 가른다.
    p_rank_1, p_rank_2 …는 그 순위로 시즌을 마칠 확률이다.
    """
    rng = np.random.default_rng(seed)
    p = win_pct.to_numpy(dtype=float)
    wins = np.zeros((n_sims, len(p)))
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            p_i = p[i] * (1 - p[j]) / (p[i] * (1 - p[j]) + p[j] * (1 - p[i]))
            won = rng.binomial(games_per_pair, p_i, n_sims)
            wins[:, i] += won
            wins[:, j] += games_per_pair - won
    rank = (-(wins + rng.random(wins.shape))).argsort(axis=1).argsort(axis=1) + 1
    return pd.DataFrame({
        "mean_wins": wins.mean(axis=0),
        "mean_rank": rank.mean(axis=0),
        "p_first": (rank == 1).mean(axis=0),
        "p_postseason": (rank <= 5).mean(axis=0),  # 5위까지 포스트시즌
        **{f"p_rank_{k}": (rank == k).mean(axis=0) for k in range(1, len(p) + 1)},
    }, index=win_pct.index)


def _win_pct(rows: pd.DataFrame) -> pd.Series:
    """실제 승률. 인덱스는 현재 구단 이름이다."""
    return pd.Series((rows.w / (rows.w + rows.l)).to_numpy(), index=rows.team.replace(FRANCHISE).to_numpy())


def baseline_win_pct(team_seasons: pd.DataFrame, season: int, regress: float = 0.5) -> pd.Series:
    """직전 시즌 피타고리안 승률을 5할 쪽으로 regress만큼 당긴 값. 인덱스는 현재 구단 이름이다.

    득점과 실점이 아직 입력되지 않은 구단은 실제 승률에서 출발한다.
    """
    previous = team_seasons[team_seasons.season == season - 1]
    strength = pythagorean(previous.rs, previous.ra).fillna(previous.w / (previous.w + previous.l))
    expected = 0.5 + (1 - regress) * (strength - 0.5)
    return pd.Series(expected.to_numpy(), index=previous.team.replace(FRANCHISE).to_numpy())


def apply_fa_moves(win_pct: pd.Series, contracts: pd.DataFrame, games: int = 144) -> pd.DataFrame:
    """FA로 구단을 옮긴 선수의 예측 WAR만큼 구단 승률을 올리고 내린다. WAR 1을 1승으로 본다.

    contracts는 예측 WAR(proj_war)이 붙은 한 시장의 계약이다. 이적과 사인앤트레이드만 세고, 예측 WAR이 없는 선수는 뺀다.
    돌려주는 표의 열은 fa_net_war(구단별 순증 WAR)와 win_pct(반영한 승률)다.
    """
    moved = contracts[contracts.result.isin(["이적", "사인앤트레이드"])].dropna(subset=["proj_war"])
    gained = moved.groupby(moved.new_team.replace(FRANCHISE)).proj_war.sum()
    lost = moved.groupby(moved.prev_team.replace(FRANCHISE)).proj_war.sum()
    net = gained.reindex(win_pct.index, fill_value=0) - lost.reindex(win_pct.index, fill_value=0)
    return pd.DataFrame({"fa_net_war": net, "win_pct": win_pct + net / games})


def backtest_baseline(team_seasons: pd.DataFrame, regress: float = 0.5) -> pd.DataFrame:
    """시즌마다 baseline_win_pct 예측을 실제 승률과 비교한다. 직전 시즌이 없는 구단은 5할로 예측한다.

    mae_naive는 "직전 시즌 승률 그대로"라고 예측했을 때의 오차다.
    """
    rows = []
    for season in sorted(team_seasons.season.unique())[1:]:
        actual = _win_pct(team_seasons[team_seasons.season == season])
        naive = _win_pct(team_seasons[team_seasons.season == season - 1]).reindex(actual.index).fillna(0.5)
        predicted = baseline_win_pct(team_seasons, season, regress).reindex(actual.index).fillna(0.5)
        rows.append({
            "season": season,
            "mae_win_pct": (predicted - actual).abs().mean(),
            "mae_naive": (naive - actual).abs().mean(),
            "rank_corr": predicted.rank().corr(actual.rank()),  # 스피어먼 순위 상관
        })
    return pd.DataFrame(rows, columns=["season", "mae_win_pct", "mae_naive", "rank_corr"])
