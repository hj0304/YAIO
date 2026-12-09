import pandas as pd
import pytest

from conftest import make_team_seasons
from yaio.standings import apply_fa_moves, backtest_baseline, baseline_win_pct, pythagorean, simulate_season

TEAMS = [f"구단{i}" for i in range(10)]


def test_pythagorean():
    assert pythagorean(700, 700) == pytest.approx(0.5)
    assert pythagorean(800, 700) == pytest.approx(800**1.83 / (800**1.83 + 700**1.83))
    assert pythagorean(800, 700) > 0.5 > pythagorean(700, 800)


def test_equal_teams_split_everything_evenly():
    result = simulate_season(pd.Series(0.5, index=TEAMS), seed=0)
    assert result.mean_wins.sum() == pytest.approx(720)  # 구단당 144경기, 무승부 없음
    assert result.mean_wins.tolist() == pytest.approx([72] * 10, abs=0.5)
    assert result.mean_rank.tolist() == pytest.approx([5.5] * 10, abs=0.2)
    assert result.p_first.tolist() == pytest.approx([0.1] * 10, abs=0.02)
    assert result.p_postseason.tolist() == pytest.approx([0.5] * 10, abs=0.03)
    assert result.p_first.sum() == pytest.approx(1)
    ranks = result.filter(like="p_rank_")  # 순위 분포: 구단마다, 순위마다 합이 1이다
    assert ranks.shape == (10, 10) and ranks.p_rank_1.equals(result.p_first)
    assert ranks.sum(axis=0).tolist() == pytest.approx([1] * 10) and ranks.sum(axis=1).tolist() == pytest.approx([1] * 10)
    assert ranks.loc[:, "p_rank_1":"p_rank_5"].sum(axis=1).tolist() == pytest.approx(result.p_postseason.tolist())


def test_stronger_team_wins_more_often():
    strength = pd.Series([0.60, 0.55] + [0.48] * 8, index=TEAMS)
    result = simulate_season(strength, seed=0)
    assert result.p_first.idxmax() == "구단0"
    assert result.mean_wins["구단0"] > result.mean_wins["구단1"] > result.mean_wins["구단2"]
    assert result.mean_rank["구단0"] < result.mean_rank["구단1"] < result.mean_rank["구단2"]
    assert result.p_postseason["구단0"] > 0.9


def test_same_seed_gives_same_result():
    strength = pd.Series([0.55, 0.5, 0.45], index=["가", "나", "다"])
    first = simulate_season(strength, n_sims=500, seed=7)
    pd.testing.assert_frame_equal(first, simulate_season(strength, n_sims=500, seed=7))


def test_baseline_uses_previous_season_and_current_team_name():
    teams = make_team_seasons([2020], teams=("SK", "두산"))
    teams.loc[teams.team == "SK", ["rs", "ra"]] = [800, 700]
    predicted = baseline_win_pct(teams, 2021)
    assert predicted.index.tolist() == ["SSG", "두산"]
    assert predicted["SSG"] == pytest.approx(0.5 + 0.5 * (pythagorean(800, 700) - 0.5))
    assert predicted["두산"] == pytest.approx(0.5)


def test_baseline_starts_from_the_actual_record_when_runs_are_blank():
    teams = make_team_seasons([2020], teams=("SK", "두산"))
    teams.loc[teams.team == "SK", ["rs", "ra", "w", "l"]] = [None, None, 90, 54]
    predicted = baseline_win_pct(teams, 2021)
    assert predicted["SSG"] == pytest.approx(0.5 + 0.5 * (90 / 144 - 0.5))
    assert predicted["두산"] == pytest.approx(0.5)


def test_fa_moves_shift_wins_between_teams():
    strength = pd.Series(0.5, index=["SSG", "두산", "LG"])
    contracts = pd.DataFrame(dict(
        prev_team=["SK", "두산", "LG", "LG"],
        new_team=["두산", "LG", "LG", "SSG"],
        result=["이적", "사인앤트레이드", "잔류", "이적"],
        proj_war=[3.6, 1.44, 5.0, None],  # 잔류와 예측 WAR이 없는 선수는 세지 않는다
    ))
    moves = apply_fa_moves(strength, contracts)
    assert moves.fa_net_war.tolist() == pytest.approx([-3.6, 3.6 - 1.44, 1.44])
    assert moves.win_pct.tolist() == pytest.approx([0.5 - 0.025, 0.5 + 0.015, 0.5 + 0.01])
    assert moves.fa_net_war.sum() == pytest.approx(0)


def test_baseline_backtest_compares_with_actual_record():
    teams = make_team_seasons([2020, 2021], teams=("SK", "두산", "신생"))
    teams = teams[~((teams.season == 2020) & (teams.team == "신생"))].copy()
    teams.loc[teams.team == "SK", "team"] = ["SK", "SSG"]
    teams.loc[teams.team.isin(["SK", "SSG"]), ["rs", "ra", "w", "l"]] = [800, 700, 82, 60]
    teams.loc[teams.team == "두산", ["rs", "ra", "w", "l"]] = [700, 800, 60, 82]
    report = backtest_baseline(teams)
    assert report.season.tolist() == [2021]
    assert report.rank_corr[0] == pytest.approx(1)
    expected = 0.5 + 0.5 * (pythagorean(800, 700) - 0.5)
    errors = [abs(expected - 82 / 142), abs(1 - expected - 60 / 142), abs(0.5 - 72 / 142)]
    assert report.mae_win_pct[0] == pytest.approx(sum(errors) / 3)
    # 직전 시즌 승률 그대로: SSG와 두산은 맞고 신생 구단만 5할로 틀린다
    assert report.mae_naive[0] == pytest.approx(abs(0.5 - 72 / 142) / 3)
