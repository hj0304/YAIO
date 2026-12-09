"""다음 시즌 성적 예측. Tom Tango의 Marcel 방식이다.

최근 세 시즌을 가중 평균하고, 표본이 적을수록 리그 평균 쪽으로 당기고, 나이로 보정한다.
타자는 리그 대비 wOBA, 투수는 리그 대비 FIP(실점 기준)를 예측한 뒤 WAR로 바꾼다.
"""

import numpy as np
import pandas as pd

from .value import INPUTS, add_batter_war, add_pitcher_war

BATTER_WEIGHTS = (5, 4, 3)  # 직전 시즌부터
PITCHER_WEIGHTS = (3, 2, 1)
REGRESSION_PA = 1200  # 리그 평균 타석을 이만큼 섞는다(가중 타석 기준)
# Marcel 원문에는 투수 쪽 값이 따로 없다. 타자의 1200타석을 이닝당 타자 약 4.3명으로 환산한 가정이다.
REGRESSION_IP = 280


def age_factor(age):
    """29세보다 한 살 어릴 때마다 +0.6%, 많을 때마다 -0.3%."""
    return 1 + (29 - age) * np.where(age < 29, 0.006, 0.003)


def _recent(values: pd.DataFrame, season: int, weights, playing_time: str, rate: str, inputs: list[str]) -> pd.DataFrame:
    """예측 시즌 직전 세 시즌의 기록에 시즌 가중치(w)와 직전 두 시즌 출장량(t1, t2)을 붙인다.

    출장이 없거나 리그 상수가 없어 rate를 구하지 못한 시즌은 뺀다.
    직전 시즌 줄에 가치 계산에 쓰는 칸(inputs)이 빈 선수는 통째로 뺀다. 그 시즌을 결장으로 보면 출장량이 크게 줄기 때문이다.
    """
    window = values[values.season.between(season - len(weights), season - 1)]
    blank = window[window.columns.intersection(inputs)].isna().any(axis=1)
    unknown = window[(window.season == season - 1) & blank].player_id
    df = window[(window[playing_time] > 0) & window[rate].notna() & ~window.player_id.isin(unknown)].copy()
    df["w"] = df.season.map({season - 1 - back: weight for back, weight in enumerate(weights)}) * df[playing_time]
    df["t1"] = df[playing_time].where(df.season == season - 1, 0)
    df["t2"] = df[playing_time].where(df.season == season - 2, 0)
    return df.sort_values("season")


def _frame(index, season: int, players: pd.DataFrame, league: pd.DataFrame) -> pd.DataFrame:
    """선수별 예측 표의 틀. 나이와 직전 시즌 리그 상수를 채운다."""
    out = pd.DataFrame({"season": season}, index=index)
    birth_year = players.set_index("player_id").birth_date.str[:4].astype(float)
    out["age"] = season - birth_year.reindex(index)
    return out.assign(**league.loc[season - 1])


def project_batters(values: pd.DataFrame, players: pd.DataFrame, league: pd.DataFrame, season: int) -> pd.DataFrame:
    """batter_values 결과로 season 시즌 타자 성적과 WAR을 예측한다. 인덱스는 player_id다."""
    df = _recent(values, season, BATTER_WEIGHTS, "pa", "woba", INPUTS["batting_seasons"])
    df["ratio"] = df.w * df.woba / df.lg_woba
    df["sb"] = df.w / df.pa * df.sb_runs
    s = df.groupby("player_id").agg(
        w=("w", "sum"), ratio=("ratio", "sum"), sb=("sb", "sum"), t1=("t1", "sum"), t2=("t2", "sum"),
        pa=("pa", "sum"), g=("g", "sum"), pos=("pos", "last"),
    )
    out = _frame(s.index, season, players, league)
    out["pa"] = 0.5 * s.t1 + 0.1 * s.t2 + 200
    out["woba"] = (s.ratio + REGRESSION_PA) / (s.w + REGRESSION_PA) * age_factor(out.age) * out.lg_woba
    out["sb_runs"] = s.sb / (s.w + REGRESSION_PA) * out.pa
    out["g"] = out.pa * s.g / s.pa
    out["pos"] = s.pos
    return add_batter_war(out)


def project_pitchers(values: pd.DataFrame, players: pd.DataFrame, league: pd.DataFrame, season: int) -> pd.DataFrame:
    """pitcher_values 결과로 season 시즌 투수 성적과 WAR을 예측한다. 인덱스는 player_id다."""
    df = _recent(values, season, PITCHER_WEIGHTS, "ip", "fipr9", INPUTS["pitching_seasons"])
    df["ratio"] = df.w * df.fipr9 / df.lg_ra9
    s = df.groupby("player_id").agg(
        w=("w", "sum"), ratio=("ratio", "sum"), t1=("t1", "sum"), t2=("t2", "sum"),
        ip=("ip", "sum"), g=("g", "sum"), gs=("gs", "sum"),
    )
    start_share = s.gs / s.g
    out = _frame(s.index, season, players, league)
    out["ip"] = 0.5 * s.t1 + 0.1 * s.t2 + 25 + 35 * start_share  # 구원 25이닝, 선발 60이닝을 더한다
    # FIP는 낮을수록 좋으므로 나이 보정을 나눈다
    out["fipr9"] = (s.ratio + REGRESSION_IP) / (s.w + REGRESSION_IP) / age_factor(out.age) * out.lg_ra9
    out["g"] = out.ip * s.g / s.ip
    out["gs"] = out.g * start_share
    return add_pitcher_war(out)


def backtest_projections(batters, pitchers, players: pd.DataFrame, league: pd.DataFrame) -> pd.DataFrame:
    """시즌마다 예측 WAR과 "직전 시즌 WAR 그대로" 기준선을 실제 WAR과 비교한다.

    그 시즌과 직전 시즌에 모두 기록이 있는 선수만 센다. 열은 season, role, players, mae_marcel, mae_naive다.
    """
    rows = []
    for role, values, project in [("타자", batters, project_batters), ("투수", pitchers, project_pitchers)]:
        actual = {season: group.set_index("player_id").war for season, group in values.groupby("season")}
        for season in sorted(actual):
            if season - 1 not in actual or season - 1 not in league.index:
                continue
            projected = project(values, players, league, season).war
            table = pd.DataFrame({"actual": actual[season], "marcel": projected, "naive": actual[season - 1]}).dropna()
            if len(table):
                rows.append({
                    "season": season,
                    "role": role,
                    "players": len(table),
                    "mae_marcel": (table.marcel - table.actual).abs().mean(),
                    "mae_naive": (table.naive - table.actual).abs().mean(),
                })
    return pd.DataFrame(rows, columns=["season", "role", "players", "mae_marcel", "mae_naive"])
