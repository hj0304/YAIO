"""리그 전원의 포지션별 출장량으로 시즌별 평균을 뺀다. 선수 표를 자르기 전에 수행한다."""

from pathlib import Path

import numpy as np
import pandas as pd

from .data import parse_ip, read_raw

POSITION_RUNS = {
    "C": 12.5,
    "1B": -12.5,
    "2B": 2.5,
    "3B": 2.5,
    "SS": 7.5,
    "LF": -7.5,
    "CF": 2.5,
    "RF": -7.5,
    "DH": -17.5,
}
FIELD = tuple(p for p in POSITION_RUNS if p != "DH")
FULL_GAMES = 162
OUTS_PER_GAME = 27
USAGE = "position_usage"


def validate_usage(usage, teams):
    if (
        usage.empty
        or usage.duplicated(["season", "pid"]).any()
        or usage.pid.eq("").any()
    ):
        raise ValueError("포지션 출장량의 시즌·선수 번호 누락 또는 중복")
    counts = usage[["games", *POSITION_RUNS]]
    if (
        not np.isfinite(counts).all().all()
        or (counts < 0).any().any()
        or (counts % 1 != 0).any().any()
        or (usage.DH > usage.games).any()
    ):
        raise ValueError("수비 아웃 또는 지명타자 선발 수 오류")
    reference = (
        teams.assign(
            season=teams.season.astype(int),
            g=teams.g.astype(int),
            outs=teams.ip.map(lambda x: round(3 * parse_ip(x))),
        )
        .groupby("season")[["outs", "g"]]
        .sum()
    )
    sums = usage.groupby("season")[list(POSITION_RUNS)].sum()
    if not sums.index.equals(reference.index) or not sums.DH.eq(reference.g).all():
        raise ValueError("시즌 누락 또는 리그 팀 경기 합계와 DH 선발 수 불일치")
    # 공식 수비 표와 구단 투구 표에서 확인한 차이만 허용한다. 원자료가 정정되어 0이 된 경우도 허용한다.
    diff = sums[list(FIELD)].sub(reference.outs, axis=0)
    for (year, pos), delta in diff.stack().items():
        if delta and not (
            (year == 2008 and pos == "CF" and delta == 2)
            or (year == 2011 and delta == 1)
        ):
            raise ValueError(f"{year} {pos} 리그 수비 아웃 수 차이 {delta}")


def position_values(usage):
    """수비 4,374아웃과 지명타자 선발 162경기를 각각 계수 1단위로 본다."""
    w = usage[list(POSITION_RUNS)].astype(float)
    w[list(FIELD)] /= OUTS_PER_GAME
    w /= FULL_GAMES
    exposure = w.sum(axis=1)
    gross = w.dot(pd.Series(POSITION_RUNS))
    season = usage.season
    total = exposure.groupby(season).transform("sum")
    if (total <= 0).any():
        raise ValueError("리그 출장량이 0인 시즌")
    mean = gross.groupby(season).transform("sum") / total
    runs = gross - mean * exposure
    if not np.allclose(runs.groupby(season).sum(), 0, atol=1e-9):
        raise ValueError("포지션 보정 영점 불일치")
    return usage.assign(
        pos_weight=exposure, pos_gross=gross, pos_mean=mean, role_runs=runs
    )


def attach_positions(batting, folder, *, roster=False):
    """공식 자료가 있는 경우 시즌별 리그 평균을 먼저 계산한 뒤 선수의 기록을 붙인다."""
    if not (Path(folder) / f"{USAGE}.csv").is_file():
        return batting
    usage = read_raw(USAGE, folder)
    for field in ["season", "games", *POSITION_RUNS]:
        usage[field] = pd.to_numeric(usage[field], errors="raise")
    validate_usage(usage, read_raw("team_seasons", folder))
    values = position_values(usage)
    key = "pid" if roster else "player_id"
    if roster:
        batting = batting.assign(pid=batting.Id.astype(str))
    cols = [
        "season",
        key,
        "games",
        "DH",
        "pos_weight",
        "pos_gross",
        "pos_mean",
        "role_runs",
    ]
    positions = values.loc[values[key].ne(""), cols].rename(
        columns={"DH": "dh_starts", "games": "role_games"}
    )
    result = batting.join(
        positions.set_index(["season", key]), on=["season", key], validate="many_to_one"
    )
    covered = result.season.isin(usage.season)
    invalid = covered & (result.role_runs.isna() | result.role_games.ne(result.g))
    if invalid.any():
        raise ValueError(
            f"수비 기록 누락 또는 출장 경기 수 불일치 {result.loc[invalid, ['season', key]].head().to_dict('records')}"
        )
    return result.drop(columns=["pid"] if roster else [])
