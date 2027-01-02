"""공식 리그 전원 기록으로 시즌의 타석당 타격 득점 조정량을 구한다."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .league import league_constants
from .value import batter_values

FIELDS = [
    "pa",
    "ab",
    "h",
    "doubles",
    "triples",
    "hr",
    "bb",
    "ibb",
    "hbp",
    "so",
    "sh",
    "sf",
]


def read_hitters(folder, season):
    def read(number):
        path = folder / f"{season}_HitterBasic_Basic{number}.json"
        frame = pd.DataFrame(json.loads(path.read_text(encoding="utf8"))).set_index(
            "pid"
        )
        if not frame.index.is_unique or frame.index.isna().any():
            raise ValueError(f"{season} 공식 타격표 선수 번호 중복 또는 누락")
        return frame

    a, b = read(1), read(2)
    if not a.index.sort_values().equals(b.index.sort_values()):
        raise ValueError(f"{season} 타격 기본표의 선수 목록 불일치")
    raw = (
        a.join(b[["BB", "IBB", "HBP", "SO"]])
        .rename(columns={"2B": "doubles", "3B": "triples", "SAC": "sh"})
        .rename(columns=str.lower)
    )
    return raw[FIELDS].astype(int).assign(season=season).reset_index()


def adjustments(teams, hitters):
    """전체 선수의 타석 합계가 구단 기록과 맞아야 한다. 부분 표본에서 재추정하지 않는다."""
    lg = league_constants(teams.drop(columns="bat_adjust_per_pa", errors="ignore"))
    if (
        hitters.duplicated(["season", "pid"]).any()
        or hitters[["pid", "season", *FIELDS]].isna().any().any()
    ):
        raise ValueError("전체 타자 기록 중복 또는 누락")
    totals = hitters.groupby("season")[FIELDS].sum()
    ref = teams.groupby("season")[FIELDS].sum(min_count=1)
    if not totals.index.equals(ref.index) or not totals.eq(ref).all().all():
        raise ValueError("선수·구단 시즌별 타격 합계 불일치")
    if not (lg.lg_pa > 0).all():
        raise ValueError("리그 타석 합계 오류")
    # 타격 득점만 사용한다. 수비·도루 정보는 계산에 필요하지 않다.
    frame = batter_values(hitters.assign(pos="", sb=0), lg)
    if not np.isfinite(frame.bat_runs).all():
        raise ValueError("타격 득점을 계산할 수 없는 기록")
    residual = frame.groupby("season").bat_runs.sum()
    return (-residual / lg.lg_pa).rename("bat_adjust_per_pa")


def attach_adjustments(teams, folder):
    root = Path(folder) / "official_review" / "kbo"
    if teams.empty or not any(root.glob("*_HitterBasic_Basic[12].json")):
        return teams
    years = sorted(teams.season.unique())
    hitters = pd.concat([read_hitters(root, y) for y in years], ignore_index=True)
    roster = Path(folder) / "position_usage.csv"
    if roster.is_file():
        keys = ["season", "pid"]
        expected = pd.read_csv(roster, usecols=keys, dtype={"pid": str})
        matched = expected.merge(
            hitters[keys], how="outer", validate="1:1", indicator=True
        )
        if not matched["_merge"].eq("both").all():
            raise ValueError("공식 타격표와 포지션 출장표의 시즌·선수 목록 불일치")
    return teams.join(adjustments(teams, hitters), on="season", validate="many_to_one")
