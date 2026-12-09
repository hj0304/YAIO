"""시즌별 리그 상수. 구단 합계(team_seasons)를 더해서 구한다."""

import pandas as pd

RUN_SB = 0.2  # 도루 하나의 득점 가치(FanGraphs wSB)

# 리그 상수에 쓰는 team_seasons 컬럼. 경기 수(g)도 쓴다
BATTING_TOTALS = ["rs", "pa", "ab", "h", "doubles", "triples", "hr", "sb", "cs", "bb", "ibb", "hbp", "sf"]
PITCHING_TOTALS = ["ra", "ip", "p_hr", "p_bb", "p_hbp", "p_so", "er"]


def league_constants(team_seasons: pd.DataFrame) -> pd.DataFrame:
    """시즌을 인덱스로 하는 리그 상수 표를 만든다.

    wOBA 가중치는 Tom Tango의 방식이다. 아웃당 득점에서 사건별 득점 가치를 정하고,
    리그 wOBA가 리그 출루율과 같아지도록 맞춘다. 쓰는 컬럼에 빈칸이 있는 시즌은 그 컬럼에서 나오는 상수가 NaN이다.
    """
    columns = ["g", *BATTING_TOTALS, *PITCHING_TOTALS]
    t = team_seasons.groupby("season")[columns].agg(lambda column: column.sum(skipna=False))
    singles = t.h - t.doubles - t.triples - t.hr
    walks = t.bb - t.ibb
    runs_per_out = t.rs / (t.ip * 3)

    run = {"bb": runs_per_out + 0.14}
    run["hbp"] = run["bb"] + 0.025
    run["1b"] = run["bb"] + 0.155
    run["2b"] = run["1b"] + 0.3
    run["3b"] = run["2b"] + 0.27
    run["hr"] = 1.4
    batting_runs = (
        run["bb"] * walks + run["hbp"] * t.hbp + run["1b"] * singles
        + run["2b"] * t.doubles + run["3b"] * t.triples + run["hr"] * t.hr
    )
    on_base = walks + t.hbp + t.h
    run_minus = batting_runs / (t.ab - t.h + t.sf)
    scale = 1 / (batting_runs / on_base + run_minus)

    lg = pd.DataFrame({f"w_{event}": (value + run_minus) * scale for event, value in run.items()})
    lg["woba_scale"] = scale
    lg["lg_woba"] = on_base / (t.ab + walks + t.hbp + t.sf)
    lg["run_cs"] = -(2 * runs_per_out + 0.075)
    lg["lg_wsb"] = (t.sb * RUN_SB + t.cs * lg.run_cs) / (singles + walks + t.hbp)
    lg["lg_era"] = t.er * 9 / t.ip
    lg["lg_ra9"] = t.ra * 9 / t.ip
    lg["c_fip"] = lg.lg_era - (13 * t.p_hr + 3 * (t.p_bb + t.p_hbp) - 2 * t.p_so) / t.ip
    lg["rpw"] = 9 * (t.rs / t.ip) * 1.5 + 3  # 1승에 필요한 득점
    lg["lg_pa"] = t.pa
    lg["lg_games"] = t.g / 2
    return lg
