"""시즌별 리그 상수. 구단 합계(team_seasons)를 더해서 구한다."""

import pandas as pd

RUN_SB = 0.2  # 도루 하나의 득점 가치(FanGraphs wSB)

# 리그 상수에 쓰는 team_seasons 컬럼. 경기 수(g)도 쓴다
BATTING_TOTALS = ["rs", "pa", "ab", "h", "doubles", "triples", "hr", "sb", "cs", "bb", "ibb", "hbp", "so", "sh", "sf"]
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
    if "bat_adjust_per_pa" in team_seasons:
        offsets = team_seasons.groupby("season").bat_adjust_per_pa
        if not offsets.nunique(dropna=False).eq(1).all() or offsets.first().isna().any():
            raise ValueError("시즌별 타격 영점 보정값 불일치")
        lg["bat_adjust_per_pa"] = offsets.first()
    lg["lg_games"] = t.g / 2
    # 성적 예측이 요소별로 쓰는 리그 평균. 타자는 타석당, 투수는 상대 타자당이다
    hits_in_play = t.h - t.hr
    lg["lg_bb"] = (walks + t.hbp) / t.pa
    lg["lg_so"] = t.so / t.pa
    lg["lg_hr"] = t.hr / t.pa
    lg["lg_babip"] = hits_in_play / (t.ab - t.so - t.hr + t.sf)
    lg["lg_xb"] = (t.doubles + t.triples) / hits_in_play
    lg["lg_hbp_share"] = t.hbp / (walks + t.hbp)
    lg["lg_triple_share"] = t.triples / (t.doubles + t.triples)
    lg["lg_ibb"] = t.ibb / t.pa
    lg["lg_sf"] = t.sf / t.pa
    lg["lg_sh"] = t.sh / t.pa
    lg["lg_p_hr"] = t.p_hr / t.pa
    lg["lg_p_bb"] = (t.p_bb + t.p_hbp) / t.pa
    lg["lg_p_so"] = t.p_so / t.pa
    lg["lg_tbf_ip"] = t.pa / t.ip
    return lg
