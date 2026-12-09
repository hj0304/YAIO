"""선수 가치 지표. 기본 기록만으로 구하는 WAR 근사치다.

FanGraphs의 WAR 계산식을 따르되 가진 기록으로 구할 수 없는 항목은 뺐다.
- 타자: 수비 득점, 도루 외 주루, 구장 보정이 없다.
- 투수: FIP 기반이다. 구장 보정, 구원 투수의 레버리지 보정, 리그 합계 보정이 없다.

선수별 통산 기록 표에는 타석과 선발 경기 수가 없는 경우가 많다. 그 칸이 비어 있으면 다른 칸으로 추정한다.
- 타석: 타수 + 볼넷 + 사구 + 희생번트 + 희생플라이. 희생타까지 비어 있으면 실제보다 2%쯤 적게 나온다.
- 선발 경기 수: 등판당 이닝으로 선발 비율을 추정한다.
"""

import pandas as pd

from .league import RUN_SB

# 포지션 보정. 162경기 수비 기준 득점(FanGraphs).
# 등판당 이닝. 구원 등판과 선발 등판의 평균으로, gs가 빈 줄의 선발 비율을 추정할 때 쓴다
RELIEF_IP, START_IP = 1.1, 5.5

# 이 칸이 하나라도 비면 그 시즌의 가치를 구하지 못한다
INPUTS = {
    "batting_seasons": ["g", "ab", "h", "doubles", "triples", "hr", "bb"],
    "pitching_seasons": ["g", "ip", "hr", "bb", "so"],
}

POSITION_RUNS = {"C": 12.5, "1B": -12.5, "2B": 2.5, "3B": 2.5, "SS": 7.5, "LF": -7.5, "CF": 2.5, "RF": -7.5, "DH": -17.5}


def add_batter_war(df: pd.DataFrame) -> pd.DataFrame:
    """woba, pa, g, pos, sb_runs와 리그 상수가 있는 표에 WAR과 그 구성 요소를 붙인다."""
    df["bat_runs"] = (df.woba - df.lg_woba) / df.woba_scale * df.pa
    df["pos_runs"] = df.pos.map(POSITION_RUNS).astype(float).fillna(0) * df.g / 162
    df["repl_runs"] = 570 * (df.lg_games / 2430) * (df.rpw / df.lg_pa) * df.pa
    df["war"] = (df.bat_runs + df.sb_runs + df.pos_runs + df.repl_runs) / df.rpw
    return df


def batter_values(batting: pd.DataFrame, league: pd.DataFrame) -> pd.DataFrame:
    """batting_seasons 한 줄마다 wOBA와 WAR을 붙인다. 리그 상수가 없는 시즌은 NaN이다."""
    df = batting.join(league, on="season")
    filled = df.reindex(columns=["ibb", "hbp", "sf", "cs", "sh"]).fillna(0)
    ibb, hbp, sf, cs, sh = (filled[column] for column in filled)
    df["pa"] = df.pa.fillna(df.ab + df.bb + hbp + sh + sf)
    singles = df.h - df.doubles - df.triples - df.hr
    walks = df.bb - ibb
    df["woba"] = (
        df.w_bb * walks + df.w_hbp * hbp + df.w_1b * singles
        + df.w_2b * df.doubles + df.w_3b * df.triples + df.w_hr * df.hr
    ) / (df.ab + walks + sf + hbp)
    df["sb_runs"] = df.sb.fillna(0) * RUN_SB + cs * df.run_cs - df.lg_wsb * (singles + walks + hbp)
    return add_batter_war(df)


def add_pitcher_war(df: pd.DataFrame) -> pd.DataFrame:
    """fipr9, ip, g, gs와 리그 상수가 있는 표에 WAR을 붙인다."""
    ip_per_game = df.ip / df.g
    runs_per_win = (((18 - ip_per_game) * df.lg_ra9 + ip_per_game * df.fipr9) / 18 + 2) * 1.5
    start_share = df.gs / df.g
    replacement = 0.03 * (1 - start_share) + 0.12 * start_share  # 경기당 승, 구원 0.03과 선발 0.12
    df["war"] = ((df.lg_ra9 - df.fipr9) / runs_per_win + replacement) * df.ip / 9
    return df


def pitcher_values(pitching: pd.DataFrame, league: pd.DataFrame) -> pd.DataFrame:
    """pitching_seasons 한 줄마다 FIP와 WAR을 붙인다. 리그 상수가 없는 시즌은 NaN이다."""
    df = pitching.join(league, on="season")
    start_share = ((df.ip / df.g - RELIEF_IP) / (START_IP - RELIEF_IP)).clip(0, 1)
    df["gs"] = df.gs.fillna(start_share * df.g)
    df["fip"] = (13 * df.hr + 3 * (df.bb + df.hbp.fillna(0)) - 2 * df.so) / df.ip + df.c_fip
    df["fipr9"] = df.fip + df.lg_ra9 - df.lg_era  # 자책점 기준인 FIP를 실점 기준으로 옮긴다
    return add_pitcher_war(df)
