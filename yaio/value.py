"""선수 가치 지표. 공개 기본 기록만으로 구하는 야구 가치(타자 oWAR · 투수 차등 혼합 WAR)다.

FanGraphs WAR 계산식을 바탕으로 KBO 데이터에서 검증된 보정만 반영한다.
- 타자(oWAR, 공격 WAR): 타격(wRAA) + 도루(wSB) + 포지션 보정 + 대체 수준 득점이다. 개인 수비 지표와 구장 보정은 넣지 않고,
  수비 이닝과 DH 선발을 반영하고 시즌별 리그 출장량 가중평균을 뺀다. 출장량 자료가 없는 입력은 기존 타석 비례 방식을 쓴다.
- 투수: 이닝 표본 크기에 맞춰 선발은 FIP 70% + 실점(RA9) 30%, 구원은 FIP 80% + 실점(RA9) 20%를 차등 혼합하고(실점이 없으면 FIP만 사용),
  세이브·홀드가 기록된 구원 등판 비중에는 평균 대비 초과 억제 가치에 세이브·홀드 기반 레버리지 배수((1 + gmLI) / 2)를 곱한다.
"""

import numpy as np
import pandas as pd

from .league import RUN_SB
from .positions import POSITION_RUNS

# 등판당 이닝. 구원 등판과 선발 등판의 평균으로, gs가 빈 줄의 선발 비율을 추정할 때 쓴다
RELIEF_IP, START_IP = 1.1, 5.5
# 162경기 풀타임 기준 타석(144경기 600타석일 때 600 / 675 = 144 / 162)
FULL_PA = 675.0

# 이 칸이 하나라도 비면 그 시즌의 가치를 구하지 못한다
INPUTS = {
    "batting_seasons": ["g", "ab", "h", "doubles", "triples", "hr", "bb"],
    "pitching_seasons": ["g", "ip", "hr", "bb", "so"],
}

# 162경기 수비 기준 포지션 보정(FanGraphs). 전 경기 지명타자 리그의 9포지션 평균(-17.5 / 9)을 되돌려 영점을 맞춘다
DH_OFFSET = -sum(POSITION_RUNS.values()) / len(POSITION_RUNS)

STARTER_FIP_WEIGHT, RELIEVER_FIP_WEIGHT = 0.70, 0.80
NEUTRAL_SH_RATE = 0.30 / 1.45  # 추정 gmLI(0.70 + 1.45 * rate)가 중립(1.0)이 되는 구원 등판당 세이브·홀드 비율


def add_batter_war(df: pd.DataFrame) -> pd.DataFrame:
    """woba, pa, g, pos, sb_runs와 리그 상수가 있는 표에 타자 oWAR과 그 구성 요소를 붙인다."""
    df["bat_runs"] = (df.woba - df.lg_woba) / df.woba_scale * df.pa
    if "woba_den" in df:
        # 희생번트만 있는 경우 등은 wOBA를 정의하지 않고 조정 전 타격 기여만 0으로 둔다.
        df.loc[df.woba_den.eq(0) & df.lg_woba.notna(), "bat_runs"] = 0.0
    df["pos_runs"] = df.pos.map(POSITION_RUNS).astype(float).add(DH_OFFSET).fillna(0.0) * (df.pa / FULL_PA)
    if "role_runs" in df:
        df["pos_runs"] = df.role_runs.fillna(df.pos_runs)
        # 수비만 소화한 선수는 분모가 없는 wOBA를 만들지 않고 타격 득점만 0으로 둔다.
        df.loc[df.role_runs.notna() & df.pa.eq(0), "bat_runs"] = 0.0
    df["bat_runs_raw"] = df.bat_runs
    df["bat_adjust"] = df.get("bat_adjust_per_pa", 0.0) * df.pa
    df["bat_runs"] = df.bat_runs_raw + df.bat_adjust
    df["repl_runs"] = 570 * (df.lg_games / 2430) * (df.rpw / df.lg_pa) * df.pa
    df["war"] = (df.bat_runs + df.sb_runs + df.pos_runs + df.repl_runs) / df.rpw
    return df


def batter_values(batting: pd.DataFrame, league: pd.DataFrame) -> pd.DataFrame:
    """batting_seasons 한 줄마다 wOBA와 oWAR을 붙인다. 리그 상수가 없는 시즌은 NaN이다."""
    df = batting.join(league, on="season")
    filled = df.reindex(columns=["ibb", "hbp", "sf", "cs", "sh"]).fillna(0)
    ibb, hbp, sf, cs, sh = (filled[column] for column in filled)
    reconstructed = df.ab + df.bb + hbp + sh + sf + df.get("interference", 0)
    df["pa"] = df.pa.fillna(reconstructed)
    singles = df.h - df.doubles - df.triples - df.hr
    walks = df.bb - ibb
    df["woba_den"] = df.ab + walks + sf + hbp
    df["woba"] = (
        df.w_bb * walks + df.w_hbp * hbp + df.w_1b * singles
        + df.w_2b * df.doubles + df.w_3b * df.triples + df.w_hr * df.hr
    ) / df.woba_den.where(df.woba_den > 0)
    df["sb_runs"] = df.sb.fillna(0) * RUN_SB + cs * df.run_cs - df.lg_wsb * (singles + walks + hbp)
    return add_batter_war(df)


def add_pitcher_war(df: pd.DataFrame) -> pd.DataFrame:
    """fipr9, ip, g, gs(선택: r, sv, hld)와 리그 상수가 있는 표에 투수 WAR을 붙인다."""
    ip_per_game = df.ip / df.g
    start_share = (df.gs / df.g).clip(0.0, 1.0)
    fip_weight = RELIEVER_FIP_WEIGHT - (RELIEVER_FIP_WEIGHT - STARTER_FIP_WEIGHT) * start_share
    if "r" in df.columns:
        ra9 = df["r"] * 9.0 / df.ip
        run_rate = pd.Series(np.where(df["r"].notna(), fip_weight * df.fipr9 + (1.0 - fip_weight) * ra9, df.fipr9), index=df.index)
    else:
        run_rate = df.fipr9

    runs_per_win = (((18 - ip_per_game) * df.lg_ra9 + ip_per_game * run_rate) / 18 + 2) * 1.5
    replacement = 0.03 * (1 - start_share) + 0.12 * start_share  # 경기당 승, 구원 0.03과 선발 0.12
    waa_per9 = (df.lg_ra9 - run_rate) / runs_per_win

    if "sv" in df.columns or "hld" in df.columns:
        sv = df["sv"] if "sv" in df.columns else pd.Series(np.nan, index=df.index)
        hld = df["hld"] if "hld" in df.columns else pd.Series(np.nan, index=df.index)
        has_sh = sv.notna() | hld.notna()
        gr = (df.g - df.gs).clip(lower=1.0)
        sh_rate = ((1.15 * sv.fillna(0.0) + 0.95 * hld.fillna(0.0)) / gr).clip(0.0, 1.0)
        rel_mult = (1.0 + 0.70 + 1.45 * sh_rate) / 2.0
        leverage = np.where(has_sh, start_share + (1.0 - start_share) * rel_mult, 1.0)
    else:
        leverage = 1.0

    df["war"] = (waa_per9 * leverage + replacement) * df.ip / 9
    return df


def pitcher_values(pitching: pd.DataFrame, league: pd.DataFrame) -> pd.DataFrame:
    """pitching_seasons 한 줄마다 FIP와 WAR을 붙인다. 리그 상수가 없는 시즌은 NaN이다."""
    df = pitching.join(league, on="season")
    start_share = ((df.ip / df.g - RELIEF_IP) / (START_IP - RELIEF_IP)).clip(0, 1)
    df["gs"] = df.gs.fillna(start_share * df.g)
    df["fip"] = (13 * df.hr + 3 * (df.bb + df.hbp.fillna(0)) - 2 * df.so) / df.ip + df.c_fip
    df["fipr9"] = df.fip + df.lg_ra9 - df.lg_era  # 자책점 기준인 FIP를 실점 기준으로 옮긴다
    return add_pitcher_war(df)
