"""다음 시즌 성적 예측. Tom Tango의 Marcel 방식이다.

최근 몇 시즌을 가중 평균하고, 표본이 적을수록 리그 평균 쪽으로 당기고, 나이로 보정한다.
타자는 리그 대비 wOBA, 투수는 리그 대비 FIP(실점 기준)를 예측한 뒤 WAR로 바꾼다.

상수의 출처는 Tom Tango의 "The 2004 Marcels"(tangotiger.net/archives/stud0346.shtml)다. MLB 기준 값이라
KBO 전체 선수의 2008~2026 기록으로 다시 시험했고, 2012~2019로 고른 값이 2020~2026에서도 나은 것만 바꿨다.
- 그대로 둔 것: 나이 보정, 투수 시즌 가중치. 바꿔도 오차가 1%도 줄지 않았다.
- 바꾼 것: 타자 시즌 가중치(세 시즌 5/4/3에서 네 시즌 5/4/3/2로)와 출장량 공식.
  원래 공식(타석 0.5/0.1/200, 이닝 0.5/0.1/25·60)은 KBO에서 출장량을 크게 잡았다.
- 바꾼 것: wOBA와 FIP를 통째로 예측하지 않고 요소별로 예측한다. 삼진과 볼넷은 선수 실력이 빨리 드러나고
  인플레이 타율과 피홈런은 운이 크게 끼어서, 리그 평균을 섞는 양이 요소마다 다르다.
  같은 자료로 그래디언트 부스팅과 릿지 회귀도 시험했지만 요소별 방식보다 낫지 않았다.
"""

import numpy as np
import pandas as pd

from .value import FULL_PA, INPUTS, NEUTRAL_SH_RATE, add_batter_war, add_pitcher_war

BATTER_WEIGHTS = (5, 4, 3, 2)  # 직전 시즌부터
PITCHER_WEIGHTS = (3, 2, 1)
REGRESSION_PA = 1200  # 도루 득점에 리그 평균 타석을 이만큼 섞는다(가중 타석 기준)
# 요소마다 리그 평균을 섞는 양(가중 기회 수). 운이 크게 끼는 요소일수록 많이 섞는다
BATTER_REGRESSION = {"bb": 600, "so": 150, "hr": 600, "babip": 2400, "xb": 300}
PITCHER_REGRESSION = {"hr": 2400, "bb": 300, "so": 300}
# 다음 시즌 출장량 = 직전 시즌 × 첫째 + 그 전 시즌 × 둘째 + 셋째. 투수는 선발 비율 × 넷째를 더한다
BATTER_PA = (0.70, 0.08, 58)
PITCHER_IP = (0.5, 0.02, 19, 31)  # 구원 19이닝, 선발 50이닝을 더한다


def age_factor(age):
    """29세보다 한 살 어릴 때마다 +0.6%, 많을 때마다 -0.3%."""
    return 1 + (29 - age) * np.where(age < 29, 0.006, 0.003)


def _recent(values: pd.DataFrame, season: int, weights, playing_time: str, rate: str, inputs: list[str]) -> pd.DataFrame:
    """예측 시즌 직전 몇 시즌(가중치 개수만큼)의 기록에 시즌 가중치(w)와 직전 두 시즌 출장량(t1, t2)을 붙인다.

    출장이 없거나 리그 상수가 없어 rate를 구하지 못한 시즌은 뺀다.
    직전 시즌 줄에 가치 계산에 쓰는 칸(inputs)이 빈 선수는 통째로 뺀다. 그 시즌을 결장으로 보면 출장량이 크게 줄기 때문이다.
    """
    window = values[values.season.between(season - len(weights), season - 1)]
    blank = window[window.columns.intersection(inputs)].isna().any(axis=1)
    unknown = window[(window.season == season - 1) & blank].player_id
    df = window[(window[playing_time] > 0) & window[rate].notna() & ~window.player_id.isin(unknown)].copy()
    df["season_weight"] = df.season.map({season - 1 - back: weight for back, weight in enumerate(weights)})
    df["w"] = df.season_weight * df[playing_time]
    df["t1"] = df[playing_time].where(df.season == season - 1, 0)
    df["t2"] = df[playing_time].where(df.season == season - 2, 0)
    return df.sort_values("season")


def _frame(index, season: int, players: pd.DataFrame, league: pd.DataFrame) -> pd.DataFrame:
    """선수별 예측 표의 틀. 나이와 직전 시즌 리그 상수를 채운다."""
    out = pd.DataFrame({"season": season}, index=index)
    birth_year = players.set_index("player_id").birth_date.str[:4].astype(float)
    out["age"] = season - birth_year.reindex(index)
    return out.assign(**league.loc[season - 1])


def _blend(df: pd.DataFrame, parts: dict, regression: dict, prefix: str) -> pd.DataFrame:
    """요소마다 리그 대비 비율을 구한다. 시즌 가중치로 평균하고 리그 평균(비율 1)을 regression만큼 섞는다.

    parts는 요소 이름에서 (횟수, 기회)로 가는 표다. 리그 평균은 그 시즌 줄의 prefix + 이름 칸이다.
    """
    sums = {}
    for name, (count, chances) in parts.items():
        sums[name] = df.season_weight * count / df[prefix + name]
        sums[name + "_chances"] = df.season_weight * chances
    s = pd.DataFrame(sums).groupby(df.player_id).sum()
    return pd.DataFrame({name: (s[name] + amount) / (s[name + "_chances"] + amount) for name, amount in regression.items()})


def project_batters(values: pd.DataFrame, players: pd.DataFrame, league: pd.DataFrame, season: int) -> pd.DataFrame:
    """batter_values 결과로 season 시즌 타자 성적과 WAR을 예측한다. 인덱스는 player_id다.

    볼넷, 삼진, 홈런, 인플레이 타율, 장타 비율을 따로 예측한 뒤 타석당 기록으로 되돌려 wOBA를 구한다.
    """
    df = _recent(values, season, BATTER_WEIGHTS, "pa", "woba", INPUTS["batting_seasons"])
    hbp, sf, ibb = (df[column].fillna(0) for column in ["hbp", "sf", "ibb"])
    strikeouts = df.so.fillna(df.lg_so * df.pa)
    hits_in_play = df.h - df.hr
    ratio = _blend(df, {
        "bb": (df.bb - ibb + hbp, df.pa),
        "so": (strikeouts, df.pa),
        "hr": (df.hr, df.pa),
        "babip": (hits_in_play, df.ab - strikeouts - df.hr + sf),
        "xb": (df.doubles + df.triples, hits_in_play),
    }, BATTER_REGRESSION, "lg_")
    df["sb"] = df.w / df.pa * df.sb_runs
    s = df.groupby("player_id").agg(
        w=("w", "sum"), sb=("sb", "sum"), t1=("t1", "sum"), t2=("t2", "sum"), pa=("pa", "sum"), g=("g", "sum"), pos=("pos", "last"),
    )
    out = _frame(s.index, season, players, league)
    last, before, base = BATTER_PA
    out["pa"] = last * s.t1 + before * s.t2 + base
    # 타석 하나를 사건별로 나눈다
    on_base_free = ratio.bb * out.lg_bb
    hit_by_pitch = on_base_free * out.lg_hbp_share
    home_runs = ratio.hr * out.lg_hr
    at_bats = 1 - on_base_free - out.lg_ibb - out.lg_sf - out.lg_sh
    hits = ratio.babip * out.lg_babip * (at_bats - ratio.so * out.lg_so - home_runs + out.lg_sf)
    extra_bases = ratio.xb * out.lg_xb * hits
    triples = extra_bases * out.lg_triple_share
    woba = (
        out.w_bb * (on_base_free - hit_by_pitch) + out.w_hbp * hit_by_pitch + out.w_1b * (hits - extra_bases)
        + out.w_2b * (extra_bases - triples) + out.w_3b * triples + out.w_hr * home_runs
    ) / (at_bats + on_base_free + out.lg_sf)
    out["woba"] = woba * age_factor(out.age)
    out["sb_runs"] = s.sb / (s.w + REGRESSION_PA) * out.pa
    out["g"] = out.pa * s.g / s.pa
    out["pos"] = s.pos
    if "role_runs" in df:
        # 미래 시즌 출장 구성은 과거 수비 이닝·DH 선발에 기존 시즌 가중치를 적용한다.
        # 실제 미래 수비 표나 미래 리그 평균은 사용하지 않는다.
        past = df[df.role_runs.notna()]
        totals = past[["role_runs", "pos_weight"]].mul(past.season_weight, axis=0).groupby(past.player_id).sum()
        rate = totals.role_runs.div(totals.pos_weight.where(totals.pos_weight > 0)).fillna(0.0)
        out["role_runs"] = rate.reindex(out.index) * out.pa / FULL_PA
    return add_batter_war(out)


def project_pitchers(values: pd.DataFrame, players: pd.DataFrame, league: pd.DataFrame, season: int) -> pd.DataFrame:
    """pitcher_values 결과로 season 시즌 투수 성적과 WAR을 예측한다. 인덱스는 player_id다.

    상대 타자당 홈런, 볼넷과 사구, 삼진을 따로 예측한 뒤 FIP로 되돌린다.
    """
    df = _recent(values, season, PITCHER_WEIGHTS, "ip", "fipr9", INPUTS["pitching_seasons"])
    faced = df.tbf.fillna(df.lg_tbf_ip * df.ip)
    ratio = _blend(df, {
        "hr": (df.hr, faced), "bb": (df.bb + df.hbp.fillna(0), faced), "so": (df.so, faced),
    }, PITCHER_REGRESSION, "lg_p_")
    s = df.groupby("player_id").agg(
        t1=("t1", "sum"), t2=("t2", "sum"), ip=("ip", "sum"), g=("g", "sum"), gs=("gs", "sum"),
    )
    start_share = s.gs / s.g
    out = _frame(s.index, season, players, league)
    last, before, base, starter = PITCHER_IP
    out["ip"] = last * s.t1 + before * s.t2 + base + starter * start_share
    per_inning = 13 * ratio.hr * out.lg_p_hr + 3 * ratio.bb * out.lg_p_bb - 2 * ratio.so * out.lg_p_so
    fip = per_inning * out.lg_tbf_ip + out.c_fip
    # FIP는 낮을수록 좋으므로 나이 보정을 나눈다
    out["fipr9"] = (fip + out.lg_ra9 - out.lg_era) / age_factor(out.age)
    out["g"] = out.ip * s.g / s.ip
    out["gs"] = out.g * start_share
    # 과거 실점(r)과 세이브·홀드(sv, hld)가 있으면 크게 평균 회귀시켜 예측 WAR 눈금을 과거 WAR과 맞춘다
    if "r" in df.columns and df["r"].notna().any():
        sub = df[df["r"].notna()]
        gap = (sub["r"] * 9.0 / sub.ip) - sub.fipr9
        reg_gap = ((sub.w * gap).groupby(sub.player_id).sum() / (sub.w.groupby(sub.player_id).sum() + 300.0)).reindex(out.index).fillna(0.0)
        out["r"] = (out.fipr9 + reg_gap) * out.ip / 9.0
    if ("sv" in df.columns and df["sv"].notna().any()) or ("hld" in df.columns and df["hld"].notna().any()):
        sv = df["sv"].fillna(0.0) if "sv" in df.columns else 0.0
        hld = df["hld"].fillna(0.0) if "hld" in df.columns else 0.0
        gr = (df.g - df.gs).clip(lower=0.0)
        num = (df.season_weight * (1.15 * sv + 0.95 * hld)).groupby(df.player_id).sum()
        den = (df.season_weight * gr).groupby(df.player_id).sum()
        proj_sh = ((num + 60.0 * NEUTRAL_SH_RATE) / (den + 60.0)).reindex(out.index).fillna(NEUTRAL_SH_RATE)
        out["sv"] = 0.0
        out["hld"] = proj_sh * (out.g - out.gs).clip(lower=0.0) / 0.95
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
