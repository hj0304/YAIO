"""다음 시즌 성적 예측(Marcel) 계수와 KBO 에이징 커브 검증 실험. 실행: python experiments/projection_model.py

KBO 전체 선수 기록(data/raw/kaggle_netsong, 2008~2026)을 2012~2019 훈련 구간과 2020~2026 미래 검증 구간으로 나누어
1) KBO 나이대별 실제 성적·출장량 변화율(만 33세 이후 노화 절벽 확인),
2) 요소별 평균 회귀 상수(150~2400)의 홀드아웃 예측 오차(원래 Marcel 1200 일괄 대비),
3) 에이징 커브와 출장량(보직 전환·베테랑 타석 감소항) 변형이 2020~2026 WAR 오차와 2015~2027 13개 FA 시장 적정가 오차에 미치는 영향을 재현한다.
"""
import numpy as np
import pandas as pd

import yaio.compensation as comp
import yaio.fa_price as fp
import yaio.projection as proj
import yaio.value as val
from yaio.data import load
from yaio.league import league_constants


def main():
    league = league_constants(load("team_seasons"))
    ns_bat, ns_pit, ns_players = comp.read_rosters()
    bv = val.batter_values(ns_bat[ns_bat.season >= 2008].copy(), league)
    pv = val.pitcher_values(ns_pit[ns_pit.season >= 2008].copy(), league)
    birth = ns_players.set_index("player_id").birth_date.str[:4].astype(float)
    bv["age"] = bv.season - bv.player_id.map(birth)
    pv["age"] = pv.season - pv.player_id.map(birth)

    print("[1] KBO 동일 선수 연속 시즌 나이대별 성적·출장 유지율 (2008~2026)")
    bv["woba_rel"] = bv.woba / bv.lg_woba
    bp = bv[bv.pa >= 100].merge(bv[bv.pa >= 50], on="player_id", suffixes=("_0", "_1"))
    bp = bp[bp.season_1 == bp.season_0 + 1].copy()
    bp["hm"] = 2 * bp.pa_0 * bp.pa_1 / (bp.pa_0 + bp.pa_1)
    bp["chg"] = bp.woba_rel_1 / bp.woba_rel_0 - 1.0
    bins, labels = [18, 24, 27, 29, 32, 35, 45], ["~24세", "25~27세", "28~29세", "30~32세", "33~35세", "36세+"]
    bp["bin"] = pd.cut(bp.age_1, bins=bins, labels=labels)
    pa_map = bv.set_index(["season", "player_id"]).pa
    reg_b = bv[(bv.pa >= 200) & (bv.season < 2026)][["season", "player_id", "age", "pa"]].copy()
    reg_b["next_pa"] = [pa_map.get((s + 1, p), 0.0) for s, p in zip(reg_b.season, reg_b.player_id)]
    reg_b["bin"] = pd.cut(reg_b.age + 1, bins=bins, labels=labels)
    for lb, grp in bp.groupby("bin", observed=False):
        sub = reg_b[reg_b.bin == lb]
        print(f"  타자 {str(lb):7s}: wOBA 비율 연간 {(grp.chg * grp.hm).sum() / grp.hm.sum():+.2%} ({len(grp):3d}쌍) "
              f"· 다음 해 타석 유지율 {sub.next_pa.sum() / sub.pa.sum():.1%}")

    print("\n[2] 에이징 커브 및 베테랑 타석 노화항 비교 (2020~2026 홀드아웃 WAR 오차 & 2015~2027 13개 FA 시장 적정가 오차)")
    fa_pl, fa_c = load("players"), load("fa_contracts")
    fa_b, fa_p = val.batter_values(load("batting_seasons"), league), val.pitcher_values(load("pitching_seasons"), league)
    orig_age, orig_pb = proj.age_factor, proj.project_batters

    def evaluate(age_fn, pa_age_decline: bool = False):
        proj.age_factor = age_fn
        def pb_wrap(values, players_df, league_df, season):
            out = orig_pb(values, players_df, league_df, season)
            if not pa_age_decline:
                return out
            df = proj._recent(values, season, proj.BATTER_WEIGHTS, "pa", "woba", val.INPUTS["batting_seasons"])
            s = df.groupby("player_id").agg(t1=("t1", "sum"), t2=("t2", "sum"))
            new_pa = (0.692 * s.t1 + 0.123 * s.t2 + 58.92 - 13.08 * np.maximum(0.0, out.age - 32.0)).clip(lower=10.0)
            ratio_pa = new_pa / out.pa
            out["pa"], out["sb_runs"], out["g"] = new_pa, out["sb_runs"] * ratio_pa, out["g"] * ratio_pa
            return val.add_batter_war(out)
        proj.project_batters = fp.project_batters = pb_wrap
        try:
            all_err, vet_err, vet_bias = [], [], []
            for s in range(2020, 2027):
                pr = proj.project_batters(bv, ns_players, league, s)
                ac = bv[bv.season == s].set_index("player_id")
                cm = pr.index.intersection(ac.index)
                d, ag = pr.loc[cm, "war"] - ac.loc[cm, "war"], pr.loc[cm, "age"]
                all_err.append(d.abs()); vet_err.append(d[ag >= 34].abs()); vet_bias.append(d[ag >= 34])
            verdicts, _ = fp.backtest(fp.build_features(fa_c, fa_pl, fa_b, fa_p, league))
            return pd.concat(all_err).mean(), pd.concat(vet_err).mean(), pd.concat(vet_bias).mean(), verdicts
        finally:
            proj.age_factor = orig_age
            proj.project_batters = fp.project_batters = orig_pb

    _, _, _, v0 = evaluate(orig_age, False)
    cases = [
        ("현재 (29세 피크 +0.6%/-0.3% 직선)", orig_age, False),
        ("KBO 실측 2단 (28~32세 -0.2%, 33세+ -1.7%)",
         lambda age: np.where(age < 28, 1 + (28 - age) * 0.010, 1 - np.minimum(age - 28, 4) * 0.002 - np.maximum(0, age - 32) * 0.017), False),
        ("현재 비율 + 32세 이후 연 -13타석 감소항", orig_age, True),
    ]
    base_yr = v0.groupby("fa_year").apply(lambda g: ((g.fair_linear - g.total).abs() / g.total).mean())
    for name, fn, pa_dec in cases:
        ma, mv, bv_m, v = evaluate(fn, pa_dec)
        fair_mape = ((v.fair_linear - v.total).abs() / v.total).mean()
        mkt_mape = ((v.market_linear - v.total).abs() / v.total).mean()
        wins = int((v.groupby("fa_year").apply(lambda g: ((g.fair_linear - g.total).abs() / g.total).mean()) < base_yr).sum())
        print(f"  {name:38s}: 타자 WAR MAE {ma:.3f}(34세+ {mv:.3f}, 편향 {bv_m:+.2f}) "
              f"· FA 적정가 {fair_mape:.2%}({wins}/13승) · 시장가 {mkt_mape:.2%}")


if __name__ == "__main__":
    main()
