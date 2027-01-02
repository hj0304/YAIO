"""같은 기록으로 포지션 공식만 교체하는 순차 검증. 분석 입력은 변경하지 않는다."""

import numpy as np
import pandas as pd

from yaio.data import RAW_DIR, load
from yaio.fa_price import backtest, build_features, realized_seasons
from yaio.league import league_constants
from yaio.positions import FULL_GAMES, POSITION_RUNS, position_values
from yaio.value import DH_OFFSET, batter_values, pitcher_values

folder = RAW_DIR / "position_model"


def save(df, name):
    df.to_csv(folder / f"{name}.csv", index=False, encoding="utf-8-sig")


def evaluate(label, bt, pit, lg):
    bat = batter_values(bt, lg)
    if label == "actual_only":
        bat = bat.drop(columns="role_runs")
    features = build_features(load("fa_contracts"), load("players"), bat, pit, lg)
    v, _ = backtest(features)
    sv = realized_seasons(
        v,
        bat,
        pit,
        contracts=features,
        last_season=int(lg.index.max()),
        absences=load("fa_absences"),
        terms=load("fa_terms"),
    )
    return bat, v.set_index(["fa_year", "player_id"]).sort_index(), sv


def compare():
    folder.mkdir(exist_ok=True)
    all_roles = position_values(pd.read_csv(RAW_DIR / "position_usage.csv"))
    all_roles["fixed"] = all_roles.pos_gross + DH_OFFSET * all_roles.pos_weight
    check = all_roles.groupby("season").agg(
        rows=("pid", "size"),
        dh=("DH", "sum"),
        mean=("pos_mean", "first"),
        gross=("pos_gross", "sum"),
        fixed=("fixed", "sum"),
        centered=("role_runs", "sum"),
    )
    save(check.reset_index(), "centering")
    lg = league_constants(load("team_seasons").drop(columns="bat_adjust_per_pa", errors="ignore"))
    bt = load("batting_seasons")
    pit = pitcher_values(load("pitching_seasons"), lg)
    stages = []
    for label in ["legacy", "actual_only", "fixed", "final"]:
        inputs = bt.copy()
        if label == "legacy":
            inputs = inputs.drop(columns=["role_runs", "pos_weight"])
        if label == "fixed":
            inputs["role_runs"] = inputs.pos_gross + DH_OFFSET * inputs.pos_weight
        bat, v, sv = evaluate(label, inputs, pit, lg)
        if label == "legacy":
            old, initial, real = bat, v, sv
        if not v.index.equals(initial.index) or not sv[
            ["season", "player_id", "fa_year", "cost"]
        ].equals(real[["season", "player_id", "fa_year", "cost"]]):
            raise ValueError("비교 표본 변경")
        change = v.verdict.ne(initial.verdict)
        stages.append(
            {
                "stage": label,
                "contracts": len(v),
                "verdicts": change.sum(),
                "latest": change.loc[v.index.get_level_values(0).max()].sum(),
                "fair": 100 * (v.fair_linear / v.total - 1).abs().mean(),
                "market": 100 * (v.market_linear / v.total - 1).abs().mean(),
                "war": sv.war.sum(),
                "cost": sv.cost.sum() / sv.war.sum(),
                "evaluated": sv.war.count(),
                "coverage": 100 * v.total.between(v.fair_low, v.fair_high).mean(),
            }
        )
        print(stages[-1], flush=True)
    save(pd.DataFrame(stages), "scenarios")
    players = bat.loc[
        bat.role_runs.notna(),
        [
            "season",
            "player_id",
            "pos",
            "g",
            "pa",
            "dh_starts",
            "pos_weight",
            "pos_mean",
            "pos_runs",
            "war",
        ],
    ].copy()
    players["pos_before"] = old.pos_runs
    players["war_before"] = old.war
    players["war_delta"] = players.war - players.war_before
    players["dh_runs"] = (
        players.dh_starts / FULL_GAMES * (POSITION_RUNS["DH"] - players.pos_mean)
    )
    players["field_runs"] = players.pos_runs - players.dh_runs
    save(
        players.sort_values("war_delta", key=lambda c: c.abs(), ascending=False),
        "players",
    )
    deals = v[["total", "pitcher"]].copy()
    for c in [
        "proj_war",
        "fair_linear",
        "market_linear",
        "fair_low",
        "fair_inner_low",
        "fair_inner_high",
        "fair_high",
        "verdict",
    ]:
        deals[c + "_before"] = initial[c]
        deals[c + "_after"] = v[c]
    deals["changed"] = change
    deals["projection_changed"] = ~np.isclose(
        v.proj_war, initial.proj_war, atol=1e-9, rtol=0
    )
    deals["price_delta"] = v.fair_linear - initial.fair_linear
    save(deals.reset_index(), "contracts")
    save(deals[change].reset_index(), "changed")
    save(
        sv.assign(
            war_before=real.war, delta=sv.war - real.war, verdict_before=real.verdict
        ),
        "realized",
    )
    years = []
    for year, row in v.groupby(level=0):
        prev = initial.loc[row.index]
        metrics = {
            "market_year": year,
            "n": len(row),
            "changed": change.loc[year].sum(),
        }
        for c in ["fair_linear", "market_linear"]:
            for name, grp in [("before", prev), ("after", row)]:
                metrics[f"{c}_{name}"] = 100 * (grp[c] / grp.total - 1).abs().mean()
        years.append(metrics)
    save(pd.DataFrame(years), "yearly")


if __name__ == "__main__":
    compare()
