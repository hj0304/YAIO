"""실제 이닝을 미리 사용하지 않는 개인 수비 득점 평균 회귀 실험."""

from pathlib import Path

import numpy as np
import pandas as pd

from experiments.position_study import OUT, paired
from yaio.data import RAW_DIR, load
from yaio.fa_price import _signed, fit_linear, predict_linear
from yaio.league import league_constants
from yaio.positions import FIELD

MODELS = ("zero", "last", "raw", "fixed25", "fixed50", "K1200", "K2400", "K4800")


def estimate(history, year):
    prev = history.loc[
        history.season.between(year - 3, year - 1) & history.ip_match
    ].sort_values("season")
    if prev.empty or prev.season.iloc[-1] != year - 1 or prev.outs.iloc[-1] < 300:
        return None
    w = prev.season.map({year - 1: 1.0, year - 2: 0.8, year - 3: 0.6})
    innings = (w * prev.outs / 3).sum()
    expected = innings / w.sum()
    score = (w * prev.field).sum()
    raw = expected * score / innings
    return {
        "prior_ip": prev.outs.iloc[-1] / 3,
        "prior_pos": prev.pos.iloc[-1],
        "effective_ip": innings,
        "expected_ip": expected,
        "zero": 0.0,
        "last": expected * prev.field.iloc[-1] * 3 / prev.outs.iloc[-1],
        "raw": raw,
        "fixed25": raw * 0.25,
        "fixed50": raw * 0.50,
        **{f"K{k}": expected * score / (innings + k) for k in (1200, 2400, 4800)},
    }


def projections():
    a = pd.read_csv(OUT / "field_audit.csv")
    u = pd.read_csv(Path(RAW_DIR) / "position_usage.csv").dropna(subset=["player_id"])
    u["pos"] = u[list(FIELD)].idxmax(axis=1)
    a = a.merge(
        u[["player_id", "season", "pos"]], validate="1:1", on=["player_id", "season"]
    )
    records = []
    for pid, g in a.groupby("player_id"):
        for year in range(2016, 2028):
            est = estimate(g, year)
            if est is None:
                continue
            target = g[g.season == year]
            status = (
                "future"
                if year == 2027
                else "missing"
                if target.empty
                else "ok"
                if target.ip_match.item()
                else "mismatch"
            )
            item = {"player_id": pid, "season": year, "status": status, **est}
            if status == "ok":
                item.update(
                    actual=target.field.item(),
                    pos=target.pos.item(),
                    actual_ip=target.outs.item() / 3,
                )
            records.append(item)
    return pd.DataFrame(records)


def evaluate(z):
    valid = z[z.status == "ok"]
    rows = []
    for period, part in [
        ("early", valid[valid.season <= 2020]),
        ("late", valid[valid.season > 2020]),
    ]:
        for sub, t in [
            ("all", part),
            ("prior400", part[part.prior_ip >= 400]),
            ("same", part[part.pos == part.prior_pos]),
            ("switch", part[part.pos != part.prior_pos]),
        ]:
            for model in MODELS:
                e = t[model] - t.actual
                delta = e.abs() - t.actual.abs()
                lo, hi = paired(delta, t.player_id)
                yl, yh = paired(delta, t.season)
                rows.append(
                    {
                        "period": period,
                        "sample": sub,
                        "model": model,
                        "n": len(t),
                        "players": t.player_id.nunique(),
                        "mae": e.abs().mean(),
                        "rmse": np.sqrt((e**2).mean()),
                        "bias": e.mean(),
                        "vs_zero": delta.mean(),
                        "player_lo": lo,
                        "player_hi": hi,
                        "season_lo": yl,
                        "season_hi": yh,
                    }
                )
    return pd.DataFrame(rows)


def contracts(z):
    base = Path(RAW_DIR).parent / "processed"
    f = _signed(pd.read_csv(base / "fa_features.csv"))
    official = pd.read_csv(base / "fa_verdicts.csv").set_index(["fa_year", "player_id"])
    lg = league_constants(load("team_seasons"))
    rows = []
    for year in (2025, 2026, 2027):
        train = f[f.fa_year < year]
        test = f[(f.fa_year == year) & ~f.pitcher.astype(bool)].merge(
            z[z.season == year][["player_id", *MODELS]], on="player_id", validate="1:1"
        )
        for kind in ("fair", "market"):
            coefs = fit_linear(train, market=kind == "market")
            for model in MODELS:
                x = test.assign(
                    proj_war=test.proj_war + test[model] / lg.loc[year - 1, "rpw"]
                )
                price = predict_linear(coefs, x)
                if model == "zero":
                    check = official.loc[
                        x.set_index(["fa_year", "player_id"]).index, kind + "_linear"
                    ]
                    np.testing.assert_allclose(check, price)
                rows.append(
                    x[["fa_year", "player_id", "total"]].assign(
                        model=model,
                        kind=kind,
                        price=price,
                        error=100 * (price / x.total - 1).abs(),
                    )
                )
    return pd.concat(rows, ignore_index=True)


def main():
    z = projections()
    for name, data in [
        ("projections", z),
        ("scores", evaluate(z)),
        ("contracts", contracts(z)),
    ]:
        data.to_csv(OUT / f"defense_{name}.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
