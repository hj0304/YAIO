"""YAIO 포지션 민감도. 프로젝트 루트에서 python -m experiments.position_study
검증용 로컬 자료와 결과 경로는 data/README.md 참고. 서비스 상수와 입력 파일은 변경하지 않는다.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from yaio.data import RAW_DIR, load
from yaio.fa_price import backtest, build_features, realized_seasons
from yaio.league import league_constants
from yaio.positions import FIELD, POSITION_RUNS, position_values, validate_usage
from yaio.projection import project_batters
from yaio.value import batter_values, pitcher_values

ROOT = Path(RAW_DIR)
BASE = ROOT / "position_model"
OUT = BASE / "study"
GRID = [100, 75, 50, 25, 0]
KEY = ["season", "pid"]
POS = list(POSITION_RUNS)


def save(frame, name):
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")


def paired(difference, group):
    """연도 또는 선수 단위로 쌍을 유지하며 복원 추출한 평균 차이. 같은 그룹은 함께 뽑는다."""
    tab = (
        pd.DataFrame({"delta": difference, "year": group})
        .dropna()
        .groupby("year")
        .delta.agg(["sum", "size"])
    )
    idx = np.random.default_rng(257).integers(len(tab), size=(20000, len(tab)))
    values = tab["sum"].to_numpy()[idx].sum(1) / tab["size"].to_numpy()[idx].sum(1)
    return np.quantile(values, [0.025, 0.975])


def fa():
    lg = league_constants(load("team_seasons").drop(columns="bat_adjust_per_pa", errors="ignore"))
    orig = load("batting_seasons")
    if orig.loc[orig.season.isin(lg.index), "role_runs"].isna().any():
        raise ValueError("FA 타자 출장량 누락")
    pit = pitcher_values(load("pitching_seasons"), lg)
    rows, allv, annual = [], [], []
    for k in GRID:
        bat = batter_values(orig.assign(role_runs=orig.role_runs * k / 100), lg)
        feats = build_features(load("fa_contracts"), load("players"), bat, pit, lg)
        v, _ = backtest(feats)
        sv = realized_seasons(
            v,
            bat,
            pit,
            contracts=feats,
            last_season=int(lg.index.max()),
            absences=load("fa_absences"),
            terms=load("fa_terms"),
        )
        v = v.set_index(["fa_year", "player_id"]).sort_index()
        if k == 100:
            base = v.copy()
            sc = sv.copy()
            check = (
                pd.read_csv(BASE / "contracts.csv")
                .set_index(v.index.names)
                .loc[v.index]
            )
            for c in ["proj_war", "fair_linear", "market_linear"]:
                np.testing.assert_allclose(check[c + "_after"], v[c], atol=1e-8)
            assert check.verdict_after.eq(v.verdict).all()
        pd.testing.assert_frame_equal(
            base[["total", "pitcher", "term"]], v[["total", "pitcher", "term"]]
        )
        cols = ["season", "player_id", "fa_year", "cost"]
        pd.testing.assert_frame_equal(sv[cols], sc[cols])
        assert v.loc[v.pitcher.eq(1), "proj_war"].equals(
            base.loc[base.pitcher.eq(1), "proj_war"]
        )
        v["changed"] = base.verdict.ne(v.verdict)
        v["scale"] = k
        allv.append(
            v.reset_index()[
                [
                    "scale",
                    "player_id",
                    "fa_year",
                    "pitcher",
                    "term",
                    "total",
                    "proj_war",
                    "fair_linear",
                    "market_linear",
                    "verdict",
                    "changed",
                ]
            ]
        )
        for period, start, end in [
            ("all", 0, 9999),
            ("early", 0, 2019),
            ("late", 2020, 9999),
        ]:
            years = v.index.get_level_values(0)
            for role, mask in [
                ("all", v.pitcher.notna()),
                ("bat", v.pitcher.eq(0)),
                ("pit", v.pitcher.eq(1)),
            ]:
                t = v[mask & (years >= start) & (years <= end)]
                row = {
                    "scale": k,
                    "period": period,
                    "role": role,
                    "n": len(t),
                    "changes": t.changed.sum(),
                    "cover80": 100 * t.total.between(t.fair_low, t.fair_high).mean(),
                }
                for model in ["fair", "market"]:
                    c = model + "_linear"
                    err = (t[c] / t.total - 1).abs() * 100
                    delta = err - (base.loc[t.index, c] / t.total - 1).abs() * 100
                    row[model] = err.mean()
                    row[model + "_mae"] = (t[c] - t.total).abs().mean()
                    row[model + "_lo"], row[model + "_hi"] = paired(
                        delta, t.index.get_level_values(0)
                    )
                    row[model + "_wins"] = (delta.groupby(level=0).mean() < -1e-9).sum()
                    if period == "all":
                        for year, err_year in err.groupby(level=0):
                            annual.append(
                                {
                                    "scale": k,
                                    "role": role,
                                    "year": year,
                                    "model": model,
                                    "n": len(err_year),
                                    "mape": err_year.mean(),
                                }
                            )
                if period == "all" and role == "all":
                    row.update(
                        war=sv.war.sum(),
                        cost_per_win=sv.cost.sum() / sv.war.sum(),
                        n_eval=sv.war.count(),
                    )
                rows.append(row)
        print("FA", k, len(v), v.changed.sum(), flush=True)
        save(pd.DataFrame(rows), "fa")
        save(pd.concat(allv), "deals")
        save(pd.DataFrame(annual), "fa_year")


def league():
    tm = load("team_seasons")
    # 기준 비교표는 타격 영점 보정 적용 전 결과로 고정한다.
    lg = league_constants(tm.drop(columns="bat_adjust_per_pa", errors="ignore"))
    u = pd.read_csv(ROOT / "position_usage.csv")
    validate_usage(u, pd.read_csv(ROOT / "team_seasons.csv", dtype=str))
    u = position_values(u)
    raw = []
    for y in lg.index:

        def table(kind, y=y):
            path = ROOT / "official_review" / "kbo" / f"{y}_{kind}.json"
            data = pd.DataFrame(json.loads(path.read_text(encoding="utf8"))).set_index(
                "pid"
            )
            assert data.index.is_unique
            return data

        a = table("HitterBasic_Basic1")
        b = table("HitterBasic_Basic2")
        c = table("Runner_Basic")
        for t in (b, c):
            assert t.index.sort_values().equals(a.index.sort_values())
        a = a.join(b[["BB", "IBB", "HBP", "SO"]]).join(c[["SB", "CS"]])
        a = a.rename(
            columns={
                "선수명": "name",
                "팀명": "team",
                "2B": "doubles",
                "3B": "triples",
                "SAC": "sh",
            }
        ).rename(columns=str.lower)
        cols = [
            "g",
            "pa",
            "ab",
            "h",
            "doubles",
            "triples",
            "hr",
            "sb",
            "cs",
            "bb",
            "ibb",
            "hbp",
            "so",
            "sh",
            "sf",
        ]
        a[cols] = a[cols].astype(int)
        raw.append(a[["name", "team"] + cols].assign(season=y).reset_index())
    raw = pd.concat(raw, ignore_index=True)
    raw.pid = raw.pid.astype(int)
    totals = raw.groupby("season")[cols[1:]].sum()
    ref = tm.groupby("season")[cols[1:]].sum()
    diff = totals - ref
    save(diff.reset_index(), "league_totals_diff")
    assert not diff.to_numpy().any(), diff
    b = raw.merge(u, on=KEY, validate="1:1")
    assert len(b) == len(raw) == len(u) and b.g.eq(b.games).all()
    w = b[POS].astype(float)
    w[list(FIELD)] /= 27
    b["pos"] = w.idxmax(axis=1).where(w.sum(axis=1) > 0, "none")
    b["purity"] = w.max(axis=1).div(w.sum(axis=1).replace(0, np.nan))
    b["player_id"] = b.pid.astype(str)
    b = batter_values(b, lg)
    b["nonpos"] = b.war - b.role_runs / b.rpw
    b["off"] = b.bat_runs + b.sb_runs
    return b, lg


def external(b):
    n = pd.concat(
        [
            pd.read_csv(BASE / "external" / f"{y}.csv").assign(season=y)
            for y in range(2017, 2027)
        ]
    ).rename(columns={"playerId": "pid", "hitterWar": "naver"})
    assert n.groupby("season").naver.max().gt(0).all()
    tab = b[b.season >= 2017].merge(
        n, on=KEY, how="outer", validate="1:1", indicator=True
    )
    match = tab._merge.eq("both")
    for f, other in zip(
        ["ab", "g", "h", "hr"], ["hitterAb", "hitterGameCount", "hitterHit", "hitterHr"]
    ):
        match &= tab[f].eq(tab[other])
    save(
        tab.loc[
            ~match,
            KEY
            + [
                "name",
                "pa",
                "g",
                "hitterGameCount",
                "ab",
                "hitterAb",
                "h",
                "hitterHit",
                "hr",
                "hitterHr",
                "_merge",
            ],
        ],
        "unmatched",
    )
    t = tab[match].copy()
    cols = [
        "season",
        "pid",
        "name",
        "team",
        "pa",
        "pos",
        "purity",
        "war",
        "naver",
        "nonpos",
        "role_runs",
        "rpw",
        "bat_runs",
        "sb_runs",
        "repl_runs",
    ]
    save(t[cols], "matched")
    s = pd.read_csv(BASE / "external" / "statiz_top.csv")
    s = s[s["3"].eq(0) & s["4"].eq(0)].copy()
    s = s.rename(
        columns={"1": "name", "2": "statiz", "8": "statiz_field", "10": "statiz_raa"}
    )
    st = t[t.season.eq(2026) & t.pa.ge(300) & t.name.isin(s.name)][cols].merge(
        s[["name", "statiz", "statiz_field", "statiz_raa"]], on="name", validate="1:1"
    )
    assert len(st) == len(s)
    save(st, "statiz")
    a = t[t.pa >= 300].copy()
    assert len(a) == len(b.query("season>=2017 and pa>=300"))
    metrics = []
    for k in GRID:
        pred = a.nonpos + k / 100 * a.role_runs / a.rpw
        err = pred - a.naver
        for group, m in [
            ("all", a.pa > 0),
            ("early", a.season < 2020),
            ("late", a.season >= 2020),
        ] + [(p, a.pos == p) for p in POS]:
            target = a.naver[m]
            e = err[m]
            low, high = paired(e.abs() - (a.war[m] - target).abs(), a.season[m])
            metrics.append(
                {
                    "scale": k,
                    "group": group,
                    "n": m.sum(),
                    "bias": e.mean(),
                    "mae": e.abs().mean(),
                    "rho": pred[m].rank().corr(target.rank()),
                    "lo": low,
                    "hi": high,
                }
            )
    save(pd.DataFrame(metrics), "naver")
    return t


def gaps(b):
    """동일 시즌 공격 성적과 역할 구성의 연관성. 수비 득점 자체로 해석할 수 없다."""
    rows = []
    for label, pa, purity in [
        ("standard", 300, 0.0),
        ("pure", 300, 0.75),
        ("regular", 450, 0.0),
        ("depth", 100, 0.0),
    ]:
        sample = b[(b.pa >= pa) & (b.purity >= purity)]
        for part, sel in [
            ("early", sample.season.lt(2020)),
            ("late", sample.season.ge(2020)),
            ("all", sample.season.gt(0)),
        ]:
            t = sample[sel].copy()
            # 같은 시즌 내에서 출전 타석으로 가중한 평균과 각 타자의 타격+도루 차이
            t["gap"] = 600 * (
                t.off.groupby(t.season).transform("sum")
                / t.pa.groupby(t.season).transform("sum")
                - t.off / t.pa
            )
            t["ref"] = 600 * t.role_runs / t.pa
            for p, g in t.groupby("pos"):
                rows.append(
                    {
                        "sample": label,
                        "period": part,
                        "pos": p,
                        "n": len(g),
                        "players": g.pid.nunique(),
                        "pa": g.pa.sum(),
                        "gap": np.average(g.gap, weights=g.pa),
                        "ref": np.average(g.ref, weights=g.pa),
                    }
                )
    save(pd.DataFrame(rows), "position_gaps")
    # DH와 포수 격차는 같은 해 두 그룹의 600타석당 공격 득점 차이로 측정한다.
    pairs = []
    for y, g in b[(b.pa >= 300) & b.pos.isin(["C", "DH"])].groupby("season"):
        c = g[g.pos == "C"]
        d = g[g.pos == "DH"]
        pairs.append(
            {
                "season": y,
                "catchers": len(c),
                "dh": len(d),
                "offense": 600 * (d.off.sum() / d.pa.sum() - c.off.sum() / c.pa.sum()),
                "current": 600
                * (c.role_runs.sum() / c.pa.sum() - d.role_runs.sum() / d.pa.sum()),
            }
        )
    save(pd.DataFrame(pairs), "catcher_dh")


def forecasts(b, lg, matched):
    # 생년 외의 Kaggle 성적/통산 포지션은 예측에 사용하지 않는다.
    meta = pd.read_csv(
        next((ROOT / "kaggle_netsong").glob("*batting*csv")), usecols=["Id", "Born"]
    )
    people = meta.drop_duplicates().rename(
        columns={"Id": "player_id", "Born": "birth_date"}
    )
    people.player_id = people.player_id.astype(str)
    assert people.player_id.is_unique
    rows = []
    for y in range(2012, 2027):
        hist = b.loc[b.season < y].copy()
        prev = hist[(hist.season == y - 1) & (hist.pa >= 100)].set_index("player_id")
        proj = project_batters(hist, people, lg.loc[lg.index < y], y).loc[prev.index]
        assert (
            proj.age.notna().all()
            and proj.war.notna().all()
            and proj.role_runs.notna().all()
        )
        actual = b[b.season == y].set_index("player_id")
        z = (
            prev[["name", "pos", "pa"]]
            .rename(columns={"pa": "last_pa"})
            .assign(
                season=y,
                age=proj.age,
                pred_pa=proj.pa,
                proj=proj.war,
                adj=proj.role_runs / proj.rpw,
            )
        )
        z["absent"] = ~z.index.isin(actual.index)
        for col in ["war", "pa", "nonpos"]:
            z[col] = actual[col].reindex(z.index, fill_value=0)
        z["naver"] = matched.loc[matched.season.eq(y)].set_index("player_id").naver
        if y >= 2017:
            z.loc[z.absent, "naver"] = 0
        assert z.war.notna().all()
        rows.append(z.reset_index())
    a = pd.concat(rows, ignore_index=True)
    save(a, "next_players")
    results = []
    for period, t in [("early", a[a.season < 2020]), ("late", a[a.season >= 2020])]:
        for group, m in [
            ("all", t.last_pa > 0),
            ("regular", t.last_pa >= 300),
            ("active", ~t.absent),
        ] + [(p, t.pos == p) for p in POS]:
            for target in ["war", "nonpos", "naver"]:
                x = t[m & t[target].notna()]
                baseerr = (x.proj - x[target]).abs()
                for k in GRID:
                    est = x.proj + (k / 100 - 1) * x.adj
                    err = est - x[target]
                    delta = err.abs() - baseerr
                    lo, hi = paired(delta, x.season)
                    results.append(
                        {
                            "period": period,
                            "group": group,
                            "target": target,
                            "scale": k,
                            "n": len(x),
                            "absent": x.absent.sum(),
                            "mae": err.abs().mean(),
                            "rmse": np.sqrt((err**2).mean()),
                            "bias": err.mean(),
                            "rho": est.rank().corr(x[target].rank()),
                            "lo": lo,
                            "hi": hi,
                        }
                    )
    save(pd.DataFrame(results), "next")
    return a


def replacement(b, lg):
    # 과거 두 시즌의 타석으로만 경계 선수 후보를 정하고 현재 성과는 전원 포함한다.
    a = b[b.season >= 2010].copy()
    index = b.set_index(KEY).pa
    for i in [1, 2]:
        a[f"prev{i}"] = index.reindex(
            pd.MultiIndex.from_arrays([a.season - i, a.pid]), fill_value=0
        ).to_numpy()
    a["past"] = a.prev1 + a.prev2
    a["pos_off"] = a.off + a.role_runs
    rows = []
    for cap in [50, 100, 200]:
        for key, filter_ in [("return", a.past > 0), ("new_or_return", a.past >= 0)]:
            x = a[filter_ & (a.past < cap)]
            for phase, t in [
                ("early", x[x.season < 2020]),
                ("late", x[x.season >= 2020]),
            ]:
                rows.append(
                    {
                        "period": phase,
                        "prior_lt": cap,
                        "pool": key,
                        "n": len(t),
                        "pid": t.pid.nunique(),
                        "pa": t.pa.sum(),
                        "off_per600": t.off.sum() * 600 / t.pa.sum(),
                        "pos_per600": t.role_runs.sum() * 600 / t.pa.sum(),
                        "repl_per600": t.repl_runs.sum() * 600 / t.pa.sum(),
                        "war_per600": t.war.sum() * 600 / t.pa.sum(),
                    }
                )
    save(pd.DataFrame(rows), "fringe")
    budget = b.groupby("season")[
        ["bat_runs", "sb_runs", "role_runs", "repl_runs", "war"]
    ].sum()
    budget["expected"] = 570 * lg.lg_games / 2430
    budget["residual"] = budget.war - budget.expected
    save(budget.reset_index(), "budget")


def centering(b):
    den = b.ab + b.bb - b.ibb + b.hbp + b.sf
    extra = b.pa - den - b.ibb - b.sh
    assert (extra >= 0).all()
    save(
        b.assign(extra=extra).loc[extra.gt(0), KEY + ["name", "pa", "extra"]],
        "other_pa",
    )
    rate = ((b.woba - b.lg_woba) / b.woba_scale).fillna(0)
    trial = rate * den
    old = b.bat_runs.fillna(0)
    np.testing.assert_allclose(old - trial, rate * (b.ibb + b.sh + extra), atol=1e-10)
    # 다른 대안은 총 타석 비중대로 잔차를 나누어 빼는 것
    shift = old.groupby(b.season).transform("sum") * b.pa / b.lg_pa
    r = pd.DataFrame(
        {
            "season": b.season,
            "current": old,
            "sacrifice": b.sh * rate,
            "intentional": b.ibb * rate,
            "other": extra * rate,
            "denominator": trial,
            "shift": old - shift,
        }
    )
    agg = r.groupby("season").sum()
    np.testing.assert_allclose(agg[["shift", "denominator"]], 0, atol=1e-8)
    save(agg.reset_index(), "batting_center")
    save(b[den.eq(0) & b.pa.gt(0)][KEY + ["name", "pa", "sh", "ibb"]], "undefined")
    compare = b[KEY + ["name", "pa", "pos", "war", "sh", "ibb"]].copy()
    compare["delta_denom"] = (trial - old) / b.rpw
    compare["delta_shift"] = -shift / b.rpw
    save(compare, "center_impact")


def opportunity(a):
    # 성과지표의 정의를 고정하고, 포지션을 사용해 만들어지지 않은 다음 시즌 실제 타석도 별도로 검산
    rows = []
    for y in range(2020, 2027):
        train = a[a.season < y]
        test = a[a.season == y]

        def design(t, k):
            x = np.column_stack(
                [np.ones(len(t)), t.age - 29, (t.age - 29) ** 2, t.last_pa, t.pred_pa]
            )
            return (
                x if k is None else np.column_stack([x, t.proj + (k / 100 - 1) * t.adj])
            )

        result = test[["season", "player_id", "pa"]].copy()
        for k in [None] + GRID:
            coef = np.linalg.lstsq(design(train, k), train.pa, rcond=None)[0]
            result[str(k) if k is not None else "baseline"] = np.maximum(
                0, design(test, k) @ coef
            )
        rows.append(result)
    res = pd.concat(rows)
    base = (res["100"] - res.pa).abs()
    stats = []
    for k in ["baseline"] + list(map(str, GRID)):
        err = res[k] - res.pa
        lo, hi = paired(err.abs() - base, res.season)
        stats.append(
            {
                "scale": k,
                "n": len(res),
                "mae": err.abs().mean(),
                "rmse": np.sqrt((err**2).mean()),
                "lo": lo,
                "hi": hi,
            }
        )
    save(pd.DataFrame(stats), "opportunity")


def fielding(b):
    data = []
    for line in (
        (ROOT / "statiz_research" / "fielding_raw.txt")
        .read_text("utf-8-sig")
        .splitlines()
    ):
        name, _, ts = line.split("|")
        for s in ts.split(","):
            y, p, ip, score = s.split(":")
            data.append(
                {
                    "player_id": name,
                    "season": int(y),
                    "field_pos": p,
                    "ip": float(ip),
                    "field": float(score),
                }
            )
    sample = pd.DataFrame(data)
    ids = pd.read_csv(ROOT / "position_usage.csv").dropna(subset=["player_id"])[
        ["season", "player_id", "pid"]
    ]
    z = sample.merge(ids, on=["season", "player_id"], validate="1:1").merge(
        b[KEY + ["war", "rpw", "pa"] + list(FIELD)], on=KEY, validate="1:1"
    )
    z["outs"] = z[list(FIELD)].sum(axis=1)
    z["ip_match"] = (z.ip - z.outs / 3).abs() < 0.051
    save(z[["season", "player_id", "ip", "outs", "ip_match", "field"]], "field_audit")
    # 연속 시즌 수비 득점의 안정성만 평가한다. 다음 시즌의 이닝을 알고 있다고 가정한 진단이다.
    t = z[z.ip_match].copy()
    t["rate"] = t.field * 4374 / t.outs.replace(0, np.nan)
    pairs = t.merge(
        t.assign(season=t.season - 1),
        on=["player_id", "season"],
        suffixes=("_prev", "_next"),
        validate="1:1",
    )
    rows = []
    for ip in [200, 400, 600]:
        sub = pairs[(pairs.ip_prev >= ip) & (pairs.ip_next >= ip)]
        for group, g in [
            ("all", sub),
            ("same", sub[sub.field_pos_next == sub.field_pos_prev]),
        ]:
            if not len(g):
                continue
            base = g.field_next.abs().mean()
            for weight in [0, 0.25, 0.5, 0.75, 1]:
                err = (weight * g.rate_prev * g.outs_next / 4374 - g.field_next).abs()
                rows.append(
                    {
                        "group": group,
                        "ip": ip,
                        "n": len(g),
                        "players": g.player_id.nunique(),
                        "weight": weight,
                        "rho": g.rate_prev.rank().corr(g.rate_next.rank()),
                        "mae": err.mean(),
                        "zero": base,
                    }
                )
    save(pd.DataFrame(rows), "field")


def robustness(b, a):
    stats = []

    def compare(tag, diff, year, pid, k):
        by_player = diff.groupby(pid).agg(["sum", "size"])
        drop = (diff.sum() - by_player["sum"]) / (len(diff) - by_player["size"])
        lo, hi = paired(diff, year)
        pl, ph = paired(diff, pid)
        stats.append(
            {
                "target": tag,
                "scale": k,
                "n": len(diff),
                "players": len(by_player),
                "delta": diff.mean(),
                "year_lo": lo,
                "year_hi": hi,
                "player_lo": pl,
                "player_hi": ph,
                "omit_min": drop.min(),
                "omit_max": drop.max(),
            }
        )

    deals = pd.read_csv(OUT / "deals.csv")
    initial = deals[deals.scale == 100].set_index(["fa_year", "player_id"])
    t = a[a.season.ge(2020)]
    for k in GRID[1:]:
        d = deals[deals.scale == k].set_index(["fa_year", "player_id"])
        for period, mask in [
            ("all", d.total.gt(0)),
            ("late", d.index.get_level_values(0) >= 2020),
        ]:
            for kind, col in [("fair", "fair_linear"), ("market", "market_linear")]:
                diff = (
                    (d[col] / d.total - 1).abs()
                    - (initial[col] / initial.total - 1).abs()
                ) * 100
                diff = diff[mask & d.pitcher.eq(0)]
                compare(
                    period + "_" + kind,
                    diff,
                    diff.index.get_level_values(0),
                    diff.index.get_level_values(1),
                    k,
                )
        delta = (t.proj + (k / 100 - 1) * t.adj - t.naver).abs() - (
            t.proj - t.naver
        ).abs()
        compare("late_next_naver", delta, t.season, t.player_id, k)
    save(pd.DataFrame(stats), "robustness")
    g = b[(b.pa >= 300) & b.pos.isin(["C", "DH"])][["pid", "season", "pos"]].copy()
    g.season += 1
    linked = g.merge(
        b[KEY + ["off", "pa", "role_runs"]], on=KEY, how="left", validate="1:1"
    )
    linked = linked[linked.season.le(b.season.max())]
    z = []
    for phase, sub in [
        ("early", linked[linked.season < 2020]),
        ("late", linked[linked.season >= 2020]),
    ]:
        for pos, h in sub.groupby("pos"):
            z.append(
                {
                    "period": phase,
                    "pos": pos,
                    "n": len(h),
                    "absent": h.pa.isna().sum(),
                    "pa": h.pa.sum(),
                    "off_600": h.off.sum() * 600 / h.pa.sum(),
                    "role_600": h.role_runs.sum() * 600 / h.pa.sum(),
                }
            )
    save(pd.DataFrame(z), "prior_role")


def main():
    b, lg = league()
    t = external(b)
    gaps(b)
    a = forecasts(b, lg, t)
    opportunity(a)
    replacement(b, lg)
    centering(b)
    fielding(b)
    fa()
    robustness(b, a)


if __name__ == "__main__":
    main()
