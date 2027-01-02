"""KBO 수비 표를 검산하고 주 포지션 변경 후보를 만든다. 원본 CSV는 수정하지 않는다."""

import json
from pathlib import Path

import pandas as pd

from yaio.data import parse_ip, read_raw

root = Path("data/raw/official_review")
out = root / "position"
positions = dict(
    zip(
        [
            "투수",
            "포수",
            "1루수",
            "2루수",
            "3루수",
            "유격수",
            "좌익수",
            "중견수",
            "우익수",
        ],
        ["P", "C", "1B", "2B", "3B", "SS", "LF", "CF", "RF"],
    )
)
key = ["season", "pid", "POS"]


def save(df, name):
    df.to_csv(out / (name + ".csv"), index=False, encoding="utf-8-sig")


def read(p):
    return pd.DataFrame(json.loads(p.read_text("utf8"))).assign(season=p.name[:4])


def reconcile(first, second):
    combined = pd.concat([first, second], ignore_index=True)
    facts = combined.drop(columns=["순위", "page"]).drop_duplicates()
    if facts.duplicated(key).any():
        raise ValueError("같은 선수·포지션에 서로 다른 기록")
    merged = combined.drop_duplicates(key).copy()
    if len(merged) != len(first):
        raise ValueError("페이지 경계 누락 또는 중복")
    return merged


def defense():
    frames = []
    for p in sorted((root / "kbo").glob("????_Defense_Basic.json")):
        d = read(p)
        if d.duplicated(key).any():
            extra = read(out / "second" / p.name)
            d = reconcile(d, extra)
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d["outs"] = d.IP.map(lambda x: round(parse_ip(x) * 3))
    d["position"] = d.POS.map(positions)
    d[["GS", "G"]] = d[["GS", "G"]].astype(int)
    if d.position.isna().any() or (d.GS > d.G).any():
        raise ValueError("수비 표 형식 확인")
    save(d, "defense")
    return d


def totals(d):
    clubs = read_raw("team_seasons")
    clubs["pitch_outs"] = clubs.ip.map(lambda x: round(parse_ip(x) * 3))
    clubs["games"] = clubs.g.astype(int)
    official = pd.concat(
        read(p) for p in (out / "second").glob("????_team_Defense_Basic.json")
    )
    official["putouts"] = official.PO.astype(int)
    clubs = clubs.merge(
        official.rename(columns={"팀명": "team"})[["season", "team", "putouts"]],
        on=["season", "team"],
        validate="one_to_one",
        how="left",
    )
    if clubs.putouts.isna().any():
        raise ValueError("구단 자살 기록 미확인")
    save(clubs[["season", "team", "pitch_outs", "putouts", "games"]], "team_checks")
    for group, name in [(["season"], "league"), (["season", "team"], "team")]:
        roll = (
            clubs.groupby(group)[["pitch_outs", "games", "putouts"]].sum().reset_index()
        )
        roll = roll.merge(
            pd.DataFrame({"position": list(positions.values())}), how="cross"
        )
        df = (
            d.rename(columns={"팀명": "team"})
            .groupby(group + ["position"])[["GS", "outs"]]
            .sum()
            .reset_index()
        )
        z = roll.merge(df, on=group + ["position"], how="outer", validate="one_to_one")
        z["diff_outs"] = z.outs - z.pitch_outs
        z["diff_starts"] = z.GS - z.games
        save(z, name + "_audit")
        print(name, len(z), z.diff_outs.eq(0).sum(), z.diff_starts.eq(0).sum())


def classify(x, g):
    if x.empty:
        return "수비 기록 없음", ""
    if x.GS.sum() > g or x.G.max() > g:
        raise ValueError("출전 경기 초과")
    leader = x.loc[x.GS.idxmax()]
    pos = leader.position
    if g == 1:
        return "단일 경기", ""
    if 2 * leader.GS <= g:
        return ("복수 수비 위치" if len(x) > 1 else "선발 과반 미달"), ""
    if (
        2 * leader.outs <= x.outs.sum()
        or leader.G <= x.loc[x.position != pos, "G"].max()
    ):
        return "수비 지표 불일치", ""
    return "수비 과반", pos


def review(d, folder):
    b = read_raw("batting_seasons", folder).query('season>="2008"').copy()
    ids = read_raw("ids", root).set_index("id").pid
    b["pid"] = b.player_id.map(ids)
    groups = {k: f for k, f in d[d.position != "P"].groupby(["season", "pid"])}
    rows = []
    for z in b.itertuples():
        x = groups.get((z.season, z.pid), d.iloc[:0]).sort_values(
            ["GS", "outs"], ascending=False
        )
        if z.pid not in ids.values or not x.팀명.eq(z.team).all():
            raise ValueError(z)
        reason, proposed = classify(x, int(z.g))
        desc = " | ".join(f"{i.position} {i.G}/{i.GS}/{i.IP}" for i in x.itertuples())
        rows.append([reason, proposed, desc, x.GS.sum(), x.outs.sum(), len(x)])
    ans = b[["season", "player_id", "pid", "team", "g", "pa", "pos"]].reset_index(
        drop=True
    )
    ans[["basis", "proposed", "position_G_GS_IP", "starts", "outs", "positions"]] = (
        pd.DataFrame(rows)
    )
    return ans


if __name__ == "__main__":
    out.mkdir(exist_ok=True)
    d = defense()
    totals(d)
    df = review(d, out / "baseline" if (out / "baseline").exists() else root.parent)
    save(df, "field_review")
    print(df.basis.value_counts())
    print(df[(df.proposed != "") & (df.proposed != df.pos)].shape)
