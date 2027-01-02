"""정규시즌 경기별 타순표를 선발·교체 출전으로 집계한다."""

import json
from pathlib import Path

import pandas as pd

TEAMS = dict(
    zip(
        ["LT", "OB", "SK", "NC", "LG", "KT", "WO", "HT", "HH", "SS"],
        ["롯데", "두산", "SK", "NC", "LG", "KT", "키움", "KIA", "한화", "삼성"],
    )
)
ROLES = dict(
    zip(
        "포一二三유좌중우지타주투",
        ["C", "1B", "2B", "3B", "SS", "LF", "CF", "RF", "DH", "PH", "PR", "P"],
    )
)
folder = Path("data/raw/official_review/position")


def parse(rows):
    seen = set()
    for order, role, name in rows:
        if not role or not name:
            raise ValueError(rows)
        yield name, role, ROLES[role[0]], order not in seen
        seen.add(order)
    if seen != set("123456789"):
        raise ValueError(rows)


def games(path):
    for p in sorted(path.glob("20*.json")):
        clubs = [TEAMS[p.stem[i : i + 2]] for i in (8, 10)]
        for team, rows in zip(clubs, json.loads(p.read_text("utf8")), strict=True):
            for i, record in enumerate(parse(rows)):
                yield (p.stem, team, i, *record)


def club(year, name):
    if name == "SK" and year >= "2021":
        return "SSG"
    if name == "키움" and year < "2019":
        return "우리" if year == "2008" else "히어로즈" if year == "2009" else "넥센"
    return name


def unique_records(g, year, z, h):
    name = z.player_id.split("_")[0]
    matches = g[g.name == name]
    if name == "이병규" and "2010" <= year <= "2016":
        # LG 동명이인. 상대 선수와 함께 출전한 날은 개인 기록 대조가 끝난 경우에만 사용한다.
        file = folder / f"{year}_lee.json"
        if file.exists():
            mapping = {game: idx for game, idx, _ in json.loads(file.read_text("utf8"))}
            return matches[matches.line == matches.game.map(mapping)]
        return matches.iloc[:0]
    if len(h[h.선수명 == name]) > 1:
        teams = [z.team]
        if z.pid == "75566" and year == "2023":
            teams += ["삼성"]
        if z.pid == "66606" and year == "2025":
            teams += ["KIA"]
        matches = matches[matches.club.isin(teams)]
    return matches


def detail(df, year, expected):
    path = folder / "games" / year
    g = pd.DataFrame(
        games(path), columns=["game", "club", "line", "name", "record", "role", "start"]
    )
    g["club"] = g.club.map(lambda x: club(year, x))
    # 박스스코어가 비어 선발 명단만 받은 경기에서 일자별 기록으로 확인한 교체 출전.
    supplements = []
    for marker in path.glob("partial_*.txt"):
        gid = marker.stem.split("_")[1]
        teams = [club(year, TEAMS[gid[i : i + 2]]) for i in (8, 10)]
        for z in df.itertuples():
            daily = folder / f"{year}_{z.pid}.json"
            name = z.player_id.split("_")[0]
            if (
                z.team not in teams
                or not daily.exists()
                or ((g.game == gid) & (g.name == name)).any()
            ):
                continue
            rows = json.loads(daily.read_text("utf8"))
            if len(rows) == int(z.g) and any(
                r[0].replace(".", "") == gid[4:8]
                and r[1] == teams[1 - teams.index(z.team)]
                for r in rows
            ):
                supplements.append(
                    [gid, z.team, -1, name, "교체 미상", "unknown", False]
                )
    if supplements:
        g = pd.concat(
            [g, pd.DataFrame(supplements, columns=g.columns)], ignore_index=True
        )
    g["DH"] = g.start & g.role.eq("DH")
    g["PH"] = ~g.start & g.role.eq("PH")
    g["PR"] = ~g.start & g.role.eq("PR")
    g["def_start"] = g.start & ~g.DH
    g.to_csv(folder / f"{year}_log.csv", index_label="idx", encoding="utf-8-sig")
    print(year, g.game.nunique(), expected, g.DH.sum(), g.start.sum())
    starters = g[g.start].groupby(["game", "club"]).role.agg(list)
    if g.game.nunique() != expected or len(starters) != 2 * expected:
        raise ValueError((year, "경기 수 불일치"))
    bad = starters[
        starters.map(
            lambda a: set(a) != {"C", "1B", "2B", "3B", "SS", "LF", "CF", "RF", "DH"}
        )
    ]
    if len(bad):
        print(year, "선발 구성 확인", bad.head())
    by_club = g[g.start].groupby(["club", "role"]).size().unstack(fill_value=0)
    by_club.to_csv(folder / f"{year}_club_starts.csv", encoding="utf-8-sig")
    h = pd.DataFrame(
        json.loads(
            (folder.parent / f"kbo/{year}_HitterBasic_Basic1.json").read_text("utf8")
        )
    )
    g["pid"] = ""
    result = []
    by_name = {name: part for name, part in g.groupby("name")}
    for z in df.itertuples():
        x = unique_records(
            by_name.get(z.player_id.split("_")[0], g.iloc[:0]), year, z, h
        )
        count = len(x)
        if x.game.nunique() == count == int(z.g):
            g.loc[x.index, "pid"] = z.pid
        info = x[x.def_start].role.value_counts().to_dict()
        positions = x[x.start].role.value_counts().to_dict()
        majority = next((k for k, v in positions.items() if 2 * v > int(z.g)), "")
        result.append(
            [
                year,
                z.player_id,
                count,
                x.DH.sum(),
                x.PH.sum(),
                x.PR.sum(),
                x.role.eq("unknown").sum(),
                x.def_start.sum(),
                int(z.g) - count,
                int(z.starts) - x.def_start.sum(),
                str(x.club.value_counts().to_dict()),
                str(info),
                majority,
                x.game.nunique() == count == int(z.g),
            ]
        )
    g[g.pid != ""].to_csv(
        folder / f"{year}_players.csv", index=False, encoding="utf-8-sig"
    )
    return pd.DataFrame(
        result,
        columns=[
            "season",
            "player_id",
            "box_G",
            "DH_GS",
            "PH",
            "PR",
            "unknown_sub",
            "box_def_GS",
            "missing_games",
            "diff_GS",
            "clubs",
            "starts_by_pos",
            "box_majority",
            "matched",
        ],
    )


def decide(row):
    if not row.matched:
        return "", "명단 미확정"
    if int(row.g) == 1:
        return "", "단일 경기"
    if row.box_majority == "DH" and not row.proposed:
        return "DH", "지명타자 선발 과반"
    if row.proposed and row.proposed != row.box_majority:
        return "", "선발 교차 확인 보류"
    return row.proposed, row.basis


if __name__ == "__main__":
    from yaio.data import read_raw

    seasons = (
        read_raw("team_seasons")
        .groupby("season")
        .g.apply(lambda a: a.astype(int).sum() // 2)
    )
    df = read_raw("field_review", folder)
    results = []
    for year, n in seasons.items():
        if len(list((folder / "games" / year).glob("20*.json"))) != n:
            continue
        res = detail(df[df.season == year], year, n)
        results.append(res)
        print(res.loc[~res.matched, ["player_id", "missing_games"]].values.tolist())
    merged = df.merge(
        pd.concat(results),
        on=["season", "player_id"],
        how="inner",
        validate="one_to_one",
    )
    merged[["proposed", "reason"]] = [decide(z) for z in merged.itertuples()]
    print(merged.groupby("reason").size())
    merged.to_csv(folder / "roles.csv", index=False, encoding="utf-8-sig")
    if len(merged) != len(df) or not merged.matched.all():
        raise ValueError("일부 시즌 또는 출장 기록 확인 필요")
    if len(merged) == len(df):
        merged.to_csv(folder / "final_review.csv", index=False, encoding="utf-8-sig")
