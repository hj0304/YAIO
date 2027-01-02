"""KBO 경기 리뷰의 타순ㆍ역할ㆍ이름만 로컬에 저장한다."""

import argparse
import json
import re
import time
from pathlib import Path

import requests

root = Path("data/raw/official_review/position")
session = requests.Session()

session.headers.update(
    {
        "Referer": "https://www.koreabaseball.com/Schedule/Schedule.aspx",
        "X-Requested-With": "XMLHttpRequest",
    }
)


def get(name, **data):
    time.sleep(0.35)
    res = session.post(
        "https://www.koreabaseball.com/ws/Schedule.asmx/Get" + name,
        data={"leId": 1, **data},
        timeout=15,
    )
    res.raise_for_status()
    return res.json()


def sched(y, m):
    return get(
        "ScheduleList", srIdList="0,9,6", seasonId=y, gameMonth=f"{m:02}", teamId=""
    )


def box(y, g):
    return get("BoxScore", srId=0, seasonId=y, gameId=g)


def lineup(y, g, sr=0):
    data = get("LineUpAnalysis", srId=sr, seasonId=y, gameId=g)
    if not data[0][0]["LINEUP_CK"]:
        raise ValueError(g)
    teams = {}
    for info, table in zip(data[1:3], data[3:5], strict=True):
        club = info[0]["T_ID"]
        assert info[0]["G_ID"] == g
        codes = dict(
            zip(
                [
                    "포수",
                    "1루수",
                    "2루수",
                    "3루수",
                    "유격수",
                    "좌익수",
                    "중견수",
                    "우익수",
                    "지명타자",
                    "투수",
                ],
                "포一二三유좌중우지투",
            )
        )
        starters = []
        for row in json.loads(table[0])["rows"]:
            order, pos, name = [j["Text"] for j in row["row"][:3]]
            if order in "123456789" and order:
                starters.append([order, codes[pos], name])
        if len(starters) != 9:
            raise ValueError(starters)
        teams[club] = starters
    return [teams[g[8:10]], teams[g[10:12]]]


def collect(y):
    out = root / "games" / str(y)
    out.mkdir(exist_ok=True, parents=True)
    games = []
    for month in range(3, 12):
        p = out / f"m{month}.json"
        if not p.exists():
            data = sched(y, month)
            g = [
                m[1]
                for row in data["rows"]
                for x in row["row"]
                if (m := re.search(r"gameId=(\w+)&section=REVIEW", x["Text"] or ""))
            ]
            p.write_text(json.dumps(g))
        games.extend(json.loads(p.read_text()))
    print(y, len(games), len(set(games)), flush=True)
    for n, g in enumerate(sorted(set(games), reverse=True)):
        p = out / f"{g}.json"
        if p.exists():
            continue
        for i in range(3):
            try:
                data = box(y, g)["tables"]
                lineups = [
                    [[j["Text"] for j in row["row"][:3]] for row in t["rows"]]
                    for t in data[1:3]
                ]
                if len(lineups) != 2 or min(map(len, lineups)) < 9:
                    lineups = lineup(y, g)
                    (out / f"partial_{g}.txt").write_text(
                        "KBO LineUpAnalysis starters only"
                    )
                p.write_text(json.dumps(lineups, ensure_ascii=False), encoding="utf8")
                break
            except (requests.RequestException, ValueError, KeyError):
                if i == 2:
                    raise
                time.sleep(3)
        if n % 100 == 0:
            print(n, g, flush=True)


from collections import defaultdict


def find(y):
    logs = defaultdict(list)
    for row in json.loads((root / f"{y}_97109.json").read_text("utf8")):
        logs[row[0].replace(".", "")].append(row)
    dest = root / "twins"
    dest.mkdir(exist_ok=True)
    unresolved = []
    matches = []
    for date, stats in logs.items():
        files = sorted(
            p
            for p in (root / f"games/{y}").glob(f"{y}{date}*.json")
            if "LG" in p.stem[8:]
        )
        for f in files:
            idx = 0 if f.stem[8:10] == "LG" else 1
            team = json.loads(f.read_text("utf8"))[idx]
            candidates = [i for i, row in enumerate(team) if row[2] == "이병규"]
            if not candidates:
                continue
            if len(candidates) == 1 and len(files) == 1:
                chosen = candidates[0]
            else:
                p = dest / f.name
                if not p.exists():
                    data = box(y, f.stem)["tables"][idx + 1]["rows"]
                    lines = {
                        str(i): [j["Text"] for j in data[i]["row"][-5:]]
                        for i in candidates
                    }
                    p.write_text(json.dumps(lines))
                lines = json.loads(p.read_text())
                selected = [
                    i
                    for i in candidates
                    if any(
                        lines[str(i)] == [z[4], z[6], z[10], z[5], z[-1]] for z in stats
                    )
                ]
                if len(selected) != 1:
                    unresolved.append((f.stem, lines, stats))
                    continue
                chosen = selected[0]
            matches.append([f.stem, chosen, team[chosen][1]])
    print(y, len(matches), len(unresolved), unresolved[:1], flush=True)
    (root / f"{y}_lee.json").write_text(
        json.dumps(matches, ensure_ascii=False), encoding="utf8"
    )


def daily(year, players=("97109", "76100")):
    from experiments.kbo_collect import fetch, form

    for pid in players:
        file = root / f"{year}_{pid}.json"
        if file.exists():
            continue
        url = (
            "https://www.koreabaseball.com/Record/Player/HitterDetail/Daily.aspx?playerId="
            + pid
        )
        doc = fetch(url)
        d = form(doc)
        k = next(x for x in d if x.endswith("ddlYear"))
        d[k] = str(year)
        d["__EVENTTARGET"] = k
        a = fetch(url, d)
        rows = [
            [j.text_content().strip() for j in t.xpath("td")]
            for t in a.xpath("//table/tbody/tr")
        ]
        if not rows:
            raise ValueError((pid, year))
        file.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("start", type=int)
    parser.add_argument("end", type=int)
    args = parser.parse_args()
    if not 2008 <= args.start <= args.end:
        parser.error("연도 확인 필요")
    session.get(
        "https://www.koreabaseball.com/Schedule/Schedule.aspx", timeout=20
    ).raise_for_status()
    for y in range(args.start, args.end + 1):
        collect(y)
        if any((root / "games" / str(y)).glob("partial_*.txt")):
            from yaio.data import read_raw

            ids = read_raw("ids", root.parent).set_index("id").pid
            df = read_raw("batting_seasons")
            # 선발 기록만 남은 경기의 교체 출전은 선수별 일자 표와 다시 대조한다.
            for marker in (root / "games" / str(y)).glob("partial_*.txt"):
                from experiments.kbo_lineups import TEAMS, club

                gid = marker.stem.split("_")[1]
                teams = [club(str(y), TEAMS[gid[i : i + 2]]) for i in (8, 10)]
                subset = df[(df.season == str(y)) & df.team.isin(teams)]
                daily(y, subset.player_id.map(ids).unique())
        if 2010 <= y <= 2016:
            daily(y)
            find(y)
