"""KBO 정규시즌 표와 선수 번호 매핑을 사용해 로컬 시즌 기록을 재검증한다."""

import json
from pathlib import Path

import pandas as pd

from yaio.data import read_raw
from yaio.official import compare, numeric_fields

ROOT = Path("data/raw")
REVIEW = ROOT / "official_review"
URL = "https://www.koreabaseball.com/Record/"
PLAYER = {
    "batting": {
        "HitterBasic/Basic1": "g pa ab r h doubles triples hr rbi sh sf",
        "HitterBasic/Basic2": "bb ibb hbp so gdp",
        "Runner/Basic": "sb cs",
    },
    "pitching": {
        "PitcherBasic/Basic1": "g w l sv hld ip h hr bb hbp so r er",
        "PitcherBasic/Basic2": "tbf ibb",
        "PitcherBasic/Detail1": "gs",
    },
}
TEAM = {
    "Hitter/Basic1": "g pa ab rs h doubles triples hr sh sf",
    "Hitter/Basic2": "bb ibb hbp so",
    "Runner/Basic": "sb cs",
    "Pitcher/Basic1": "w l ip p_h p_hr p_bb p_hbp p_so ra er",
}
NAMES = {"doubles": "2B", "triples": "3B", "sh": "SAC", "rs": "R", "ra": "R"}


def cached(year, path, team=False):
    prefix = "team_" if team else ""
    file = REVIEW / "kbo" / f"{year}_{prefix}{path.replace('/', '_')}.json"
    rows = json.loads(file.read_text(encoding="utf8"))
    key = "팀명" if team else "pid"
    index = {row[key]: row for row in rows}
    if not index or len(index) != len(rows):
        raise ValueError(file)
    return index


def reference():
    ids = read_raw("ids", REVIEW).set_index("id").pid
    if not ids.index.is_unique or not ids.is_unique:
        raise ValueError("선수 번호 중복")
    players = {table: read_raw(table + "_seasons", ROOT) for table in PLAYER}
    absent = read_raw("fa_absences", ROOT)
    team = read_raw("team_seasons", ROOT)
    years = set(team.season).union(
        absent.season, *(df.season for df in players.values())
    )
    for year in sorted(years):
        for table, pages in PLAYER.items():
            df = players[table]
            cohort = {ids[k]: k for k in df.player_id.unique()}
            local = df[df.season == year].set_index("player_id")
            roster = None
            for path, fields in pages.items():
                if year < "2001" and path in {"PitcherBasic/Detail1", "Runner/Basic"}:
                    continue
                rows = cached(year, path)
                if roster is None:
                    roster = rows.keys()
                    for k in absent.loc[absent.season == year, "player_id"]:
                        if ids[k] in rows:
                            raise ValueError((year, k, "무출전 충돌"))
                    for pid in roster & cohort.keys():
                        k = cohort[pid]
                        if (
                            k in local.index
                            and rows[pid]["팀명"] != local.at[k, "team"]
                        ):
                            raise ValueError((year, k, "구단 불일치"))
                elif roster != rows.keys():
                    raise ValueError((year, path, "명단 불일치"))
                for pid in sorted(roster & cohort.keys()):
                    row = rows[pid]
                    source = (
                        f"{URL}Player/{path}.aspx | {year} | {pid} | {row['page']}쪽"
                    )
                    for f in fields.split():
                        if year < "2001" and f == "ibb":
                            continue
                        yield (
                            table,
                            year,
                            cohort[pid],
                            f,
                            row[NAMES.get(f, f.upper())],
                            source,
                        )
        if year < "2008":
            continue
        for path, fields in TEAM.items():
            for club, row in cached(year, path, True).items():
                source = f"{URL}Team/{path}.aspx | {year}"
                for f in fields.split():
                    yield (
                        "team",
                        year,
                        club,
                        f,
                        row[NAMES.get(f, f.removeprefix("p_").upper())],
                        source,
                    )
                if path == "Pitcher/Basic1":
                    draws = int(row["G"]) - int(row["W"]) - int(row["L"])
                    yield "team", year, club, "d", str(draws), source + " G-W-L"
    # 2000년까지 웹 표의 두 항목은 전원 0이고 주루 표도 없다. 이 구간만 기록대백과 대조값을 쓴다.
    for x in read_raw("ledger", REVIEW).itertuples():
        if (
            x.season < "2001"
            and x.field in {"gs", "ibb", "sb", "cs"}
            and "기록대백과" in x.source
        ):
            yield x.table, x.season, x.id, x.field, x.official, x.source


if __name__ == "__main__":
    ref = pd.DataFrame(
        reference(), columns=["table", "season", "id", "field", "official", "source"]
    )
    result = compare(pd.concat(numeric_fields(ROOT)), ref)
    result.to_csv(REVIEW / "web_comparison.csv", index=False, encoding="utf-8-sig")
    print(result.groupby("table").match.agg(["sum", "size"]))
    if not result.match.all():
        print(result[~result.match].head(10).to_string(index=False))
        raise SystemExit(1)
