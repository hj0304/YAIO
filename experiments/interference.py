"""포지션 연구의 미분류 타석을 KBO 선수 일자별 표 및 경기별 기록과 비교한다."""

import argparse
import json
from pathlib import Path

import pandas as pd

from experiments.position_study import OUT
from yaio.data import RAW_DIR

CACHE = Path(RAW_DIR) / "official_review" / "position"
CODES = {
    "삼성": "SS",
    "한화": "HH",
    "NC": "NC",
    "LG": "LG",
    "두산": "OB",
    "KIA": "HT",
    "롯데": "LT",
    "SK": "SK",
    "SSG": "SK",
    "우리": "WO",
    "넥센": "WO",
    "키움": "WO",
    "KT": "KT",
    "현대": "HD",
    "히어로즈": "WO",
}


def pool():
    from yaio.plate import plate_totals

    pieces = []
    # 리그 전원은 구단 합계와 동일한 기간만 사용한다. 이전 시즌은 프로젝트 선수만 대조한다.
    teams = pd.read_csv(Path(RAW_DIR) / "team_seasons.csv")
    for season in sorted(teams.season.unique()):

        def read(kind, y=season):
            file = CACHE.parent / "kbo" / f"{y}_HitterBasic_Basic{kind}.json"
            return pd.DataFrame(json.loads(file.read_text("utf8"))).set_index("pid")

        t = read(1).join(read(2)[["BB", "HBP"]], validate="1:1")
        t = (
            t[["선수명", "PA", "AB", "SAC", "SF", "BB", "HBP"]]
            .rename(columns={"선수명": "name", "SAC": "sh"})
            .rename(columns=str.lower)
        )
        pieces.append(t.reset_index().assign(season=season))
    raw = pd.read_csv(Path(RAW_DIR) / "batting_seasons.csv")
    ids = pd.read_csv(CACHE.parent / "ids.csv", dtype=str).set_index("id").pid
    raw["pid"] = raw.player_id.map(ids)
    if raw.pid.isna().any():
        raise ValueError("선수 번호 매핑 누락")
    fields = ["season", "pid", "name", "pa", "ab", "bb", "hbp", "sh", "sf"]
    older = raw[~raw.season.isin(teams.season)].copy()
    older["name"] = older.player_id.str.split("_").str[0]
    allrows = pd.concat([*pieces, older[fields]], ignore_index=True)
    for col in fields[3:]:
        allrows[col] = pd.to_numeric(allrows[col], errors="raise")
    allrows["extra"] = allrows.pa - plate_totals(allrows)
    if (
        allrows.extra.isna().any()
        or (allrows.extra < 0).any()
        or allrows.duplicated(["season", "pid"]).any()
    ):
        raise ValueError("원본 타석 항목 누락, 중복 또는 음수 차이")
    return allrows, raw, teams


def paths(s, day, download):
    if (CACHE / "games" / s.season).is_dir():
        for f in sorted((CACHE / "games" / s.season).glob(day + "*.json")):
            if any(
                w[2] == s.name for club in json.loads(f.read_text("utf8")) for w in club
            ):
                yield OUT / "box" / f.name
    else:
        cal = OUT / "earlier" / (day[:6] + ".json")
        if not cal.exists() and download:
            import re

            from experiments.kbo_boxes import sched

            month = sched(int(s.season), int(day[4:6]))
            games = [
                m[1]
                for row in month["rows"]
                for x in row["row"]
                if (m := re.search(r"gameId=(\w+)&section=REVIEW", x["Text"] or ""))
            ]
            cal.parent.mkdir(exist_ok=True, parents=True)
            cal.write_text(json.dumps(games))
        for g in json.loads(cal.read_text()):
            if g[:8] == day:
                yield cal.parent / (g + ".json")


def candidates(expected, download=False):
    for s in expected.itertuples():
        file = CACHE / f"{s.season}_{s.pid}.json"
        if not file.exists() and download:
            from experiments.kbo_boxes import daily

            daily(s.season, [s.pid])
        data = json.loads(file.read_text("utf8"))
        if sum(int(v[3]) for v in data) != int(s.pa):
            raise ValueError(f"{s.season} {s.pid} 일자별 타석 불일치")
        for v in data:
            # 일자별 표에는 희생번트와 희생플라이가 없어 박스스코어로 확인한다.
            need = int(v[3]) - int(v[4]) - int(v[13]) - int(v[14])
            if need <= 0:
                continue
            day = s.season + v[0].replace(".", "")
            options = []
            for g in paths(s, day, download):
                if CODES[v[1]] not in g.stem[8:12]:
                    continue
                dest = g
                if not dest.exists() and download:
                    from experiments.kbo_boxes import box

                    dest.parent.mkdir(exist_ok=True, parents=True)
                    tables = box(s.season, g.stem)["tables"][:3]
                    dest.write_text(
                        json.dumps(
                            [
                                [[j["Text"] for j in rr["row"]] for rr in t["rows"]]
                                for t in tables
                            ],
                            ensure_ascii=False,
                        ),
                        encoding="utf8",
                    )
                tables = json.loads(dest.read_text("utf8"))
                for side, club in enumerate(tables[1:]):
                    if CODES[v[1]] != g.stem[10 - 2 * side : 12 - 2 * side]:
                        continue
                    for row in club:
                        if row[2] == s.name and row[-5:-1] == [v[4], v[6], v[10], v[5]]:
                            options.append((g.stem, side, row, tables[0]))
            if len(options) != 1:
                raise ValueError((s.name, day, v, options))
            yield s, v, need, options[0]


def audit(download=False):
    from yaio.plate import plate_totals

    universe, raw, teams = pool()
    expected = universe[universe.extra.gt(0)].astype(str)
    results = []
    for s, v, need, (game, side, row, notes) in candidates(expected, download):
        events = [(i, a or "") for i, a in enumerate(row[3:-5], 1)]
        sacrifices = sum(a.count("희") for _, a in events)
        left = need - sacrifices
        for inning, a in events:
            direct = "타방" in a
            special = (game, s.pid, inning, a) == ("20150619HHNC0", "77454", 4, "포실")
            if not direct and not special:
                continue
            if special:
                confirmed = any(
                    tag == "실책" and "정범모(4회)" in text for tag, text in notes
                )
                if not confirmed or v[3:5] != ["3", "2"] or need != 1 or sacrifices:
                    raise ValueError("2015년 김종호 포수 실책 증빙 불일치")
            left -= 1
            results.append(
                {
                    "시즌": s.season,
                    "선수번호": s.pid,
                    "선수": s.name,
                    "경기": game,
                    "상대": v[1],
                    "이닝": str(inning) + ("초" if side == 0 else "말"),
                    "타석": v[3],
                    "타수": v[4],
                    "볼넷": v[13],
                    "사구": v[14],
                    "희생타": sacrifices,
                    "원표기": a,
                    "분류": "타격방해 직접 표기"
                    if direct
                    else "포수 타격방해 정황 대조",
                    "경기표": f"https://www.koreabaseball.com/Schedule/GameCenter/Main.aspx?gameDate={game[:8]}&gameId={game}&section=REVIEW",
                    "일자별": f"https://www.koreabaseball.com/Record/Player/HitterDetail/Daily.aspx?playerId={s.pid}",
                }
            )
        if left:
            raise ValueError((s.name, game, left, row))
    z = pd.DataFrame(results)
    z["팀코드"] = [
        g[8:10] if inning.endswith("초") else g[10:12]
        for g, inning in zip(z.경기, z.이닝, strict=True)
    ]
    if (
        z.groupby(["시즌", "선수번호"]).size().to_dict()
        != expected.set_index(["season", "pid"]).extra.astype(int).to_dict()
    ):
        raise ValueError("선수별 방해 출루 증빙 건수 불일치")
    OUT.mkdir(parents=True, exist_ok=True)
    z["시즌"] = z["시즌"].astype(int)
    league = z[z.시즌.isin(teams.season)]
    league.sort_values("경기").to_csv(
        OUT / "interference.csv", index=False, encoding="utf-8-sig"
    )
    z.sort_values("경기").to_csv(
        OUT / "interference_all.csv", index=False, encoding="utf-8-sig"
    )
    by_player = z.groupby(["시즌", "선수번호"]).size()
    by_team = league.groupby(["시즌", "팀코드"]).size()

    def totals(frame, key, counts, table):
        index = pd.MultiIndex.from_arrays([frame.season, key])
        verified = counts.reindex(index, fill_value=0).to_numpy()
        if not (frame.pa == plate_totals(frame) + verified).all():
            raise ValueError(f"{table} 경기 기록과 타석 불일치")
        return pd.DataFrame(
            {
                "table": table,
                "season": frame.season,
                "id": frame.team if table == "team_seasons" else frame.player_id,
                "interference": verified,
            }
        )

    a = totals(raw, raw.pid, by_player, "batting_seasons")
    b = totals(teams, teams.team.map(CODES), by_team, "team_seasons")
    if b.interference.sum() != len(league):
        raise ValueError("구단별 합계 불일치")
    pd.concat([a, b]).to_csv(
        Path(RAW_DIR) / "pa_interference.csv", index=False, encoding="utf-8-sig"
    )
    print(
        "league",
        len(league),
        "players",
        a.interference.sum(),
        "teams",
        b.interference.sum(),
    )
    print(z["분류"].value_counts())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    audit(parser.parse_args().download)
