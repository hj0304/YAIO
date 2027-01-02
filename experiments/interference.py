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
}


def candidates(download=False):
    for s in pd.read_csv(OUT / "other_pa.csv", dtype=str).itertuples():
        file = CACHE / f"{s.season}_{s.pid}.json"
        if not file.exists() and download:
            from experiments.kbo_boxes import daily

            daily(s.season, [s.pid])
        data = json.loads(file.read_text("utf8"))
        assert sum(int(v[3]) for v in data) == int(s.pa)
        for v in data:
            # 일자별 표에는 희생번트와 희생플라이가 없어 박스스코어로 확인한다.
            need = int(v[3]) - int(v[4]) - int(v[13]) - int(v[14])
            if need <= 0:
                continue
            day = s.season + v[0].replace(".", "")
            options = []
            for g in sorted((CACHE / "games" / s.season).glob(day + "*.json")):
                if not any(
                    w[2] == s.name
                    for club in json.loads(g.read_text("utf8"))
                    for w in club
                ):
                    continue
                dest = OUT / "box" / g.name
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
    results = []
    for s, v, need, (game, side, row, notes) in candidates(download):
        events = [(i, a or "") for i, a in enumerate(row[3:-5], 1)]
        sacrifices = sum(a.count("희") for _, a in events)
        left = need - sacrifices
        for inning, a in events:
            direct = "타방" in a
            special = (game, s.pid, inning, a) == ("20150619HHNC0", "77454", 4, "포실")
            if not direct and not special:
                continue
            if special:
                assert any(
                    tag == "실책" and "정범모(4회)" in text for tag, text in notes
                )
                assert v[3:5] == ["3", "2"] and need == 1 and not sacrifices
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
    expected = pd.read_csv(OUT / "other_pa.csv", dtype=str)
    assert (
        z.groupby(["시즌", "선수번호"]).size().to_dict()
        == expected.set_index(["season", "pid"]).extra.astype(int).to_dict()
    )
    z.sort_values("경기").to_csv(
        OUT / "interference.csv", index=False, encoding="utf-8-sig"
    )
    print(z["분류"].value_counts())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    audit(parser.parse_args().download)
