"""웹 페이지에서 직접 복사한 기록 표를 data/raw의 CSV에 넣는다.

표의 컬럼 이름 줄을 읽어 우리 컬럼에 맞추므로 컬럼 순서와 개수는 달라도 된다.
같은 줄을 다시 넣으면 이번 표에 있는 칸만 덮어쓴다. 표 여러 개에 나뉜 기록은 차례로 넣으면 한 줄로 합쳐진다.

실행 (표를 복사한 뒤):
  python -m yaio.paste batting 양의지_19870605 --pos C
  python -m yaio.paste pitching 원태인_20000406
  python -m yaio.paste team-batting 2026
  python -m yaio.paste team-pitching 2026
  python -m yaio.paste team-record 2026
표는 클립보드에서 읽는다. 파일에 저장해 두었다면 끝에 그 경로를 적는다.
"""

import argparse
import csv
import re
from pathlib import Path

from .data import COLUMNS, RAW_DIR
from .validate import KEYS

_KEYS = {"연도": "season", "년도": "season", "시즌": "season", "YEAR": "season", "SEASON": "season", "팀명": "team", "팀": "team", "구단": "team", "소속": "team", "TEAM": "team"}
_BATTING = {
    "G": "g", "경기": "g", "PA": "pa", "타석": "pa", "AB": "ab", "타수": "ab", "H": "h", "안타": "h",
    "2B": "doubles", "2루타": "doubles", "3B": "triples", "3루타": "triples", "HR": "hr", "홈런": "hr",
    "SB": "sb", "도루": "sb", "CS": "cs", "도루실패": "cs", "도실": "cs", "도루자": "cs",
    "BB": "bb", "볼넷": "bb", "4구": "bb", "IBB": "ibb", "고의4구": "ibb", "고4": "ibb",
    "HBP": "hbp", "사구": "hbp", "몸에맞는볼": "hbp", "SO": "so", "삼진": "so", "K": "so",
    "SAC": "sh", "SH": "sh", "희생번트": "sh", "희타": "sh", "SF": "sf", "희생플라이": "sf", "희비": "sf",
}
_PITCHING = {
    "G": "g", "경기": "g", "W": "w", "승": "w", "L": "l", "패": "l", "IP": "ip", "이닝": "ip",
    "H": "h", "피안타": "h", "HR": "hr", "피홈런": "hr", "BB": "bb", "볼넷": "bb", "4구": "bb",
    "HBP": "hbp", "사구": "hbp", "몸에맞는볼": "hbp", "SO": "so", "삼진": "so", "탈삼진": "so", "K": "so",
    "R": "r", "실점": "r", "ER": "er", "자책점": "er", "자책": "er",
}
_TEAM_PITCHING = {"h": "p_h", "hr": "p_hr", "bb": "p_bb", "hbp": "p_hbp", "so": "p_so", "r": "ra"}

# 종류: (넣을 표, 명령줄에서 받는 키 컬럼, 컬럼 이름 대응)
KINDS = {
    "batting": ("batting_seasons", "player_id", _KEYS | _BATTING | {
        "R": "r", "득점": "r", "RBI": "rbi", "타점": "rbi", "GDP": "gdp", "GIDP": "gdp", "병살타": "gdp", "병살": "gdp",
    }),
    "pitching": ("pitching_seasons", "player_id", _KEYS | _PITCHING | {
        "GS": "gs", "선발": "gs", "SV": "sv", "세이브": "sv", "HLD": "hld", "홀드": "hld", "TBF": "tbf", "타자": "tbf",
        "IBB": "ibb", "고의4구": "ibb", "고4": "ibb",
    }),
    "team-batting": ("team_seasons", "season", _KEYS | _BATTING | {"R": "rs", "득점": "rs"}),
    "team-pitching": ("team_seasons", "season", _KEYS | {
        label: _TEAM_PITCHING.get(column, column) for label, column in _PITCHING.items()
    }),
    "team-record": ("team_seasons", "season", _KEYS | {
        "G": "g", "경기": "g", "W": "w", "승": "w", "L": "l", "패": "l", "D": "d", "T": "d", "무": "d", "무승부": "d",
    }),
}
_TOTALS = {"합계", "통산", "계", "TOTAL"}
# 종류마다 꼭 있어야 하는 컬럼. 다른 종류의 표를 잘못 넣는 것을 막는다
_REQUIRED = {"batting": "ab", "pitching": "ip", "team-batting": "ab", "team-pitching": "ip", "team-record": "w"}


def _label(cell: str) -> str:
    return re.sub(r"\s", "", cell).upper()


def _clean(cell: str) -> str:
    cell = cell.strip()
    return "" if cell in {"-", "–"} else cell.replace(",", "")


def parse(text: str, aliases: dict, key: str) -> tuple[dict, set]:
    """복사한 표를 {key 칸의 값: {컬럼: 값}}으로 바꾼다. 쓰지 않은 컬럼 이름도 함께 돌려준다.

    key는 줄을 구분하는 컬럼이다(선수 표는 season, 구단 표는 team). 합계 줄처럼 key 칸이 맞지 않는 줄은 건너뛴다.
    표가 여러 개 이어져 있으면 컬럼 이름 줄이 나올 때마다 대응을 다시 잡고, 같은 key의 줄은 하나로 합친다.
    """
    rows, unused, columns = {}, set(), None
    for line in text.splitlines():
        cells = line.split("\t")
        named = [aliases.get(_label(cell)) for cell in cells]
        if key in named and len(set(named) - {None}) >= 3:  # 컬럼 이름 줄
            columns, seen = named, set()
            unused.update(cell.strip() for cell, name in zip(cells, named) if name is None and cell.strip())
            continue
        if columns is None:
            continue
        row = {name: _clean(cell) for name, cell in zip(columns, cells) if name}
        value = row.pop(key, "")
        valid = re.fullmatch(r"\d{4}", value) if key == "season" else value and value.upper() not in _TOTALS
        if not valid:
            continue
        if value in seen:
            raise ValueError(f"{value} 줄이 표 하나에 두 번 나온다. 시즌 중 팀을 옮긴 기록이면 합친 값을 직접 입력한다.")
        seen.add(value)
        rows.setdefault(value, {}).update({name: cell for name, cell in row.items() if cell})
    return rows, unused


def store(kind: str, fixed: str, text: str, data_dir=RAW_DIR, pos: str = "") -> str:
    """복사한 표(text)를 kind에 맞는 CSV에 넣고 결과 요약을 돌려준다. fixed는 player_id나 season이다."""
    name, fixed_column, aliases = KINDS[kind]
    key = "team" if fixed_column == "season" else "season"
    rows, unused = parse(text, aliases, key)
    if not rows:
        raise ValueError("표에서 넣을 줄을 찾지 못했다. 컬럼 이름 줄부터 탭으로 구분된 표를 복사했는지 확인한다.")

    path = Path(data_dir) / f"{name}.csv"
    with open(path, encoding="utf-8-sig", newline="") as file:
        table = list(csv.DictReader(file))
    by_key = {tuple(line[column] for column in KEYS[name]): line for line in table}
    touched, added = [], 0
    for value, row in rows.items():
        row |= {key: value, fixed_column: fixed}
        index = tuple(row[column] for column in KEYS[name])
        if index not in by_key:
            by_key[index] = dict.fromkeys(COLUMNS[name], "")
            table.append(by_key[index])
            added += 1
        by_key[index].update(row)
        if pos and name == "batting_seasons" and not by_key[index]["pos"]:
            by_key[index]["pos"] = pos
        touched.append(by_key[index])
    required = _REQUIRED[kind]
    if any(not line[required] for line in touched):
        raise ValueError(
            f"{required} 컬럼이 빈 줄이 있어 넣지 않았다. {kind} 표가 맞는지 확인한다. "
            f"기록이 표 여러 개에 나뉘어 있으면 {required}가 있는 표를 먼저 넣는다."
        )
    with open(path, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, COLUMNS[name])
        writer.writeheader()
        writer.writerows(table)

    blank = [column for column in COLUMNS[name] if any(not line[column] for line in touched)]
    summary = [f"{path.name}: 새 줄 {added}개, 고친 줄 {len(touched) - added}개"]
    if unused:
        summary.append(f"쓰지 않은 컬럼: {', '.join(sorted(unused))}")
    if blank:
        summary.append(f"아직 빈 컬럼: {', '.join(blank)}")
    return "\n".join(summary)


def clipboard() -> str:
    """클립보드의 글자. 비어 있거나 글자가 아니면 빈 문자열이다."""
    import tkinter

    root = tkinter.Tk()
    root.withdraw()
    try:
        return root.clipboard_get()
    except tkinter.TclError:
        return ""
    finally:
        root.destroy()


def main(argv=None):
    parser = argparse.ArgumentParser(description="복사한 기록 표를 data/raw에 넣는다.")
    parser.add_argument("kind", choices=KINDS)
    parser.add_argument("key", help="선수 표는 player_id, 구단 표는 시즌 연도")
    parser.add_argument("file", nargs="?", help="표를 저장해 둔 파일. 없으면 클립보드에서 읽는다")
    parser.add_argument("--pos", default="", help="타격 표에서 pos가 빈 줄에 넣을 포지션")
    args = parser.parse_args(argv)
    text = Path(args.file).read_text(encoding="utf-8-sig") if args.file else clipboard()
    try:
        print(store(args.kind, args.key, text, pos=args.pos))
    except ValueError as error:
        raise SystemExit(str(error))
    print("이어서 python -m yaio.validate 로 검산한다.")


if __name__ == "__main__":
    main()
