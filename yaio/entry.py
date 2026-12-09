"""기록 입력 도우미. 아직 없는 기록을 급한 순서로 하나씩 묻고, 복사해 둔 표를 클립보드에서 읽어 넣는다.

실행: python -m yaio.entry

순서는 최근 FA 시장부터다. 시장마다 직전 세 시즌의 구단 합계를 먼저, 그 시장 선수의 시즌별 기록을 다음에 묻는다.
표를 넣는 방법과 규칙은 yaio.paste와 같다.
"""

import pandas as pd

from .coverage import WINDOW, coverage
from .data import RAW_DIR, load
from .league import BATTING_TOTALS, PITCHING_TOTALS
from .paste import clipboard, store
from .validate import POSITIONS

# 구단 표 종류: (yaio.paste의 종류, 채워져야 하는 컬럼, 안내 문구)
_TEAM_TABLES = [
    ("team-batting", BATTING_TOTALS, "구단별 타격 합계"),
    ("team-pitching", PITCHING_TOTALS, "구단별 투구 합계"),
    ("team-record", ["g", "w", "l", "d"], "구단별 승패무"),
]


def _blank(teams: pd.DataFrame, season: int, columns: list[str]) -> list[str]:
    """그 시즌의 구단 줄에서 한 칸이라도 빈 컬럼. 줄이 없으면 전부다."""
    rows = teams[teams.season == season]
    return [column for column in columns if rows.empty or rows[column].isna().any()]


def todo(data_dir=RAW_DIR) -> list[tuple[str, str, str, str]]:
    """아직 넣지 않은 표의 목록. 한 줄은 (yaio.paste의 종류, 키, 포지션, 안내 문구)다.

    구단 표는 필요한 컬럼이 하나라도 비어 있으면 묻는다. 일부만 찬 표는 안내 문구에 남은 컬럼을 적는다.
    선수는 FA 직전 시즌의 기록이 없거나 가치 계산에 쓰는 칸이 비었을 때 묻는다.
    포지션이 빈칸인 선수는 메모에 "투수"가 있으면 투수로 본다.
    """
    contracts = load("fa_contracts", data_dir).join(coverage(data_dir)[["last_season"]])
    teams = load("team_seasons", data_dir)
    tasks, asked = [], set()
    for year in sorted(contracts.fa_year.unique(), reverse=True):
        for season in range(year - 1, year - WINDOW - 1, -1):
            for kind, columns, label in _TEAM_TABLES:
                blank = _blank(teams, season, columns)
                if (kind, season) not in asked and blank:
                    asked.add((kind, season))
                    left = "" if len(blank) == len(columns) else f" (남은 컬럼: {', '.join(blank)})"
                    tasks.append((kind, str(season), "", f"{season} 시즌 {label}{left}"))
        for row in contracts[(contracts.fa_year == year) & ~contracts.last_season].itertuples():
            if row.player_id in asked:
                continue
            asked.add(row.player_id)
            pitcher = row.position in ("SP", "RP") or (pd.isna(row.position) and "투수" in str(row.note))
            pos = row.position if row.position in POSITIONS else ""
            label = f"{row.player_id.split('_')[0]} ({year} 시장, {'투수' if pitcher else '타자'}) 시즌별 기록"
            tasks.append(("pitching" if pitcher else "batting", row.player_id, pos, label))
    return tasks


def main():
    tasks = todo()
    if not tasks:
        print("넣을 기록이 없다.")
        return
    print(f"넣을 표가 {len(tasks)}개 있다. 표를 컬럼 이름 줄부터 복사한 뒤 Enter를 누른다. s는 건너뛰기, q는 끝내기다.")
    previous = ""
    for number, (kind, key, pos, label) in enumerate(tasks, 1):
        while (answer := input(f"[{number}/{len(tasks)}] {label} > ").strip().lower()) not in ("s", "q"):
            text = clipboard()
            if text and text == previous:  # Enter만 누르면 앞 선수의 표가 이 선수 이름으로 들어간다
                print("방금 넣은 표와 같다. 새 표를 복사한 뒤 다시 Enter를 누른다.")
                continue
            try:
                print(store(kind, key, text, pos=pos))
            except ValueError as error:
                print(error)
                continue
            previous = text
            # 구단 합계는 표 여러 개에 나뉘어 있다. 필요한 컬럼이 다 찰 때까지 같은 표를 다시 묻는다
            columns = next((columns for name, columns, _ in _TEAM_TABLES if name == kind), [])
            blank = _blank(load("team_seasons"), int(key), columns) if columns else []
            if not blank:
                break
            print(f"아직 빈 컬럼: {', '.join(blank)}. 이 컬럼이 있는 표를 복사한 뒤 Enter를 누른다. 없으면 s로 넘어간다.")
        if answer == "q":
            break
    print("이어서 python -m yaio.validate 로 검산한다.")


if __name__ == "__main__":
    main()
