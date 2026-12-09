"""수집 현황. FA 계약마다 예측에 쓰는 직전 세 시즌의 기록이 입력됐는지 본다.

실행: python -m yaio.coverage
"""

import pandas as pd

from .data import RAW_DIR, load
from .league import BATTING_TOTALS, PITCHING_TOTALS
from .value import INPUTS

WINDOW = 3  # 예측에 쓰는 시즌 수


def coverage(data_dir=RAW_DIR) -> pd.DataFrame:
    """계약 한 줄마다 직전 세 시즌 가운데 기록이 입력된 시즌 수를 센다.

    player_seasons는 선수 기록(타격 또는 투구), league_seasons는 리그 상수에 쓰는 구단 합계가 다 찬 시즌 수다.
    선수 기록은 가치 계산에 쓰는 칸(yaio.value의 INPUTS)이 다 찬 줄만 센다.
    last_season은 FA 직전 시즌에 그런 기록이 있는지다. 줄이 없으면 예측이 그 시즌을 결장으로 보고, 칸이 비었으면 예측을 내지 않는다.
    """
    table = load("fa_contracts", data_dir)[["fa_year", "player_id"]]
    records = pd.concat(load(name, data_dir).dropna(subset=columns)[["player_id", "season"]] for name, columns in INPUTS.items())
    recorded = set(zip(records.player_id, records.season))
    teams = load("team_seasons", data_dir)
    filled = teams[["g", *BATTING_TOTALS, *PITCHING_TOTALS]].notna().all(axis=1)
    league = set(teams.season[filled.groupby(teams.season).transform("all")])
    windows = [range(year - WINDOW, year) for year in table.fa_year]
    table["player_seasons"] = [sum((p, s) in recorded for s in w) for p, w in zip(table.player_id, windows)]
    table["last_season"] = [(p, year - 1) in recorded for p, year in zip(table.player_id, table.fa_year)]
    table["league_seasons"] = [sum(s in league for s in w) for w in windows]
    return table


def main():
    table = coverage()
    for year, group in table.groupby("fa_year"):
        entered = (group.player_seasons > 0).sum()
        print(f"{year} 시장: 계약 {len(group)}건, 선수 기록 입력 {entered}명, 구단 합계 {group.league_seasons.iloc[0]}/{WINDOW}시즌")
    missing = table[~table.last_season]
    print(f"FA 직전 시즌 기록이 없거나 칸이 빈 선수: {len(missing)}명")
    for year, group in missing.groupby("fa_year"):
        print(f"  {year}: {', '.join(group.player_id.str.split('_').str[0])}")


if __name__ == "__main__":
    main()
