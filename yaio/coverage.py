"""수집 현황. FA 계약마다 성적 예측과 시장가에 필요한 시즌을 따로 확인한다.

실행: python -m yaio.coverage
"""

import pandas as pd

from .data import RAW_DIR, load
from .fa_price import RECENT_SEASONS
from .league import BATTING_TOTALS, PITCHING_TOTALS
from .projection import BATTER_WEIGHTS, PITCHER_WEIGHTS
from .value import INPUTS

WINDOW = max(RECENT_SEASONS, len(BATTER_WEIGHTS), len(PITCHER_WEIGHTS))


def coverage(data_dir=RAW_DIR) -> pd.DataFrame:
    """계약마다 타자·투수별 예측 기간과 시장가용 최근 기록 기간의 충족 수를 센다.

    player_seasons는 선수 기록(타격 또는 투구), league_seasons는 리그 상수에 쓰는 구단 합계가 다 찬 시즌 수다.
    선수 기록은 가치 계산에 쓰는 칸(yaio.value의 INPUTS)이 다 찬 줄만 센다.
    last_season은 FA 직전 시즌에 그런 기록이 있는지다. 줄이 없으면 예측이 그 시즌을 결장으로 보고, 칸이 비었으면 예측을 내지 않는다.
    """
    contracts = load("fa_contracts", data_dir)
    table = contracts[["fa_year", "player_id"]].copy()
    batting, pitching = (load(name, data_dir) for name in ("batting_seasons", "pitching_seasons"))
    is_pitcher = contracts.position.isin(["SP", "RP"]) | (
        contracts.position.isna() & contracts.player_id.isin(pitching.player_id) & ~contracts.player_id.isin(batting.player_id))
    table["window"] = is_pitcher.map({True: len(PITCHER_WEIGHTS), False: len(BATTER_WEIGHTS)})
    recorded = set()
    for role, data, name in [(False, batting, "batting_seasons"), (True, pitching, "pitching_seasons")]:
        valid = data.dropna(subset=INPUTS[name])
        recorded.update((role, pid, season) for pid, season in zip(valid.player_id, valid.season))
    teams = load("team_seasons", data_dir)
    filled = teams[["g", *BATTING_TOTALS, *PITCHING_TOTALS]].notna().all(axis=1)
    league = set(teams.season[filled.groupby(teams.season).transform("all")])
    windows = [range(year - n, year) for year, n in zip(table.fa_year, table.window)]
    history = [[(role, p, year - i) in recorded for i in range(1, WINDOW + 1)]
               for role, p, year in zip(is_pitcher, table.player_id, table.fa_year)]
    table["player_seasons"] = [sum(row[:n]) for row, n in zip(history, table.window)]
    table["last_season"] = [row[0] for row in history]
    table["recent_seasons"] = [sum(row[:RECENT_SEASONS]) for row in history]
    table["recent_league"] = [sum(year - i in league for i in range(1, RECENT_SEASONS + 1)) for year in table.fa_year]
    table["league_seasons"] = [sum(s in league for s in w) for w in windows]
    return table


def main():
    table = coverage()
    for year, group in table.groupby("fa_year"):
        print(f"{year} 시장: 예측 기간 기록 {group.player_seasons.sum()}/{group.window.sum()}시즌, "
              f"시장가 기록 {group.recent_seasons.sum()}/{len(group) * RECENT_SEASONS}시즌, "
              f"시장가 구단 합계 {group.recent_league.iloc[0]}/{RECENT_SEASONS}시즌")
    missing = table[~table.last_season]
    print(f"FA 직전 시즌 기록이 없거나 칸이 빈 선수: {len(missing)}명")
    for year, group in missing.groupby("fa_year"):
        print(f"  {year}: {', '.join(group.player_id.str.split('_').str[0])}")


if __name__ == "__main__":
    main()
