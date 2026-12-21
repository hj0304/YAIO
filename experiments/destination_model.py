"""행선지 예측 모형에 무엇을 넣을지 고른 비교 실험. 실행: python experiments/destination_model.py

모든 줄은 같은 검증을 거친다. 시장 하나를 빼고 나머지 시장의 계약으로 학습해 그 시장의 계약을 예측한다.
- stay_brier: 원 소속구단에 남을 확률의 Brier 점수. 작을수록 좋다
- top1, top3: 옮긴 선수의 실제 행선지가 (원 소속구단을 뺀) 예측 상위 1구단, 3구단 안에 든 비율
- log_likelihood: 옮긴 선수의 실제 행선지에 준 확률의 로그 평균. 무작위는 약 -2.17이다

이적이 80여 건뿐이라 상위 3구단 적중률의 표준오차가 5%p쯤 된다. 줄 사이의 작은 차이는 우연일 수 있다.
원 소속 특성만 넣은 줄은 다른 구단들을 가르지 못해 모두 동률이고, 그래서 top1과 top3이 0으로 나온다.
경쟁균형세 여유는 2024 시장부터 값이 있어서(이적 23건) 그 시장들만 따로 한 번 더 견준다. 23건이면 표준오차가 10%p쯤이다.
"""

import numpy as np
import pandas as pd

from yaio import compensation as c
from yaio import destination as d
from yaio.data import load
from yaio.league import league_constants
from yaio.value import batter_values, pitcher_values

BASE = d.FEATURES
BEFORE_CAP = [name for name in BASE if name != "cap_room"]
VARIANTS = {
    "원 소속 여부만": ["home"],
    "+ 원 소속 × 나이": ["home", "home_age"],
    "+ 원 소속 × 예측 WAR": ["home", "home_age", "home_war"],
    "+ 포지션 필요": ["home", "home_age", "home_war", "need"],
    "+ 직전 승률": ["home", "home_age", "home_war", "need", "win_pct"],
    "+ 신생 구단": BEFORE_CAP,
    "+ 경쟁균형세 여유 (지금)": BASE,
    "경쟁균형세 여유를 다른 구단에만": [*BEFORE_CAP, "cap_room_away"],
    "지금 + 예전 소속팀": [*BASE, "former"],
    "지금 + 최근 3년 FA 영입 수": [*BASE, "spend"],
    "지금 + 최근 3년 FA 영입 금액": [*BASE, "money"],
    "지금 + 보상 부담": [*BASE, "comp_cost"],
}


def add_extras(table, pools, contracts, batting, pitching):
    """모형에 넣지 않은 후보 특성. former: 예전에 뛴 구단(원 소속 제외), spend와 money: 그 구단의 최근 3년 FA 영입 수와 금액(로그).

    cap_room_away: 경쟁균형세 여유를 원 소속구단에서는 0으로 둔 것. 여유가 남는 쪽보다 옮기는 쪽에만 듣는지 본다.
    """
    played = pd.concat([batting[["season", "player_id", "team"]], pitching[["season", "player_id", "team"]]])
    year, player = pools.event.map(table.fa_year), pools.event.map(table.player_id)
    before = played.merge(pd.DataFrame({"player_id": player, "team": pools.team, "fa_year": year}).drop_duplicates(), on=["player_id", "team"])
    been = set(zip(*[before[before.season < before.fa_year][key] for key in ("player_id", "team", "fa_year")]))
    moves = contracts[contracts.result == "이적"].assign(new_team=c.franchise(contracts.new_team))
    recent = {(y, team): rows for y in sorted(table.fa_year.unique())
              for team, rows in moves[(moves.fa_year < y) & (moves.fa_year >= y - 3)].groupby("new_team")}
    empty = moves.iloc[:0]
    return pools.assign(
        cap_room_away=pools.cap_room * (1 - pools.home),
        former=[float((p, t, y) in been) for p, t, y in zip(player, pools.team, year)] * (1 - pools.home),
        spend=[float(len(recent.get((y, t), empty))) for t, y in zip(pools.team, year)],
        money=[np.log1p(recent.get((y, t), empty).total.sum()) for t, y in zip(pools.team, year)],
    )


def comp_cost(table, pools, contracts, batting, pitching, players, league) -> list[float]:
    """보상 부담: 그 구단이 이 FA를 데려오면 내줄 수 있는 가장 좋은 선수(보호선수 바로 다음 순번)의 예측 WAR.

    보상금은 어느 구단이 데려가도 같아서 뺐다. 보상선수가 없는 계약(C등급 등)과 원 소속구단은 0이다.
    """
    batters, pitchers, info = batter_values(batting, league), pitcher_values(pitching, league), players.set_index("player_id")
    played = pd.concat([batting[["season", "player_id", "team"]], pitching[["season", "player_id", "team"]]])
    ranked = {}
    for year in sorted(table.fa_year.unique()):
        war = c.projections(batters, pitchers, players, league, year)
        last = played[played.season == year - 1].drop_duplicates("player_id", keep="last")
        last = last[~last.player_id.isin(contracts.player_id[contracts.fa_year == year]) & ~last.player_id.map(info.foreign).fillna(False).astype(bool)]
        for team, rows in last.assign(team=c.franchise(last.team), war=last.player_id.map(war).fillna(0.0)).groupby("team"):
            ranked[year, team] = rows.war.sort_values(ascending=False).to_numpy()
    protected = {event: c.protected_count(contracts.loc[event], float(info.birth_date[table.player_id[event]][:4])) for event in table.index}
    costs = []
    for event, team, home in zip(pools.event, pools.team, pools.home):
        roster, count = ranked.get((table.fa_year[event], team), []), protected[event]
        costs.append(0.0 if home or count is None or len(roster) <= count else float(roster[count]))
    return costs


def main():
    team_seasons, contracts = load("team_seasons"), load("fa_contracts")
    batting, pitching, players = c.read_rosters()
    league = league_constants(team_seasons)
    table, pools = d.build(contracts, batting, pitching, players, league, team_seasons, d.read_payroll())
    pools = add_extras(table, pools, contracts, batting, pitching).assign(comp_cost=comp_cost(table, pools, contracts, batting, pitching, players, league))
    print(f"계약 {int(table.signed.sum())}건, 이적 {int(table.moved.sum())}건, 잔류율 {1 - table.moved[table.signed].mean():.1%}")
    rows = []
    for name, features in VARIANTS.items():
        report = d.summarize(d.backtest(table, pools, features)).set_index("method")
        rows.append({"variant": name, **report.loc["모델", ["stay_brier", "top1", "top3", "mean_rank", "log_likelihood"]].to_dict()})
    rows.append({"variant": "기준선(전체 잔류율, 무작위)", **report.loc["기준선", ["stay_brier", "top1", "top3", "mean_rank", "log_likelihood"]].to_dict()})
    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print("\n경쟁균형세 자료가 있는 2024 시장부터만")
    recent_rows = []
    for name in ("+ 신생 구단", "+ 경쟁균형세 여유 (지금)", "경쟁균형세 여유를 다른 구단에만"):
        results = d.backtest(table, pools, VARIANTS[name])
        recent = d.summarize(results[results.fa_year >= min(d.CAP)]).set_index("method")
        recent_rows.append({"variant": name, **recent.loc["모델", ["moved", "stay_brier", "top1", "top3", "mean_rank", "log_likelihood"]].to_dict()})
    recent_rows.append({"variant": "기준선(전체 잔류율, 무작위)", **recent.loc["기준선", ["moved", "stay_brier", "top1", "top3", "mean_rank", "log_likelihood"]].to_dict()})
    print(pd.DataFrame(recent_rows).round(3).to_string(index=False))
    model = c.fit(pools[pools.event.isin(table.index[table.signed])], BASE)
    print("\n지금 모형의 가중치(표준화한 특성 기준)")
    print(pd.Series(model["weights"], index=model["features"]).round(2).to_string())


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
