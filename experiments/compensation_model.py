"""보상선수 예측 모형에 무엇을 넣을지 고른 비교 실험. 실행: python experiments/compensation_model.py

모든 줄은 같은 검증을 거친다. 시장 하나를 빼고 나머지 시장의 지명으로 학습해 그 시장의 지명을 예측한다.
- top5, top10: 실제 지명 선수가 예측 상위 5명, 10명 안에 든 비율
- mean_rank: 실제 지명 선수의 예측 순위 평균
- log_likelihood: 실제 지명 선수에게 준 확률의 로그 평균. 가장 중요하게 본다. 무작위 추측은 약 -3.9다
"""

import numpy as np
import pandas as pd

from yaio import compensation as c
from yaio.data import load
from yaio.league import league_constants

VARIANTS = {
    "예측 WAR, 나이, 투수": ["proj_war", "age", "pitcher"],
    "+ 보호 명단 밖(예측 WAR 순위)": ["exposed", "proj_war", "age", "pitcher"],
    "+ 상위 지명": ["proj_war", "age", "pitcher", "top_pick"],
    "+ 상위 지명, 경기 수 (지금)": c.FEATURES,
    "+ 상위 지명, 경기 수, 보호 명단 밖": [*c.FEATURES, "exposed"],
    "+ 상위 지명, 경기 수, 세이브+홀드": [*c.FEATURES, "leverage"],
    "+ 상위 지명, 경기 수, 나이²": [*c.FEATURES, "age2"],
}


def main():
    league = league_constants(load("team_seasons"))
    batting, pitching, players = c.read_rosters()
    table, pools = c.build(load("fa_contracts"), batting, pitching, players, league, c.read_moves())
    pools = pools.assign(exposed=pools.exposed.astype(float), age2=(pools.age - 26) ** 2)
    print(f"지명 {table.pick.notna().sum()}건 가운데 후보에 있던 지명 {table.found.sum()}건")
    rows = []
    for name, features in VARIANTS.items():
        for l2 in (1.0, 3.0):
            report = c.summarize(c.backtest(table, pools, features, l2)).iloc[0]
            rows.append({"variant": name, "l2": l2, **report.drop(["method", "events"]).to_dict()})
    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    model = c.fit(pools[pools.event.isin(table.index[table.found])])
    print("\n지금 모형의 가중치(표준화한 특성 기준)")
    print(pd.Series(model["weights"], index=model["features"]).round(2).to_string())


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
