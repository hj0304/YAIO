"""FA 행선지 예측. 실행: python -m yaio.destination

FA가 원 소속구단에 남을지, 옮긴다면 어느 구단으로 갈지를 확률로 예측한다. 기획서의 팀 핏과 계약 가능성에 해당한다.

- 후보: 그 시즌의 모든 구단. 원 소속구단도 후보 가운데 하나다.
- 선택 모형: 조건부 로짓(보상선수 예측과 같은 학습 함수). FA 한 명이 구단 하나를 고른다고 보고 구단의 특성으로 확률을 정한다.
  - home: 원 소속구단인지. home × 나이, home × 예측 WAR로 누가 남는지를 본다. 나이가 많을수록 남는다.
  - need: 그 구단에서 같은 포지션 주전 끝자리 선수의 예측 WAR(포수·내야는 1번째, 외야는 3번째, 투수는 10번째).
    낮을수록 자리가 비어 있다. 그 해 FA는 모든 구단의 전력에서 빼므로, 자기 팀 FA가 빠진 자리도 그 팀의 필요로 잡힌다.
  - win_pct: 직전 시즌 승률. 성적이 나빴던 구단이 FA를 더 데려갔다.
  - expansion: 1군에 들어온 지 2년이 안 된 구단.
  - cap_room: 경쟁균형세 여유. 그 시즌 상한액에서 구단의 직전 시즌 연봉 상위 40명 합계(team_payroll.csv)를 뺀 값이다.
    가중치는 음수로 나온다. 여유가 적은 구단, 곧 연봉을 많이 쓰는 구단이 FA를 더 데려갔다. 상한이 영입을 막았다기보다
    돈을 쓰는 구단이 계속 쓴다는 신호로 읽는다. 자료가 2023 시즌부터라 2024 시장부터 쓰이고 그 전 시장에서는 0이다.
  need, win_pct, cap_room은 사건(FA 한 명) 안에서 후보 구단끼리 표준화한다.
- 포지션은 투수, 포수, 1루, 2루, 3루, 유격, 외야 일곱 갈래다. Kaggle 자료의 통산 포지션을 쓰고 지명타자는 1루로 본다.
- 검증: 시장 하나를 빼고 학습해 그 시장의 계약을 예측한다. 남을 확률은 Brier 점수로, 옮긴 선수의 행선지는
  원 소속구단을 뺀 구단들 가운데 실제 구단이 몇 번째였는지로 본다.
- 넣지 않은 것: 보상 부담. 보상금은 어느 구단이 데려가도 같고, 내줄 보상선수(보호선수 바로 다음 선수)의 예측 WAR은
  구단마다 차이가 작아 넣어도 나아지지 않았다. 예전 소속팀 복귀, 최근 3년 FA 영입 수와 금액도 시험했지만
  나아지지 않았다(experiments/destination_model.py).
- cap_room은 이적 23건(2024~2027 시장)에서만 값이 있다. 그 23건의 상위 3구단 적중률이 35%에서 57%로 올랐다.
  시즌 안에서 구단끼리 연봉 합계를 섞어 1000번 다시 검증하면 이만큼 나오는 일이 3%쯤이다. 다만 특성 후보를 넷 시험한 가운데
  하나이고 표본이 작아서, 시장이 더 쌓이면 다시 본다. 2026 시즌 합계는 예외 선수 제도가 적용돼 앞 시즌과 산정 기준이 조금 다르다.

선수 명단과 시즌 기록은 Kaggle의 KBO Player Stats 1982–2026(netsong, CC BY-NC-SA 4.0)에서 가져온다.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from . import compensation
from .data import RAW_DIR, load
from .league import league_constants
from .value import batter_values, pitcher_values

FEATURES = ["home", "home_age", "home_war", "need", "win_pct", "expansion", "cap_room"]
CAP = {2024: 114.2638, 2025: 137.1165, 2026: 143.9723, 2027: 151.1709}  # 시즌별 경쟁균형세 상한액(억 원). KBO 발표를 전한 기사에서 옮겼다
PAYROLL_FILE = "team_payroll.csv"  # 없어도 된다
PAYROLL_COLUMNS = ["season", "team", "top40_total"]
STARTERS = {"P": 10, "C": 1, "1B": 1, "2B": 1, "3B": 1, "SS": 1, "CF": 3}  # 포지션 갈래별 주전 수. 외야는 CF로 적는다
SIGNED = ["잔류", "이적", "사인앤트레이드"]
TOP = 3  # 미계약 선수마다 보여 주는 이적 후보 구단 수
NEW_TEAM_WIN_PCT = 0.4  # 직전 시즌 기록이 없는 신생 구단에 주는 승률


def position_groups(batting: pd.DataFrame, players: pd.DataFrame) -> pd.Series:
    """선수의 포지션 갈래. 투수는 P, 외야는 CF, 지명타자와 포지션을 모르는 타자는 1B다. 인덱스는 player_id다."""
    group = batting.groupby("player_id").pos.last().replace({"LF": "CF", "RF": "CF", "DH": "1B"})
    group = group.reindex(players.player_id).fillna("1B")
    group[players.pitcher.to_numpy(dtype=bool)] = "P"
    return group


def _zscore(pools: pd.DataFrame, column: str) -> pd.Series:
    grouped = pools.groupby("event")[column]
    return (pools[column] - grouped.transform("mean")) / (grouped.transform("std").fillna(0) + 1e-9)


def read_payroll(data_dir=RAW_DIR) -> pd.DataFrame:
    """구단별 시즌 연봉 상위 40명 합계(억 원). 파일이 없으면 빈 표다."""
    path = Path(data_dir) / PAYROLL_FILE
    if not path.exists():
        return pd.DataFrame(columns=PAYROLL_COLUMNS)
    return pd.read_csv(path, encoding="utf-8-sig", dtype={"team": str})


def build(contracts, batting, pitching, players, league, team_seasons, payroll=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(FA 표, 후보 구단 표)를 만든다. 후보 표의 event가 FA 표의 인덱스다.

    FA 표: 계약한 FA와 미계약 FA가 한 줄씩. signed(계약했는지), moved(구단을 옮겼는지), group(포지션 갈래), age, proj_war.
    후보 표: FA마다 구단 하나가 한 줄. chosen(계약한 구단), FEATURES, 그리고 화면에 보일 need_rank(자리가 빈 순서, 1이 가장 빔)와
    room(경쟁균형세 상한까지 남은 금액, 억 원. 자료가 없으면 빈칸).
    리그 상수가 없는 시장과 선수 기록에 없는 선수는 빠진다. payroll은 구단별 연봉 상위 40명 합계 표(season, team, top40_total)다.
    """
    payroll = pd.DataFrame(columns=PAYROLL_COLUMNS) if payroll is None else payroll
    spent = payroll.assign(team=compensation.franchise(payroll.team)).set_index(["season", "team"]).top40_total
    contracts = contracts.assign(prev_team=compensation.franchise(contracts.prev_team), new_team=compensation.franchise(contracts.new_team))
    team_seasons = team_seasons.assign(team=compensation.franchise(team_seasons.team))
    win_pct = (team_seasons.w / (team_seasons.w + team_seasons.l)).groupby([team_seasons.season, team_seasons.team]).mean()
    batters, pitchers = batter_values(batting, league), pitcher_values(pitching, league)
    info = players.set_index("player_id")
    groups = position_groups(batting, players)
    played = pd.concat([batting[["season", "player_id", "team"]], pitching[["season", "player_id", "team"]]])
    known = set(team_seasons.season)
    fa_rows, pool_rows = [], []
    for year, market in contracts[contracts.result.isin([*SIGNED, "미계약"])].groupby("fa_year"):
        if year - 1 not in league.index:
            continue
        war = compensation.projections(batters, pitchers, players, league, year)
        teams = sorted(team_seasons.team[team_seasons.season == (year if year in known else year - 1)].unique())
        last = played[played.season == year - 1].drop_duplicates("player_id", keep="last")
        last = last[~last.player_id.isin(contracts.player_id[contracts.fa_year == year]) & ~last.player_id.map(info.foreign).fillna(False).astype(bool)]
        last = last.assign(group=last.player_id.map(groups), war=last.player_id.map(war).fillna(0.0))
        depth = {key: rows.war.sort_values(ascending=False).to_numpy() for key, rows in last.groupby(["team", "group"])}
        for index, fa in market.iterrows():
            signed = fa.result in SIGNED
            if fa.player_id not in info.index or (signed and fa.new_team not in teams):
                continue
            group, starters = groups[fa.player_id], STARTERS[groups[fa.player_id]]
            age, proj_war = year - float(info.birth_date[fa.player_id][:4]), float(war.get(fa.player_id, 0.0))
            fa_rows.append(dict(event=index, fa_year=year, player_id=fa.player_id, prev_team=fa.prev_team, new_team=fa.new_team if signed else None,
                                signed=signed, moved=signed and fa.new_team != fa.prev_team, group=group, age=age, proj_war=proj_war))
            for team in teams:
                bench = depth.get((team, group), np.array([]))
                home = float(team == fa.prev_team)
                pool_rows.append(dict(
                    event=index, team=team, chosen=signed and team == fa.new_team, home=home, home_age=home * age, home_war=home * proj_war,
                    need=bench[starters - 1] if len(bench) >= starters else 0.0, win_pct=win_pct.get((year - 1, team), NEW_TEAM_WIN_PCT),
                    expansion=float((year - 1, team) not in win_pct.index or (year - 2, team) not in win_pct.index),
                    room=CAP.get(year, np.nan) - spent.get((year - 1, team), np.nan),
                ))
    table = pd.DataFrame(fa_rows, columns=["event", "fa_year", "player_id", "prev_team", "new_team", "signed", "moved", "group", "age", "proj_war"]).set_index("event")
    pools = pd.DataFrame(pool_rows, columns=["event", "team", "chosen", *FEATURES[:-1], "room"])
    if len(pools):
        pools["need_rank"] = pools.groupby("event").need.rank(method="min")
        pools["need"], pools["win_pct"] = _zscore(pools, "need"), _zscore(pools, "win_pct")
        pools["cap_room"] = _zscore(pools, "room").fillna(0.0)
    return table, pools


def _stay_and_others(pools: pd.DataFrame, prob: pd.Series) -> tuple[pd.Series, pd.DataFrame]:
    """(FA마다 남을 확률, 원 소속구단을 뺀 후보 표). 뺀 표의 prob은 옮긴다고 할 때의 확률이라 FA마다 합이 1이다."""
    pools = pools.assign(prob=prob)
    stay = pools[pools.home == 1].groupby("event").prob.sum().reindex(pools.event.unique()).fillna(0.0)
    others = pools[pools.home == 0].copy()
    others["prob"] = others.prob / others.groupby("event").prob.transform("sum")
    return stay, others


def backtest(table: pd.DataFrame, pools: pd.DataFrame, features=FEATURES, l2: float = compensation.L2) -> pd.DataFrame:
    """시장 하나씩 빼고 학습해 그 시장의 계약을 예측한다. FA마다 남을 확률과, 옮긴 선수는 실제 구단의 순위와 확률을 돌려준다."""
    signed = table[table.signed]
    columns = ["event", "fa_year", "player_id", "prev_team", "new_team", "moved", "p_stay", "teams", "rank", "prob"]
    rows = []
    for year in sorted(signed.fa_year.unique()):
        train = pools[pools.event.isin(signed.index[signed.fa_year != year])]
        test = pools[pools.event.isin(signed.index[signed.fa_year == year])]
        if not train.chosen.any():
            continue
        stay, others = _stay_and_others(test, compensation.predict(compensation.fit(train, features, l2), test))
        others["rank"] = others.groupby("event").prob.rank(ascending=False, method="average")
        picked = others[others.chosen.astype(bool)].set_index("event")
        for event, fa in signed[signed.fa_year == year].iterrows():
            rows.append({
                "event": event, "fa_year": year, "player_id": fa.player_id, "prev_team": fa.prev_team, "new_team": fa.new_team, "moved": fa.moved,
                "p_stay": stay[event], "teams": int((others.event == event).sum()),
                "rank": picked["rank"].get(event, np.nan), "prob": picked.prob.get(event, np.nan),
            })
    return pd.DataFrame(rows, columns=columns)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """성적표. 남을지는 Brier 점수(작을수록 좋다)로, 옮긴 선수의 행선지는 상위 k구단 적중률과 로그 가능도로 기준선과 견준다.

    기준선은 남을 확률을 전체 잔류율로 똑같이 주고, 행선지는 무작위로 고르는 것이다.
    """
    columns = ["method", "contracts", "moved", "stay_brier", "top1", "top3", "mean_rank", "log_likelihood"]
    if results.empty:
        return pd.DataFrame(columns=columns)
    stayed = ~results.moved.astype(bool)
    movers = results[results.moved.astype(bool)]
    rows = [
        {"method": "모델", "stay_brier": ((results.p_stay - stayed) ** 2).mean(), "top1": (movers["rank"] <= 1).mean(), "top3": (movers["rank"] <= 3).mean(),
         "mean_rank": movers["rank"].mean(), "log_likelihood": np.log(movers.prob).mean()},
        {"method": "기준선", "stay_brier": ((stayed.mean() - stayed) ** 2).mean(), "top1": (1 / movers.teams).mean(), "top3": (3 / movers.teams).clip(upper=1).mean(),
         "mean_rank": ((movers.teams + 1) / 2).mean(), "log_likelihood": -np.log(movers.teams).mean()},
    ]
    return pd.DataFrame(rows).assign(contracts=len(results), moved=len(movers))[columns]


def predict_open(table: pd.DataFrame, pools: pd.DataFrame, top: int = TOP) -> pd.DataFrame:
    """가장 최근 시장의 미계약 FA마다 남을 확률과, 옮긴다면 갈 확률이 높은 구단 top곳. 계약이 끝난 모든 FA로 학습한다.

    지난 시장의 미계약(해외 진출, 은퇴)은 이미 끝난 일이라 보여 주지 않는다.
    """
    columns = ["fa_year", "player_id", "prev_team", "p_stay", "order", "team", "prob", "need_rank", "room"]
    waiting = table[~table.signed & (table.fa_year == table.fa_year.max())]
    test = pools[pools.event.isin(waiting.index)]
    if test.empty or not pools.chosen.any():
        return pd.DataFrame(columns=columns)
    stay, others = _stay_and_others(test, compensation.predict(compensation.fit(pools, FEATURES), test))
    others = others.sort_values(["event", "prob"], ascending=[True, False])
    others["order"] = others.groupby("event").cumcount() + 1
    others = others[others.order <= top].join(waiting[["fa_year", "player_id", "prev_team"]], on="event")
    return others.assign(p_stay=others.event.map(stay))[columns].reset_index(drop=True)


def fit_open(table: pd.DataFrame, pools: pd.DataFrame) -> pd.DataFrame:
    """가장 최근 시장의 미계약 FA마다 원 소속구단을 포함한 모든 구단의 확률(선수마다 합이 1). 루머 트래커가 팀 핏으로 쓴다."""
    columns = ["fa_year", "player_id", "prev_team", "team", "prob"]
    waiting = table[~table.signed & (table.fa_year == table.fa_year.max())]
    test = pools[pools.event.isin(waiting.index)]
    if test.empty or not pools.chosen.any():
        return pd.DataFrame(columns=columns)
    test = test.assign(prob=compensation.predict(compensation.fit(pools, FEATURES), test))
    return test.join(waiting[["fa_year", "player_id", "prev_team"]], on="event")[columns].reset_index(drop=True)


def run(data_dir=RAW_DIR) -> dict[str, pd.DataFrame]:
    """data/raw에서 행선지 예측 결과 표 넷(backtest, report, open, fit)을 만든다."""
    team_seasons = load("team_seasons", data_dir)
    batting, pitching, players = compensation.read_rosters(data_dir)
    table, pools = build(load("fa_contracts", data_dir), batting, pitching, players, league_constants(team_seasons), team_seasons,
                         read_payroll(data_dir))
    results = backtest(table, pools)
    return {"destination_backtest": results, "destination_report": summarize(results), "destination_open": predict_open(table, pools),
            "destination_fit": fit_open(table, pools)}


def main():
    results = run()
    pd.set_option("display.width", 200)
    print(results["destination_report"].round(3).to_string(index=False))
    print(results["destination_open"].round(3).to_string(index=False))


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
