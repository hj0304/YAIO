"""FA 보상선수 예측. 실행: python -m yaio.compensation

FA가 다른 구단으로 옮기면 원 소속구단은 영입 구단이 정한 보호선수(20명 또는 25명) 밖에서 한 명을 데려갈 수 있다
(야구규약 제172조). 이 모듈은 영입 구단의 선수 가운데 누가 뽑힐지를 확률로 예측한다.

- 후보: 영입 구단에서 FA 직전 시즌에 1군 경기에 나온 선수. 외국인 선수와 그 해 FA, 같은 시장에서 앞서 보상선수로 옮긴 선수는
  뺀다(제172조 제8항). roster_moves.csv에 적은 선수(시즌 뒤 트레이드, 입대 등)도 뺀다.
  군 보류, 육성 선수, 1군 기록이 없는 유망주는 자료에 없어서 후보에 들지 못한다.
- 선택 모형: 조건부 로짓. 사건(보상 한 번)마다 후보 가운데 한 명이 뽑힌다고 보고, 후보의 특성으로 뽑힐 확률을 정한다.
  특성은 다음 시즌 예측 WAR(Marcel), 나이, 투수 여부, 상위 지명(1차 또는 1라운드) 여부, 직전 시즌 경기 수(로그)다.
  뽑힌 선수는 직전 시즌에 자주 나왔지만 예측 WAR은 낮은 선수, 젊은 선수, 투수가 많았다. 예측 WAR이 높거나 상위 지명인 선수는
  보호 명단에 들어 뽑히기 어렵다.
- 검증: 그 해 시장을 빼고 학습해 그 해 지명을 맞히는지 본다(시장 하나씩 빼는 교차 검증).
  기준선은 "예측 WAR 순위가 보호선수 수 바로 뒤인 선수부터 뽑는다"는 규칙이다. 이 순위로 만든 "보호 명단 밖" 여부를
  모형의 특성으로 넣어도 나아지지 않았다. 실제 보호 명단은 예측 WAR 순서와 많이 다르다.

선수 명단과 시즌 기록은 Kaggle의 KBO Player Stats 1982–2026(netsong, CC BY-NC-SA 4.0)에서 가져온다.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .data import RAW_DIR, load, parse_ip
from .league import league_constants
from .positions import attach_positions
from .projection import project_batters, project_pitchers
from .value import batter_values, pitcher_values

NETSONG = Path("kaggle_netsong")
BATTING_FILE = "kbo_batting_stats_season_1982-2026.csv"
PITCHING_FILE = "kbo_pitching_stats_season_1982-2026.csv"
MOVES_FILE = "roster_moves.csv"  # 없어도 된다
MOVES_COLUMNS = ["fa_year", "player_id", "team", "reason"]
OUTPUT_DIR = Path("data/processed")

# 구단 이름이 바뀐 곳은 지금 이름으로 맞춘다
FRANCHISE = {"SK": "SSG", "넥센": "키움", "우리": "키움", "히어로즈": "키움"}
GRADE_SYSTEM_START = 2021  # 등급제가 처음 적용된 FA 시장(2020 시즌 후)
VETERAN_AGE = 35  # 이 나이 이상인 신규 FA는 보상금만 준다(출생연도 기준)
FEATURES = ["proj_war", "age", "pitcher", "top_pick", "games"]
L2 = 3.0  # 가중치를 0 쪽으로 당기는 세기. 사건이 50건쯤이라 작게라도 둔다. 1.0과 3.0의 차이는 거의 없었다
TOP = 10  # 열린 사건마다 보여 주는 후보 수
# 외국인 선수(아시아쿼터 포함)는 입단 표기나 경력으로 가린다. 국내 선수의 경력은 학교 이름으로 시작하고 띄어쓰기가 없다
_FOREIGN_DRAFT = r"자유선발|아시아쿼터|외국인"
_SCHOOL = r"^[^ ]*(?:초|중|고|대|교|\))$"


def franchise(team: pd.Series) -> pd.Series:
    return team.replace(FRANCHISE)


def protected_count(contract: pd.Series, birth_year: float) -> int | None:
    """보호선수 수. 보상선수를 줄 필요가 없는 계약이면 None이다.

    등급제 이전(2020 시장까지)은 모두 20명이다. 등급제 이후는 신규 A 20명, 신규 B와 두 번째 FA 25명이고,
    C 등급, 35세 이상 신규 FA, 세 번째 이상 FA는 보상금만 준다. 몇 번째 FA인지는 note의 "두 번째 FA" 같은 표기로 센다.
    """
    if contract.fa_year < GRADE_SYSTEM_START:
        return 20
    note = contract.note if isinstance(contract.note, str) else ""
    nth = 3 if "세 번째" in note else 2 if ("두 번째" in note or contract.fa_type == "재자격") else 1
    if nth >= 3 or contract.fa_grade == "C":
        return None
    if nth == 2:
        return 25
    if contract.fa_year - 1 - birth_year >= VETERAN_AGE:
        return None
    return {"A": 20, "B": 25}.get(contract.fa_grade)


def read_rosters(data_dir=RAW_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Kaggle 선수 기록을 이 저장소의 표 형식으로 바꾼다. (타격, 투구, 선수) 순서다.

    player_id는 data/README.md와 같은 `이름_생년월일`이다. 선수 표에는 이름, 생년월일, 투수 여부, 외국인 여부,
    상위 지명(1차 또는 1라운드) 여부를 붙인다. 한 시즌에 구단을 옮긴 선수는 원본처럼 한 구단으로 적힌다.
    """
    folder = Path(data_dir) / NETSONG
    raw_bat = pd.read_csv(folder / BATTING_FILE)
    raw_pit = pd.read_csv(folder / PITCHING_FILE)
    for df in (raw_bat, raw_pit):
        df["player_id"] = df.Player + "_" + df.Born.str.replace("-", "")
        df["team"] = franchise(df.Team)
    batting = raw_bat.rename(columns={
        "Season": "season", "G": "g", "PA": "pa", "AB": "ab", "R": "r", "H": "h", "2B": "doubles", "3B": "triples",
        "HR": "hr", "RBI": "rbi", "SB": "sb", "CS": "cs", "BB": "bb", "HBP": "hbp", "SO": "so", "GDP": "gdp", "SH": "sh", "SF": "sf",
    })
    # 원본 포지션은 통산 한 가지다. 외야는 구분이 없어 중견수 보정을 쓴다
    batting["pos"] = batting.Position.replace({"OF": "CF", "P": "DH"})
    batting["ibb"] = np.nan
    pitching = raw_pit.rename(columns={
        "Season": "season", "G": "g", "W": "w", "L": "l", "SV": "sv", "HLD": "hld", "TBF": "tbf", "H": "h", "HR": "hr",
        "BB": "bb", "HBP": "hbp", "SO": "so", "R": "r", "ER": "er",
    })
    pitching["ip"] = pitching.IP.astype(str).map(parse_ip)
    pitching["gs"] = np.nan
    pitching["ibb"] = np.nan
    people = pd.concat([raw_bat, raw_pit]).drop_duplicates("player_id", keep="last").set_index("player_id")
    draft = people.Draft.fillna("")
    # 야수가 한두 번 마운드에 오른 기록 때문에 투수로 잡히지 않게, 투구한 마지막 시즌이 야수로 뛴 마지막 시즌보다 뒤일 때만 투수로 본다
    fielded = raw_bat[raw_bat.Position != "P"].groupby("player_id").Season.max().reindex(people.index).fillna(0)
    pitched = raw_pit.groupby("player_id").Season.max().reindex(people.index)
    players = pd.DataFrame({
        "name": people.Player,
        "birth_date": people.Born,
        "pitcher": (pitched > fielded).to_numpy(),
        "foreign": draft.str.contains(_FOREIGN_DRAFT) | ~people.Career.fillna("").str.split("-").str[0].str.contains(_SCHOOL),
        "top_pick": draft.str.contains(r"1차|(?<!\d)1라운드"),
    }).rename_axis("player_id").reset_index()
    batting = attach_positions(batting, data_dir, roster=True)
    roles = [c for c in ("role_runs", "pos_weight") if c in batting]
    keep = ["season", "player_id", "team", "g"]
    batting = batting[keep + roles + ["pos", "pa", "ab", "r", "h", "doubles", "triples", "hr", "rbi", "sb", "cs", "bb", "ibb",
                              "hbp", "so", "gdp", "sh", "sf"]]
    pitching = pitching[keep + ["gs", "w", "l", "sv", "hld", "ip", "tbf", "h", "hr", "bb", "ibb", "hbp", "so", "r", "er"]]
    return batting, pitching, players


def read_moves(data_dir=RAW_DIR) -> pd.DataFrame:
    """시즌이 끝난 뒤 구단을 떠나 보상선수가 될 수 없는 선수(트레이드, 입대 등). 파일이 없으면 빈 표다."""
    path = Path(data_dir) / MOVES_FILE
    if not path.exists():
        return pd.DataFrame(columns=MOVES_COLUMNS)
    return pd.read_csv(path, encoding="utf-8-sig", dtype={"player_id": str, "team": str, "reason": str})


def projections(batters, pitchers, players, league, season: int) -> pd.Series:
    """season 시즌 예측 WAR. 투수는 투구 예측, 나머지는 타격 예측을 쓴다. 인덱스는 player_id다.

    batters, pitchers는 yaio.value의 batter_values, pitcher_values 결과다.
    """
    bat = project_batters(batters, players, league, season).war
    pit = project_pitchers(pitchers, players, league, season).war
    pitcher_ids = set(players.player_id[players.pitcher])
    war = pd.concat([pit[pit.index.isin(pitcher_ids)], bat[~bat.index.isin(pitcher_ids)]])
    return war.rename("proj_war")


def events(contracts: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    """보상선수를 뽑을 수 있는 이적 한 건이 한 줄이다. 보호선수 수(protected)와 뽑힌 선수 이름(pick)을 붙인다.

    pick은 note의 "보상선수 이름"에서 읽는다. 같은 구단에 동명이인이 있으면 note에 "보상선수 이름(1990년생)"처럼 적고,
    그 출생연도를 pick_birth_year에 둔다. 보상선수 없이 끝난 이적이면 빈칸이고, 아직 고르기 전이면 open이 참이다.
    사인앤트레이드는 원 소속구단과 계약한 뒤라 보상이 없어 빠진다.
    """
    moved = contracts[contracts.result == "이적"].copy()
    birth_year = players.set_index("player_id").birth_date.str[:4].astype(float)
    moved["protected"] = [protected_count(row, birth_year.get(row.player_id, np.nan)) for _, row in moved.iterrows()]
    moved = moved[moved.protected.notna()].copy()
    note = moved.note.fillna("")
    found = note.str.extract(r"보상선수 ([가-힣]{2,4}?)(?:\((\d{4})년생\))?(?:은|는|,|\s|$)")
    moved["pick"], moved["pick_birth_year"] = found[0], pd.to_numeric(found[1])
    no_pick = note.str.contains(r"보상선수 없|보상금만")
    moved.loc[no_pick, "pick"] = np.nan
    moved["open"] = moved.pick.isna() & ~no_pick & ~note.str.contains("보상금")
    moved["new_team"] = franchise(moved.new_team)
    moved["prev_team"] = franchise(moved.prev_team)
    return moved.reset_index(drop=True)


def candidates(event: pd.Series, batting, pitching, players, proj_war: pd.Series, excluded: set) -> pd.DataFrame:
    """이적 한 건의 후보 표. 영입 구단에서 직전 시즌에 뛴 선수 가운데 외국인과 excluded(그 해 FA 등)를 뺀다.

    rank는 예측 WAR로 매긴 구단 안 순위이고, exposed는 그 순위가 보호선수 수보다 뒤인지다. 기준선에만 쓴다.
    """
    last = event.fa_year - 1
    seen = pd.concat([batting[batting.season == last], pitching[pitching.season == last]])
    seen = seen[seen.team == event.new_team]
    info = players.set_index("player_id").loc[seen.player_id.unique()]
    info = info[~info.foreign & ~info.index.isin(excluded)]
    df = info.assign(
        age=event.fa_year - info.birth_date.str[:4].astype(float),
        proj_war=proj_war.reindex(info.index).fillna(0.0),
        games=np.log1p(seen.groupby("player_id").g.max().reindex(info.index)),
        leverage=np.log1p(seen.groupby("player_id")[["sv", "hld"]].sum().sum(axis=1).reindex(info.index)),
        pitcher=info.pitcher.astype(float),
        top_pick=info.top_pick.astype(float),
    )
    df["rank"] = df.proj_war.rank(ascending=False, method="first")
    df["exposed"] = df["rank"] > event.protected
    df["chosen"] = (df["name"] == event.pick) if isinstance(event.pick, str) else False
    if pd.notna(event.pick_birth_year):
        df["chosen"] &= df.birth_date.str[:4].astype(float) == event.pick_birth_year
    if df.chosen.sum() > 1:  # 동명이인을 가리지 못하면 이 사건은 학습과 검증에서 뺀다
        df["chosen"] = False
    return df.reset_index()


def build(contracts, batting, pitching, players, league, moves=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(사건 표, 후보 표)를 만든다. 후보 표의 event 컬럼이 사건 표의 인덱스다.

    moves는 read_moves의 표다. 사건 표의 found는 뽑힌 선수가 후보에 있었는지다. 리그 상수가 없는 시장의 사건은 후보가 없다.
    """
    table = events(contracts, players)
    moves = pd.DataFrame(columns=MOVES_COLUMNS) if moves is None else moves
    batters, pitchers = batter_values(batting, league), pitcher_values(pitching, league)
    rows = []
    for year, group in table.groupby("fa_year"):
        if year - 1 not in league.index:
            continue
        war = projections(batters, pitchers, players, league, year)
        excluded = set(contracts[contracts.fa_year == year].player_id)
        for index, event in group.iterrows():
            # 같은 시장에서 앞서 보상선수로 옮긴 선수는 다시 뽑을 수 없다(제172조 제8항)
            earlier = set(group[group.signed_date < event.signed_date].pick.dropna())
            left = moves[(moves.fa_year == year) & (franchise(moves.team) == event.new_team)].player_id
            pool = candidates(event, batting, pitching, players, war, excluded | set(left))
            pool = pool[~(pool["name"].isin(earlier) & ~pool.chosen)]
            rows.append(pool.assign(event=index))
    columns = ["event", "player_id", "name", *FEATURES, "rank", "exposed", "chosen"]
    pools = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=columns)
    table["found"] = table.index.map(pools.groupby("event").chosen.any()).fillna(False).astype(bool)
    return table, pools


def _choice_prob(score: np.ndarray, event: np.ndarray, count: int) -> np.ndarray:
    """사건마다 softmax. event는 0부터 count-1까지의 사건 번호다."""
    top = np.full(count, -np.inf)
    np.maximum.at(top, event, score)
    exp = np.exp(score - top[event])
    total = np.zeros(count)
    np.add.at(total, event, exp)
    return exp / total[event]


def fit(pools: pd.DataFrame, features=FEATURES, l2: float = L2, steps: int = 50) -> dict:
    """조건부 로짓의 가중치를 뉴턴법으로 구한다. 뽑힌 선수가 후보에 있는 사건만 쓴다.

    특성은 학습 후보의 평균과 표준편차로 표준화한다. 가중치에는 L2 벌점을 준다.
    pools에는 event(사건 번호), chosen(뽑혔는지), 특성 컬럼이 있으면 된다. 행선지 예측(yaio/destination.py)도 이 함수를 쓴다.
    """
    used = pools[pools.groupby("event").chosen.transform("any").astype(bool)]
    x = used[features].to_numpy(dtype=float)
    mean, scale = x.mean(axis=0), x.std(axis=0) + 1e-9
    x = (x - mean) / scale
    codes, event = np.unique(used.event.to_numpy(), return_inverse=True)
    chosen = used.chosen.to_numpy(dtype=float)
    weights = np.zeros(x.shape[1])

    def likelihood(w):
        p = _choice_prob(x @ w, event, len(codes))
        with np.errstate(divide="ignore"):
            return np.log(p[chosen > 0]).sum() - 0.5 * l2 * w @ w, p

    value, p = likelihood(weights)
    for _ in range(steps):
        gradient = x.T @ (chosen - p) - l2 * weights
        # 헤시안: 사건마다 특성에서 확률 가중 평균을 뺀 값의 공분산
        mean_x = np.zeros((len(codes), x.shape[1]))
        np.add.at(mean_x, event, p[:, None] * x)
        centered = x - mean_x[event]
        hessian = -(centered * p[:, None]).T @ centered - l2 * np.eye(x.shape[1])
        step = np.linalg.solve(hessian, gradient)
        # 뉴턴 걸음이 너무 커서 가능도가 나빠지면 걸음을 반씩 줄인다. 한 특성이 선택을 거의 정할 때 발산하지 않게 한다
        size = 1.0
        while True:
            new_value, new_p = likelihood(weights - size * step)
            if new_value >= value or size < 1e-4:
                break
            size /= 2
        weights, value, p = weights - size * step, new_value, new_p
        if np.abs(size * step).max() < 1e-8:
            break
    return {"features": list(features), "mean": mean, "scale": scale, "weights": weights}


def predict(model: dict, pools: pd.DataFrame) -> pd.Series:
    """후보마다 뽑힐 확률. 사건마다 합이 1이다."""
    x = (pools[model["features"]].to_numpy(dtype=float) - model["mean"]) / model["scale"]
    codes, event = np.unique(pools.event.to_numpy(), return_inverse=True)
    return pd.Series(_choice_prob(x @ model["weights"], event, len(codes)), index=pools.index)


def baseline(pools: pd.DataFrame) -> np.ndarray:
    """기준선 점수. 보호 명단 밖으로 보이는 선수(exposed) 가운데 예측 WAR 순위가 높은 선수일수록 크다."""
    return np.where(pools.exposed.astype(bool), -pools["rank"], -pools["rank"] - 1000)


def _ranks(pools: pd.DataFrame, score) -> pd.Series:
    """뽑힌 선수가 그 사건의 후보 가운데 점수로 몇 번째였는지."""
    ranked = pools.assign(score=score).groupby("event").score.rank(ascending=False, method="min")
    return ranked[pools.chosen.to_numpy(dtype=bool)]


def backtest(table: pd.DataFrame, pools: pd.DataFrame, features=FEATURES, l2: float = L2) -> pd.DataFrame:
    """시장 하나씩 빼고 학습해 그 시장의 지명을 예측한다. 사건마다 뽑힌 선수의 순위와 확률을 돌려준다."""
    labeled = table[table.found]
    columns = ["event", "fa_year", "player_id", "from_team", "pick", "candidates", "model_rank", "model_prob", "baseline_rank"]
    rows = []
    for year in sorted(labeled.fa_year.unique()):
        train = pools[pools.event.isin(labeled.index[labeled.fa_year != year])]
        test = pools[pools.event.isin(labeled.index[labeled.fa_year == year])]
        if not train.chosen.any():
            continue
        prob = predict(fit(train, features, l2), test)
        model_rank, base_rank = _ranks(test, prob), _ranks(test, baseline(test))
        for index, row in test[test.chosen.astype(bool)].iterrows():
            event = table.loc[row.event]
            rows.append({
                "event": row.event, "fa_year": year, "player_id": event.player_id, "from_team": event.new_team,
                "pick": row["name"], "candidates": int((test.event == row.event).sum()),
                "model_rank": model_rank[index], "model_prob": prob[index], "baseline_rank": base_rank[index],
            })
    return pd.DataFrame(rows, columns=columns)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """적중률 표. 상위 k명 안에 실제 지명 선수가 든 비율, 평균 순위, 평균 로그 가능도를 무작위 추측과 비교한다."""
    columns = ["method", "events", "top1", "top5", "top10", "mean_rank", "log_likelihood"]
    if results.empty:
        return pd.DataFrame(columns=columns)
    rows = []
    for name, rank in [("모델", results.model_rank), ("기준선", results.baseline_rank)]:
        rows.append({"method": name, **{f"top{k}": (rank <= k).mean() for k in (1, 5, 10)}, "mean_rank": rank.mean()})
    size = results.candidates
    rows.append({"method": "무작위", **{f"top{k}": (k / size).clip(upper=1).mean() for k in (1, 5, 10)},
                 "mean_rank": ((size + 1) / 2).mean()})
    table = pd.DataFrame(rows).assign(events=len(results))
    table["log_likelihood"] = [np.log(results.model_prob).mean(), np.nan, -np.log(size).mean()]
    return table[columns]


def predict_open(table: pd.DataFrame, pools: pd.DataFrame, top: int = TOP) -> pd.DataFrame:
    """아직 보상선수를 고르지 않은 이적마다 뽑힐 확률이 높은 후보 top명. 지명 기록이 있는 모든 사건으로 학습한다."""
    columns = ["fa_year", "player_id", "prev_team", "new_team", "protected", "order", "candidate", "age", "pitcher", "proj_war", "prob"]
    test = pools[pools.event.isin(table.index[table.open])]
    if test.empty or not pools.chosen.any():
        return pd.DataFrame(columns=columns)
    model = fit(pools[pools.event.isin(table.index[table.found])])
    test = test.assign(prob=predict(model, test), candidate=test.player_id).drop(columns="player_id")
    test = test.sort_values(["event", "prob"], ascending=[True, False])
    test["order"] = test.groupby("event").cumcount() + 1
    test = test[test.order <= top].join(table[["fa_year", "player_id", "prev_team", "new_team", "protected"]], on="event")
    return test[columns].reset_index(drop=True)


def run(data_dir=RAW_DIR) -> dict[str, pd.DataFrame]:
    """data/raw에서 보상선수 예측 결과 표 셋(backtest, report, open)을 만든다."""
    league = league_constants(load("team_seasons", data_dir))
    batting, pitching, players = read_rosters(data_dir)
    table, pools = build(load("fa_contracts", data_dir), batting, pitching, players, league, read_moves(data_dir))
    results = backtest(table, pools)
    return {
        "compensation_backtest": results,
        "compensation_report": summarize(results),
        "compensation_open": predict_open(table, pools),
    }


def main():
    results = run()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, df in results.items():
        df.to_csv(OUTPUT_DIR / f"{name}.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 200)
    print("시장 하나씩 빼고 예측한 보상선수 지명 (top-k: 실제 지명 선수가 예측 상위 k명 안에 든 비율)")
    print(results["compensation_report"].round(3).to_string(index=False))
    for (player, team), group in results["compensation_open"].groupby(["player_id", "new_team"], sort=False):
        prev = group.prev_team.iloc[0]
        print(f"\n{player.split('_')[0]} 이적({prev} → {team}, 보호 {int(group.protected.iloc[0])}명): {prev}가 {team}에서 데려갈 후보")
        print(group[["order", "candidate", "age", "pitcher", "proj_war", "prob"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
