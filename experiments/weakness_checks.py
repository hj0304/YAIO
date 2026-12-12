"""약점을 보완하려고 시험한 것들. 실행: python -m yaio.pipeline 뒤에 python experiments/weakness_checks.py

README의 "가격 모델에 넣은 것과 뺀 것"과 "방법과 한계"에 적은 숫자를 다시 계산한다.
모든 비교는 순차 검증이다. 시장 연도마다 그 전 시장의 계약(과 그 전 시장의 예측 오차)만 쓴다.

1. 유사 계약으로 값 매기기, 같은 포지션 FA 공급량
2. 앞선 시장의 거품을 예상가에 곱하기
3. 적정 구간 잡는 법: 하나로, 규모별로, 규모별 + 1.1배, 규모별 + 앞선 시장으로 고른 배수
4. 계약 전 예상 총액의 80% 범위
5. 예측 규모별 치우침 보정
6. 스탯티즈 수비 득점(data/raw/statiz_research/fielding_raw.txt가 있을 때만)
"""

from pathlib import Path

import numpy as np
import pandas as pd

from yaio.fa_price import (
    BAND, BAND_SPLIT, CALIBRATION_MARKETS, _design, _error_band, _signed, backtest, fit_linear, fit_widen, market_levels, predict_linear,
)

FEATURES = Path("data/processed/fa_features.csv")
VERDICTS = Path("data/processed/fa_verdicts.csv")
FIELDING = Path("data/raw/statiz_research/fielding_raw.txt")
POSITION_GROUP = {"C": "C", "1B": "CI", "3B": "CI", "DH": "CI", "2B": "MI", "SS": "MI", "LF": "OF", "CF": "OF", "RF": "OF",
                  "SP": "SP", "RP": "RP"}


def mape(predicted, actual) -> float:
    return float(((np.asarray(predicted) - np.asarray(actual)) / np.asarray(actual)).__abs__().mean())


def forward(signed: pd.DataFrame, predict) -> pd.Series:
    """학습 계약이 30건 이상인 시장마다 predict(train, test)를 돌려 이어 붙인다."""
    out = []
    for year in sorted(signed.fa_year.unique()):
        train, test = signed[signed.fa_year < year], signed[signed.fa_year == year]
        if len(train) >= 30:
            out.append(pd.Series(np.asarray(predict(train, test), dtype=float), index=test.index))
    return pd.concat(out)


def comparables_and_supply(signed: pd.DataFrame):
    print("\n[1] 유사 계약과 포지션 공급량 (MAPE)")
    linear = forward(signed, lambda tr, te: predict_linear(fit_linear(tr), te))
    market = forward(signed, lambda tr, te: predict_linear(fit_linear(tr, True), te))
    actual = signed.total.loc[linear.index]
    print(f"  선형 적정가 {mape(linear, actual):.3f} · 시장 예상가 {mape(market, actual):.3f}")
    columns = ["proj_war", "age", "proj_time", "log_term"]
    data = signed.assign(log_term=np.log(signed.term))

    def nearest(train, test, k):
        scale = train[columns].std().replace(0, 1)
        scale["log_term"] /= 2
        a, b = (train[columns] / scale).to_numpy(), (test[columns] / scale).to_numpy()
        distance = ((b[:, None, :] - a[None, :, :]) ** 2).sum(-1)
        return np.exp(np.log(train.total.to_numpy())[np.argsort(distance, axis=1)[:, :k]].mean(1))

    for k in (5, 10):
        print(f"  유사 계약 {k}건의 기하평균: {mape(forward(data, lambda tr, te: nearest(tr, te, k)), actual):.3f}")

    print("  같은 해 같은 포지션의 예측 WAR 1 이상 FA 수, 그 해 FA 수를 넣었을 때 나아진 시장 수:")
    for extra in (["supply_good"], ["market_n"], ["supply_good", "market_n"]):
        for market in (False, True):
            design = lambda d, add: np.column_stack([_design(d, market)] + [np.log1p(d[e].astype(float)) for e in add])
            better = []
            for year in sorted(signed.fa_year.unique()):
                train, test = signed[signed.fa_year < year], signed[signed.fa_year == year]
                if len(train) < 30:
                    continue
                errors = [mape(np.exp(design(test, add) @ np.linalg.lstsq(design(train, add), np.log(train.total), rcond=None)[0]), test.total)
                          for add in ([], extra)]
                better.append(errors[1] < errors[0])
            print(f"    {' + '.join(extra)} ({'시장 예상가' if market else '적정가'}): {sum(better)}/{len(better)}")


def with_supply(features: pd.DataFrame) -> pd.DataFrame:
    """포지션 묶음(C, 1·3루와 지명, 2루와 유격, 외야, 선발, 구원)과 공급량을 붙인다.
    포지션이 비어 있으면 투수는 직전 세 시즌 선발 비율로, 타자는 가장 많이 나선 수비 위치로 정한다."""
    batters = pd.read_csv("data/processed/batter_values.csv", encoding="utf-8-sig")
    pitchers = pd.read_csv("data/processed/pitcher_values.csv", encoding="utf-8-sig")

    def group(row):
        if isinstance(row.position, str):
            return POSITION_GROUP[row.position]
        if row.pitcher:
            seasons = pitchers[(pitchers.player_id == row.player_id) & pitchers.season.between(row.fa_year - 3, row.fa_year - 1)]
            return "SP" if len(seasons) and seasons.gs.sum() >= 0.4 * seasons.g.sum() else "RP"
        seasons = batters[(batters.player_id == row.player_id) & batters.season.between(row.fa_year - 3, row.fa_year - 1)].dropna(subset=["pos"])
        return POSITION_GROUP.get(seasons.groupby("pos").pa.sum().idxmax(), "CI") if len(seasons) else "CI"

    out = features.assign(group=[group(row) for row in features.itertuples()], good=features.proj_war.fillna(0) >= 1.0)
    out["supply_good"] = out.groupby(["fa_year", "group"]).good.transform("sum") - out.good
    out["market_n"] = out.groupby("fa_year").player_id.transform("size")
    return out


def bubble(signed: pd.DataFrame):
    print("\n[2] 앞선 시장 거품을 시장 예상가에 곱하기 (MAPE)")
    levels = np.log(market_levels(signed, shrink=0))
    print(f"  연속한 두 시장의 시세 지수 상관: {np.corrcoef(levels.values[:-1], levels.values[1:])[0, 1]:.2f}")
    for name, pick in [("곱하지 않음", lambda lv: 0.0), ("직전 시장", lambda lv: lv.iloc[-1]),
                       ("최근 세 시장 평균", lambda lv: lv.iloc[-3:].mean())]:
        predicted = forward(signed, lambda tr, te: predict_linear(fit_linear(tr, True), te) * np.exp(pick(np.log(market_levels(tr)))))
        print(f"  {name}: {mape(predicted, signed.total.loc[predicted.index]):.3f}")


def bands(verdicts: pd.DataFrame):
    print("\n[3] 적정 구간 잡는 법 (앞선 오차로 잡을 수 있는 시장만, 80% 구간)")
    markets = [pd.DataFrame({"error": np.log(g.total / g.fair_linear), "fair": g.fair_linear}) for _, g in verdicts.groupby("fa_year")]
    pooled = lambda past, fair, widen: _error_band(past.assign(fair=100.0), np.full(len(fair), 100.0), BAND, widen)
    ways = [("하나로", lambda i: pooled(pd.concat(markets[:i]), markets[i].fair, 1.0)),
            ("규모별로", lambda i: _error_band(pd.concat(markets[:i]), markets[i].fair, BAND, 1.0)),
            ("규모별 + 1.1배", lambda i: _error_band(pd.concat(markets[:i]), markets[i].fair, BAND, 1.1)),
            ("규모별 + 앞선 시장으로 고른 배수", lambda i: _error_band(pd.concat(markets[:i]), markets[i].fair, BAND, fit_widen(markets[:i])))]
    for name, band in ways:
        rows = []
        for i in range(CALIBRATION_MARKETS, len(markets)):
            low, high = band(i)
            ratio = np.exp(markets[i].error.to_numpy())
            rows.append(pd.DataFrame({"big": markets[i].fair.to_numpy() >= BAND_SPLIT, "hit": (low <= ratio) & (ratio <= high),
                                      "width": high / low}))
        d = pd.concat(rows)
        big, small = d[d.big], d[~d.big]
        print(f"  {name}: 15억 이상 적중 {big.hit.mean():.1%} 폭 ×{big.width.median():.2f} · "
              f"15억 미만 적중 {small.hit.mean():.1%} 폭 ×{small.width.median():.2f} · 전체 {d.hit.mean():.1%}")


def presign_and_size_bias(verdicts: pd.DataFrame):
    scored = verdicts[verdicts.total_low.notna()]
    print("\n[4] 계약 전 예상 총액의 80% 범위")
    print(f"  적중 {scored.total.between(scored.total_low, scored.total_high).mean():.1%} · "
          f"폭 ×{(scored.total_high / scored.total_low).median():.2f} ({len(scored)}건)")

    print("\n[5] 예측 규모별 치우침 보정 (앞선 시장의 규모별 평균 log 오차를 곱한다)")
    years = sorted(verdicts.fa_year.unique())
    for column, label in [("market_linear", "시장 예상가"), ("total_expected", "계약 전 예상 총액")]:
        adjusted = []
        for i, year in enumerate(years[CALIBRATION_MARKETS:], start=CALIBRATION_MARKETS):
            past, now = verdicts[verdicts.fa_year < year], verdicts[verdicts.fa_year == year]
            error = np.log(past.total / past[column])
            group, now_group = np.digitize(past[column], [15, 50]), np.digitize(now[column], [15, 50])
            shift = {g: error[group == g].sum() / ((group == g).sum() + 20) for g in range(3)}
            adjusted.append(now[column] * np.exp([shift[g] for g in now_group]))
        adjusted = pd.concat(adjusted)
        now = verdicts.loc[adjusted.index]
        big = now.total >= 80
        print(f"  {label}: MAPE {mape(now[column], now.total):.3f} → {mape(adjusted, now.total):.3f}, "
              f"80억+ 실제÷예측 {np.median(now.total[big] / now[column][big]):.2f} → {np.median(now.total[big] / adjusted[big]):.2f}")


def fielding(features: pd.DataFrame):
    if not FIELDING.exists():
        print("\n[6] 수비 득점: 원본이 없어 건너뛴다")
        return
    rows = []
    for line in FIELDING.read_text(encoding="utf-8").splitlines():
        player, _, seasons = line.strip().split("|")
        for season in seasons.split(","):
            year, _, innings, runs = season.split(":")
            rows.append((player, int(year), float(innings), float(runs)))
    table = pd.DataFrame(rows, columns=["player_id", "season", "innings", "runs"])

    def projected_runs(player, year, regress=1000):
        """직전 세 시즌의 이닝당 수비 득점을 5/4/3으로 가중하고 0으로 회귀시켜 예상 이닝을 곱한 값(승 단위, 10점 = 1승)."""
        seasons = table[(table.player_id == player) & table.season.between(year - 3, year - 1)]
        if seasons.empty:
            return 0.0
        weight = seasons.season.map({year - 1: 5, year - 2: 4, year - 3: 3})
        rate = (weight * seasons.runs).sum() / ((weight * seasons.innings).sum() + regress * weight.sum() / 3)
        return rate * (weight * seasons.innings).sum() / 12 / 10

    print("\n[6] 스탯티즈 수비 득점을 2025~2027 FA 타자의 예측 WAR에 더하기")
    target = (~features.pitcher) & (features.fa_year >= 2025) & features.player_id.isin(table.player_id)
    before = backtest(features)[0]
    changed = features.copy()
    changed.loc[target, "proj_war"] += [projected_runs(p, y) for p, y in zip(changed[target].player_id, changed[target].fa_year)]
    after = backtest(changed)[0]
    keys = features.loc[target, ["fa_year", "player_id"]]
    before, after = before.merge(keys), after.merge(keys)
    print(f"  {len(before)}건: 적정가 MAPE {mape(before.fair_linear, before.total):.3f} → {mape(after.fair_linear, after.total):.3f}, "
          f"시장 예상가 {mape(before.market_linear, before.total):.3f} → {mape(after.market_linear, after.total):.3f}")


def main():
    features = pd.read_csv(FEATURES, encoding="utf-8-sig")
    verdicts = pd.read_csv(VERDICTS, encoding="utf-8-sig")
    signed = _signed(features)
    comparables_and_supply(_signed(with_supply(features)))
    bubble(signed)
    bands(verdicts)
    presign_and_size_bias(verdicts)
    fielding(features)


if __name__ == "__main__":
    main()
