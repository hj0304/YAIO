"""FA 적정 계약 금액과 시장 거품 지수.

모델은 그 해 시장보다 앞선 시장의 계약으로만 학습한다(연도별 순차 검증).
- 기준선: 예측 WAR 1당 단가 × 예측 WAR × 계약 연수
- 선형 모델: log(총액) ~ 예측 WAR + log(계약 연수) + 나이 + 나이² + 투수 여부
  투수는 같은 예측 WAR에도 총액이 높았고, 나이와 총액의 관계는 직선이 아니었다.
- 적정가 구간: 선형 모델 적정가 × 학습 계약의 log 잔차 분위수

계약 연수(term)는 보장 연수에 옵션 연수를 더한 값이다. 발표 총액에 옵션 기간의 돈이 들어 있기 때문이다.
"""

import numpy as np
import pandas as pd

from .projection import project_batters, project_pitchers

BAND = 0.8  # 적정가 구간이 덮으려는 계약의 비율


def build_features(contracts, players, batters, pitchers, league) -> pd.DataFrame:
    """계약 한 줄마다 계약 연수(term), 계약 첫 시즌의 나이(age), 투수 여부(pitcher), 예측 WAR(proj_war)을 붙인다.

    기록이나 리그 상수가 없어 예측할 수 없는 선수는 proj_war가 NaN이다.
    FA 직전 시즌 기록이 아직 없는 선수도 NaN이다. 그 시즌을 결장으로 보고 예측하면 판정이 틀어진다.
    """
    df = contracts.copy()
    df["term"] = df.years + df.option_years.fillna(0)
    birth_year = players.set_index("player_id").birth_date.str[:4].astype(float)
    df["age"] = df.fa_year - df.player_id.map(birth_year)
    df["pitcher"] = False
    df["proj_war"] = np.nan
    for year, group in df.groupby("fa_year"):
        if year - 1 not in league.index:
            continue
        bat = project_batters(batters, players, league, year).war
        pit = project_pitchers(pitchers, players, league, year).war
        # 포지션이 빈칸이면 타격 기록이 없는 선수를 투수로 본다
        is_pitcher = group.position.isin(["SP", "RP"]) | (group.position.isna() & ~group.player_id.isin(bat.index))
        df.loc[group.index, "pitcher"] = is_pitcher
        proj = np.where(is_pitcher, group.player_id.map(pit), group.player_id.map(bat))
        last = pd.concat([batters[batters.season == year - 1], pitchers[pitchers.season == year - 1]]).player_id
        df.loc[group.index, "proj_war"] = np.where(group.player_id.isin(last), proj, np.nan)
    return df


def fit_baseline(train: pd.DataFrame) -> float:
    """예측 WAR 1당 단가(억 원). 예측 WAR이 음수인 선수는 0으로 본다."""
    return train.total.sum() / (train.proj_war.clip(lower=0) * train.term).sum()


def predict_baseline(price: float, df: pd.DataFrame) -> pd.Series:
    return price * df.proj_war.clip(lower=0) * df.term


def _design(df: pd.DataFrame) -> np.ndarray:
    return np.column_stack([np.ones(len(df)), df.proj_war, np.log(df.term), df.age, df.age**2, df.pitcher])


def fit_linear(train: pd.DataFrame) -> np.ndarray:
    """log(총액)에 대한 최소제곱 계수. 순서는 절편, 예측 WAR, log(계약 연수), 나이, 나이², 투수 여부다."""
    return np.linalg.lstsq(_design(train), np.log(train.total), rcond=None)[0]


def predict_linear(coefficients: np.ndarray, df: pd.DataFrame) -> pd.Series:
    return pd.Series(np.exp(_design(df) @ coefficients), index=df.index)


def fit_band(coefficients: np.ndarray, train: pd.DataFrame, coverage: float = BAND) -> tuple[float, float]:
    """적정가에 곱해 구간의 아래와 위를 만드는 두 배수. 학습 계약의 log 잔차 분위수다.

    잔차는 그 계약을 빼고 학습했을 때의 값(leave-one-out)으로 바꿔 쓴다. 학습에 쓴 계약의 잔차는 새 계약의 오차보다 작아서,
    그대로 쓰면 구간이 좁게 나온다.
    """
    design = _design(train)
    leverage = np.einsum("ij,jk,ik->i", design, np.linalg.pinv(design.T @ design), design)
    residual = (np.log(train.total) - design @ coefficients) / (1 - leverage)
    tail = (1 - coverage) / 2
    low, high = np.exp(np.quantile(residual, [tail, 1 - tail]))
    return low, high


def _signed(features: pd.DataFrame) -> pd.DataFrame:
    """금액과 예측 WAR이 다 있어 학습과 판정에 쓸 수 있는 계약."""
    usable = features.dropna(subset=["total", "term", "age", "proj_war"])
    return usable[(usable.total > 0) & (usable.term > 0)]


def price_unsigned(features: pd.DataFrame, years_options=(1, 2, 3, 4), min_train: int = 30) -> pd.DataFrame:
    """총액이 없는 선수(계약 전이거나 미계약)의 적정 총액을 계약 연수별로 매긴다.

    backtest와 같이 그 해보다 앞선 시장의 계약으로 학습한다. 열 이름은 fair_1y, fair_2y …다.
    band_low와 band_high는 적정 총액에 곱해 구간을 만드는 배수다.
    """
    signed = _signed(features)
    unsigned = features[features.total.isna()].dropna(subset=["age", "proj_war"])
    columns = ["fa_year", "player_id", "age", "proj_war"]
    priced = []
    for year, group in unsigned.groupby("fa_year"):
        train = signed[signed.fa_year < year]
        if len(train) < min_train:
            continue
        coefficients = fit_linear(train)
        estimates = {f"fair_{n}y": predict_linear(coefficients, group.assign(term=n)) for n in years_options}
        low, high = fit_band(coefficients, train)
        priced.append(group[columns].assign(**estimates, band_low=low, band_high=high))
    if priced:
        return pd.concat(priced)
    return pd.DataFrame(columns=[*columns, *(f"fair_{n}y" for n in years_options), "band_low", "band_high"])


def backtest(features: pd.DataFrame, min_train: int = 30) -> tuple[pd.DataFrame, pd.DataFrame]:
    """시장 연도마다 그 전 시장의 계약으로 학습해 그 해 계약의 적정가를 매긴다.

    돌려주는 값은 (계약별 판정, 연도별 성적표)다.
    - 판정: fair_baseline, fair_linear(적정 총액), fair_low와 fair_high(적정가 구간),
      overpay(실제 총액 / 선형 적정가 - 1), verdict(구간보다 비싸면 오버페이, 싸면 염가, 안이면 적정)
    - 성적표: 계약 수, WAR 단가, 두 모델의 MAPE, 거품 지수(overpay의 중앙값), 구간 안에 든 계약의 비율
    학습할 계약이 min_train건보다 적은 연도는 건너뛴다.
    """
    usable = _signed(features)
    verdicts, report = [], []
    for year in sorted(usable.fa_year.unique()):
        train, test = usable[usable.fa_year < year], usable[usable.fa_year == year].copy()
        if len(train) < min_train:
            continue
        price = fit_baseline(train)
        test["fair_baseline"] = predict_baseline(price, test)
        coefficients = fit_linear(train)
        low, high = fit_band(coefficients, train)
        test["fair_linear"] = predict_linear(coefficients, test)
        test["fair_low"], test["fair_high"] = low * test.fair_linear, high * test.fair_linear
        test["overpay"] = test.total / test.fair_linear - 1
        expensive, cheap = test.total > test.fair_high, test.total < test.fair_low
        test["verdict"] = np.select([expensive, cheap], ["오버페이", "염가"], "적정")
        verdicts.append(test)
        report.append({
            "fa_year": year,
            "contracts": len(test),
            "price_per_war": price,
            "mape_baseline": ((test.fair_baseline - test.total).abs() / test.total).mean(),
            "mape_linear": ((test.fair_linear - test.total).abs() / test.total).mean(),
            "bubble_index": test.overpay.median(),
            "in_band": (test.verdict == "적정").mean(),
        })
    columns = ["fa_year", "contracts", "price_per_war", "mape_baseline", "mape_linear", "bubble_index", "in_band"]
    extra = ["fair_baseline", "fair_linear", "fair_low", "fair_high", "overpay", "verdict"]
    verdicts = pd.concat(verdicts) if verdicts else usable.iloc[:0].reindex(columns=[*usable.columns, *extra])
    return verdicts, pd.DataFrame(report, columns=columns)
