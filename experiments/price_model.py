"""FA 가격 모델에 무엇을 넣을지 고른 비교 실험. 실행: python -m yaio.pipeline 뒤에 python experiments/price_model.py

모든 줄은 같은 순차 검증을 거친다. 시장 연도마다 그 전 시장의 계약으로만 학습해 그 해 계약의 총액을 예측한다.
- MAPE: 총액 오차의 평균
- RMSLE: log 오차의 제곱평균제곱근. 큰 계약과 작은 계약을 같은 비율로 본다
- 80억+: 실제 총액이 80억 이상인 계약에서 실제 ÷ 예측의 중앙값. 1보다 크면 큰 계약을 낮게 본다는 뜻이다

scikit-learn이 필요하다: pip install -e ".[experiments]"
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MIN_TRAIN = 30
BASE = ["proj_war", "log_term", "age", "age2", "pitcher"]
FAIR = BASE + ["proj_time", "war_term"]
MARKET = FAIR + ["recent_war", "salary_unknown", "log_salary"]
BEFORE_SIGNING = ["proj_war", "age", "age2", "pitcher", "proj_time", "recent_war", "salary_unknown", "log_salary"]


def load() -> pd.DataFrame:
    df = pd.read_csv("data/processed/fa_features.csv", encoding="utf-8-sig")
    df = df.dropna(subset=["total", "term", "age", "proj_war"]).query("total > 0 and term > 0").copy()
    df["log_term"], df["age2"] = np.log(df.term), df.age**2
    df["war_term"] = df.proj_war * df.log_term
    df["salary_unknown"] = df.prev_salary.isna()
    df["log_salary"] = np.log(df.prev_salary.fillna(3.0) / 3.0)
    return df.astype({"pitcher": float, "salary_unknown": float})


def forecast(df: pd.DataFrame, columns: list[str], model=LinearRegression) -> pd.Series:
    """그 해보다 앞선 시장으로만 학습해 예측한 총액."""
    predictions = []
    for year in sorted(df.fa_year.unique()):
        train, test = df[df.fa_year < year], df[df.fa_year == year]
        if len(train) >= MIN_TRAIN:
            fitted = model().fit(train[columns], np.log(train.total))
            predictions.append(pd.Series(np.exp(fitted.predict(test[columns])), index=test.index))
    return pd.concat(predictions)


def score(name: str, df: pd.DataFrame, predicted: pd.Series) -> dict:
    actual = df.total[predicted.index]
    big = actual >= 80
    return {
        "모델": name,
        "MAPE": ((predicted - actual).abs() / actual).mean(),
        "RMSLE": np.sqrt((np.log(actual / predicted) ** 2).mean()),
        "80억+": (actual[big] / predicted[big]).median(),
    }


def main():
    df = load()
    rows = [
        score("기본: 예측 WAR, 연수, 나이, 투수", df, forecast(df, BASE)),
        score("+ 예상 출장량", df, forecast(df, BASE + ["proj_time"])),
        score("+ 예측 WAR × 연수 (적정가 모델)", df, forecast(df, FAIR)),
        score("+ 최근 5년 실적", df, forecast(df, FAIR + ["recent_war"])),
        score("+ 직전 연봉 (시장 예상가 모델)", df, forecast(df, MARKET)),
        score("시장 예상가 특성으로 릿지 회귀", df, forecast(df, MARKET, lambda: make_pipeline(StandardScaler(), Ridge(alpha=5)))),
        score("시장 예상가 특성으로 그래디언트 부스팅", df, forecast(df, MARKET, lambda: HistGradientBoostingRegressor(
            max_depth=2, learning_rate=0.05, max_iter=200, min_samples_leaf=10, random_state=0))),
        score("시장 예상가 특성으로 랜덤 포레스트", df, forecast(df, MARKET, lambda: RandomForestRegressor(
            n_estimators=300, min_samples_leaf=3, random_state=0))),
        score("계약 전: 연수를 모를 때", df, forecast(df, BEFORE_SIGNING)),
    ]
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
