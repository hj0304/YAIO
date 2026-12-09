import numpy as np
import pandas as pd
import pytest

from conftest import batter_rows, pitcher_rows
from yaio.fa_price import backtest, build_features, fit_band, fit_baseline, fit_linear, predict_baseline, price_unsigned
from yaio.league import league_constants

COEFFICIENTS = [9.0, 0.3, 1.1, -0.5, 0.007, 0.2]  # 절편, 예측 WAR, log(계약 연수), 나이, 나이², 투수 여부


def market(rng, fa_year, n=20, premium=1.0):
    """COEFFICIENTS를 정확히 따르는 가짜 시장. premium은 그 해 전체에 붙는 웃돈이다."""
    df = pd.DataFrame(dict(
        fa_year=fa_year, proj_war=rng.uniform(0, 6, n), term=rng.integers(1, 7, n), age=rng.integers(27, 38, n),
        pitcher=rng.random(n) < 0.4,
    ))
    df["total"] = premium * price(df)
    return df


def price(df):
    intercept, war, years, age, age2, pitcher = COEFFICIENTS
    return np.exp(
        intercept + war * df.proj_war + years * np.log(df.term) + age * df.age + age2 * df.age**2 + pitcher * df.pitcher
    )


def test_baseline_recovers_price_per_war():
    train = pd.DataFrame(dict(proj_war=[1.0, 3.0, 5.0], term=[2, 4, 6]))
    train["total"] = 5 * train.proj_war * train.term
    price = fit_baseline(train)
    assert price == pytest.approx(5)
    test = pd.DataFrame(dict(proj_war=[2.0, -1.0], term=[3, 2]))
    assert predict_baseline(price, test).tolist() == pytest.approx([30, 0])


def test_linear_recovers_coefficients():
    train = market(np.random.default_rng(0), 2020, n=50)
    assert fit_linear(train) == pytest.approx(COEFFICIENTS, rel=1e-6)


def test_backtest_trains_only_on_earlier_markets():
    rng = np.random.default_rng(1)
    features = pd.concat(
        [market(rng, year) for year in range(2020, 2024)] + [market(rng, 2024, premium=1.3)], ignore_index=True
    )
    verdicts, report = backtest(features, min_train=30)
    # 2020은 학습 계약이 없고 2021은 20건뿐이라 빠진다
    assert report.fa_year.tolist() == [2022, 2023, 2024]
    assert report.contracts.tolist() == [20, 20, 20]
    assert report.mape_linear[:2].tolist() == pytest.approx([0, 0], abs=1e-9)
    assert report.bubble_index.tolist() == pytest.approx([0, 0, 0.3], abs=1e-9)
    assert report.mape_baseline.gt(0.05).all()
    assert len(verdicts) == 60
    assert verdicts[verdicts.fa_year == 2024].overpay.tolist() == pytest.approx([0.3] * 20)
    assert verdicts[verdicts.fa_year == 2024].verdict.eq("오버페이").all()
    assert report.in_band[2] == 0


def test_band_covers_most_contracts_and_labels_the_rest():
    rng = np.random.default_rng(4)
    features = pd.concat([market(rng, year, n=300) for year in (2025, 2026)], ignore_index=True)
    features["total"] *= np.exp(rng.normal(0, 0.2, len(features)))  # 계약마다 다른 웃돈
    train = features[features.fa_year == 2025]
    low, high = fit_band(fit_linear(train), train)
    assert low == pytest.approx(np.exp(-1.2816 * 0.2), rel=0.05)
    assert high == pytest.approx(np.exp(1.2816 * 0.2), rel=0.05)

    verdicts, report = backtest(features)
    assert report.in_band[0] == pytest.approx(0.8, abs=0.06)
    assert (verdicts.fair_low < verdicts.fair_linear).all() and (verdicts.fair_linear < verdicts.fair_high).all()
    over, under = verdicts[verdicts.verdict == "오버페이"], verdicts[verdicts.verdict == "염가"]
    assert len(over) and len(under)
    assert (over.total > over.fair_high).all() and (under.total < under.fair_low).all()


def test_backtest_skips_incomplete_contracts_and_small_samples():
    features = market(np.random.default_rng(2), 2026, n=5)
    features.loc[0, "total"] = np.nan  # 미계약
    verdicts, report = backtest(features)
    assert report.empty and verdicts.empty
    assert "fair_linear" in verdicts.columns


def test_unsigned_players_are_priced_for_each_contract_length():
    rng = np.random.default_rng(3)
    features = pd.concat([market(rng, 2025), market(rng, 2026), market(rng, 2027, n=3)], ignore_index=True)
    features = features.astype({"term": float})
    features["player_id"] = [f"선수{i}" for i in range(len(features))]
    features.loc[features.fa_year == 2027, ["total", "term"]] = np.nan  # 아직 계약 전
    features.loc[0, "total"] = np.nan  # 학습할 계약이 없는 2025 시장의 미계약 선수

    priced = price_unsigned(features)
    assert priced.fa_year.tolist() == [2027, 2027, 2027]
    assert list(priced.columns) == [
        "fa_year", "player_id", "age", "proj_war", "fair_1y", "fair_2y", "fair_3y", "fair_4y", "band_low", "band_high",
    ]
    expected = price(features.loc[priced.index].assign(term=3))
    assert priced.fair_3y.tolist() == pytest.approx(expected.tolist())
    assert (priced.fair_1y < priced.fair_2y).all() and (priced.fair_3y < priced.fair_4y).all()

    assert price_unsigned(features[features.fa_year == 2027]).empty


def test_build_features_projects_each_contract(team_seasons):
    league = league_constants(team_seasons)
    players = pd.DataFrame(dict(
        player_id=["타자", "투수", "빈칸투수", "기록없음", "직전없음"],
        birth_date=["1997-01-01", "1995-01-01", "1993-01-01", "1990-01-01", "1994-01-01"],
    ))
    batters = pd.concat([batter_rows(league, "타자", [2024, 2025, 2026]), batter_rows(league, "직전없음", [2024, 2025])])
    pitchers = pd.concat([
        pitcher_rows(league, "투수", [2024, 2025, 2026]),
        pitcher_rows(league, "빈칸투수", [2025, 2026], ip=60.0, g=60, gs=0),
    ])
    contracts = pd.DataFrame(dict(
        fa_year=[2027, 2027, 2027, 2027, 2020, 2027],
        player_id=["타자", "투수", "빈칸투수", "기록없음", "타자", "직전없음"],
        position=pd.array(["CF", "SP", None, "1B", "CF", "CF"], dtype="str"),
        years=[4, 2, 2, np.nan, 4, 3],
        option_years=[2, np.nan, 1, np.nan, 0, 0],
    ))
    features = build_features(contracts, players, batters, pitchers, league)
    assert features.term.tolist() == pytest.approx([6, 2, 3, np.nan, 4, 3], nan_ok=True)  # 옵션 연수를 더한다
    assert features.age.tolist() == [30, 32, 34, 37, 23, 33]
    assert features.pitcher.tolist() == [False, True, True, False, False, False]  # 포지션이 빈칸이면 타격 기록이 없을 때 투수
    assert features.proj_war[:3].gt(0).all()
    assert features.proj_war[0] > 2 and features.proj_war[1] > 2
    assert features.proj_war[3:].isna().all()  # 기록이 없는 선수, 리그 상수가 없는 연도, 직전 시즌 기록이 없는 선수
