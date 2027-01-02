import numpy as np
import pandas as pd
import pytest

from conftest import batter_rows, pitcher_rows
from yaio.fa_price import (
    backtest, build_features, calibrated_band, comparables, fit_band, fit_widen, market_levels, presign_band, fit_baseline, fit_linear, fit_term, predict_baseline, predict_linear, predict_term,
    price_unsigned, realized_seasons, realized_value, summarize_realized,
)
from yaio.league import league_constants

# 절편, 예측 WAR, log(계약 연수), 나이, 나이², 투수 여부, 예상 출장량, 예측 WAR × log(계약 연수)
COEFFICIENTS = [9.0, 0.3, 1.1, -0.5, 0.007, 0.2, 0.4, 0.05]


def market(rng, fa_year, n=20, premium=1.0):
    """COEFFICIENTS를 정확히 따르는 가짜 시장. premium은 그 해 전체에 붙는 웃돈이다."""
    df = pd.DataFrame(dict(
        fa_year=fa_year, player_id=[f"선수{fa_year}_{i}" for i in range(n)], proj_war=rng.uniform(0, 6, n), term=rng.integers(1, 7, n), age=rng.integers(27, 38, n),
        pitcher=rng.random(n) < 0.4, recent_war=rng.uniform(0, 20, n), proj_time=rng.uniform(0.2, 1.1, n), prev_salary=rng.uniform(0.5, 15, n),
    ))
    df["total"] = premium * price(df)
    return df


def price(df):
    intercept, war, years, age, age2, pitcher, time, war_years = COEFFICIENTS
    return np.exp(
        intercept + war * df.proj_war + years * np.log(df.term) + age * df.age + age2 * df.age**2 + pitcher * df.pitcher
        + time * df.proj_time + war_years * df.proj_war * np.log(df.term)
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


def test_market_price_learns_from_prior_salary_and_works_without_it():
    rng = np.random.default_rng(6)
    train = market(rng, 2025, n=200)
    train.loc[:49, "prev_salary"] = 4.0
    train["total"] *= train.prev_salary**0.3  # 연봉이 높던 선수에게 시장이 더 준다
    train.loc[:49, "prev_salary"] = np.nan  # 연봉을 모르는 계약. 실제로는 모두 4억이었다
    coefficients = fit_linear(train, market=True)
    assert coefficients[-1] == pytest.approx(0.3)
    assert predict_linear(coefficients, train).tolist() == pytest.approx(train.total.tolist())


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
    assert report.mape_market[:2].tolist() == pytest.approx([0, 0], abs=1e-6)  # 최근 실적이 값에 영향을 주지 않는 시장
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
    assert report.in_inner[0] == pytest.approx(0.5, abs=0.08)
    assert (verdicts.fair_low < verdicts.fair_inner_low).all() and (verdicts.fair_inner_high < verdicts.fair_high).all()
    counts = verdicts.verdict.value_counts()
    assert set(counts.index) == {"오버페이", "다소 비쌈", "적정", "다소 쌈", "염가"}
    over, under = verdicts[verdicts.verdict == "오버페이"], verdicts[verdicts.verdict == "염가"]
    assert (over.total > over.fair_high).all() and (under.total < under.fair_low).all()
    lean = verdicts[verdicts.verdict == "다소 비쌈"]
    assert lean.total.between(lean.fair_inner_high, lean.fair_high).all()
    fair = verdicts[verdicts.verdict == "적정"]
    assert fair.total.between(fair.fair_inner_low, fair.fair_inner_high).all()


def test_band_follows_past_forecast_errors_once_enough_markets_are_scored():
    rng = np.random.default_rng(5)
    train = market(rng, 2025, n=300)
    coefficients = fit_linear(train)
    # 시장 세 개를 예측해 보니 학습 잔차보다 훨씬 컸고, 적정가 15억 미만 계약은 오차가 더 컸다
    errors = [pd.DataFrame(dict(error=np.r_[rng.normal(0.1, 0.5, 200), rng.normal(0, 1.0, 100)],
                                fair=np.r_[np.full(200, 40.0), np.full(100, 5.0)])) for _ in range(3)]
    fair = np.array([40.0, 5.0])
    low, high = calibrated_band(errors[:2], coefficients, train, fair)
    assert low.tolist() == [fit_band(coefficients, train)[0]] * 2 and high.tolist() == [fit_band(coefficients, train)[1]] * 2
    low, high = calibrated_band(errors, coefficients, train, fair)
    widen = 1.0  # 시장이 셋뿐이면 넓힐 배수를 고를 수 없어 넓히지 않는다
    assert np.log([low[0], high[0]]) == pytest.approx([0.1 - 1.2816 * 0.5 * widen, 0.1 + 1.2816 * 0.5 * widen], abs=0.1)
    assert np.log([low[1], high[1]]) == pytest.approx([-1.2816 * widen, 1.2816 * widen], abs=0.2)  # 15억 미만은 따로, 더 넓게 잡는다
    inner_low, inner_high = calibrated_band(errors, coefficients, train, fair, coverage=0.5)
    assert (low < inner_low).all() and (inner_high < high).all()
    # 한쪽 오차가 25개보다 적으면 그쪽은 전체 오차로 잡는다
    few = [frame.iloc[:208] for frame in errors]  # 15억 미만 계약이 시장마다 8개, 모두 24개
    low, high = calibrated_band(few, coefficients, train, fair)
    bottom, top = np.quantile(pd.concat(few).error, [0.1, 0.9])
    assert np.log(low[1]) == pytest.approx((bottom + top) / 2 - (top - bottom) / 2 * widen)


def test_widen_is_chosen_from_earlier_markets_only():
    rng = np.random.default_rng(6)

    def markets(spreads):
        return [pd.DataFrame(dict(error=rng.normal(0, spread, 400), fair=40.0)) for spread in spreads]

    assert fit_widen(markets([0.4] * 4)) == 1.0  # 앞선 오차로 구간을 잡아 본 시장이 하나뿐이다
    assert fit_widen(markets([0.4] * 8)) == pytest.approx(1.0, abs=0.05)  # 오차가 해마다 같으면 넓히지 않는다
    assert fit_widen(markets([0.3, 0.3, 0.3, 0.45, 0.45, 0.45, 0.45, 0.45])) >= 1.15  # 뒤 시장의 오차가 커지면 넓힌다
    errors = markets([0.3, 0.3, 0.3, 0.45, 0.45, 0.45])
    low, high = calibrated_band(errors, None, None, np.array([40.0]), widen=1.2)
    bottom, top = np.quantile(pd.concat(errors).error, [0.1, 0.9])
    middle, half = (bottom + top) / 2, (top - bottom) / 2 * 1.2
    assert np.log([low[0], high[0]]) == pytest.approx([middle - half, middle + half])


def test_presign_range_follows_past_presign_errors():
    rng = np.random.default_rng(7)
    errors = [pd.DataFrame(dict(error=rng.normal(0, 0.6, 300), fair=40.0)) for _ in range(5)]
    expected = np.array([40.0, 80.0])
    low, high = presign_band(errors[:2], expected)
    assert np.isnan(low).all() and np.isnan(high).all()  # 오차를 잰 시장이 셋보다 적다
    low, high = presign_band(errors, expected)
    assert (low < expected).all() and (expected < high).all()
    assert np.log(high / expected) == pytest.approx([1.2816 * 0.6] * 2, abs=0.15)  # 오차가 해마다 같아 넓히지 않는다


def test_term_model_learns_which_players_get_long_contracts():
    rng = np.random.default_rng(7)
    train = market(rng, 2025, n=400)
    train["term"] = np.where(train.age < 31, 4, 2)  # 젊으면 4년, 아니면 2년
    chances = predict_term(fit_term(train), pd.DataFrame(dict(
        proj_war=3.0, age=[28, 36], pitcher=False, proj_time=0.8, recent_war=10.0,
    )))
    assert chances.columns.tolist() == [1, 2, 3, 4, 5]
    assert chances.loc[0, 4] > 0.8 and chances.loc[1, 2] > 0.8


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
        "term_expected", "term_prob", "total_expected", "total_low", "total_high", "p_1y", "p_2y", "p_3y", "p_4y", "p_5y", "comparables",
    ]
    chances = priced[["p_1y", "p_2y", "p_3y", "p_4y", "p_5y"]]
    assert chances.sum(axis=1).tolist() == pytest.approx([1, 1, 1])
    long = features.term[features.total.notna() & (features.term >= 5)].median()  # 5년 이상은 학습 계약의 중앙 연수로 매긴다
    middle = (chances.cumsum(axis=1) < 0.5).sum(axis=1)  # 짧은 쪽부터 더해 절반을 넘는 연수
    assert priced.term_expected.tolist() == [(1, 2, 3, 4, long)[i] for i in middle]
    assert priced.term_prob.tolist() == pytest.approx([chances.iloc[row, i] for row, i in enumerate(middle)])
    by_term = [price(features.loc[priced.index].assign(term=n)) for n in (1, 2, 3, 4, long)]
    assert priced.total_expected.tolist() == pytest.approx(sum(chances.iloc[:, i] * by_term[i] for i in range(5)).tolist())
    expected = price(features.loc[priced.index].assign(term=3))
    assert priced.fair_3y.tolist() == pytest.approx(expected.tolist())
    assert (priced.fair_1y < priced.fair_2y).all() and (priced.fair_3y < priced.fair_4y).all()

    assert price_unsigned(features[features.fa_year == 2027]).empty


def test_comparables_pick_the_nearest_contracts_of_the_same_role():
    past = pd.DataFrame(dict(
        fa_year=[2020, 2021, 2022, 2023, 2024], player_id=["가_1", "나_1", "다_1", "라_1", "마_1"],
        proj_war=[3.0, 3.1, 0.5, 3.0, 2.9], age=[30, 31, 36, 30, 30], proj_time=[1.0, 1.0, 0.4, 1.0, 1.0],
        pitcher=[False, False, False, True, False], term=[4.0, 4.0, 1.0, 4.0, 1.0], total=[60.0, 70.0, 3.0, 80.0, 15.0],
    ))
    new = pd.DataFrame(dict(proj_war=[3.0], age=[30], proj_time=[1.0], pitcher=[False], term=[4.0]), index=[7])
    # 투수 라는 빠지고, 성적이 비슷해도 1년 계약인 마는 연수가 달라 뒤로 밀린다
    assert comparables(past, new, k=2).tolist() == ["가(2020 4년 60.0억), 나(2021 4년 70.0억)"]
    assert comparables(past, new, k=1, use_term=False).tolist() == ["가(2020 4년 60.0억)"]


def test_market_levels_measure_each_markets_premium_and_convert_comparables():
    rng = np.random.default_rng(5)
    features = pd.concat([market(rng, 2025, n=30), market(rng, 2026, n=30, premium=1.5)], ignore_index=True)
    levels = market_levels(features, shrink=0)
    assert levels[2026] / levels[2025] == pytest.approx(1.5)
    assert (levels * 30).sum() / 60 == pytest.approx(1, abs=0.05)  # 계약 수 가중 평균이 1 근처다
    shrunk = market_levels(features)  # 계약이 30건이면 값의 3/4만 믿는다
    assert np.log(shrunk[2026] / shrunk[2025]) == pytest.approx(0.75 * np.log(1.5))

    past = features[features.fa_year == 2025].iloc[[0]]
    new = features[features.fa_year == 2026].iloc[[0]]
    converted = past.total.iloc[0] * levels[2026] / levels[2025]
    assert comparables(past, new.assign(pitcher=past.pitcher.iloc[0]), k=1, levels=levels).iloc[0].endswith(
        f" → 2026 시세 {converted:,.1f}억)")
    assert "시세" not in comparables(past, past, k=1, levels=levels).iloc[0]  # 같은 시장의 계약은 바꾸지 않는다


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
    assert features.recent_war[0] == pytest.approx(batters[batters.player_id == "타자"].war.sum())
    assert features.recent_war[3] == 0 and features.recent_war[4] == 0  # 기록이 없는 선수, 그 해보다 앞선 기록이 없는 계약
    assert features.proj_war[3:].isna().all()  # 기록이 없는 선수, 리그 상수가 없는 연도, 직전 시즌 기록이 없는 선수


def test_realized_value_counts_only_the_seasons_already_played():
    verdicts = pd.DataFrame(dict(
        fa_year=[2024, 2026, 2027], player_id=["가", "나", "다"], term=[2.0, 4.0, 4.0], total=[20.0, 80.0, 100.0],
        verdict=["염가", "오버페이", "오버페이"],
    ))
    batters = pd.DataFrame(dict(season=[2023, 2024, 2025, 2026], player_id=["가", "가", "가", "나"], war=[9.0, 3.0, 1.0, 0.5]))
    pitchers = pd.DataFrame(dict(season=[2026], player_id=["가"], war=[5.0]))  # 계약이 끝난 뒤의 시즌
    table = realized_value(verdicts, batters, pitchers).set_index("verdict")
    assert table.index.tolist() == ["염가", "오버페이"]  # 2027 계약은 아직 치른 시즌이 없다
    assert table.loc["염가", ["contracts", "seasons", "cost", "war", "cost_per_war"]].tolist() == [1, 2, 20, 4, 5]
    assert table.loc["오버페이", ["contracts", "seasons", "cost", "war", "cost_per_war"]].tolist() == [1, 1, 20, 0.5, 40]


def test_missing_and_unusable_seasons_do_not_charge_cost():
    deals = pd.DataFrame([dict(player_id="가", fa_year=2023, verdict="적정", term=4, total=40)])
    bat = pd.DataFrame(dict(player_id=["가", "가"], season=[2023, 2024], war=[2.0, np.nan]))
    absent = pd.DataFrame([dict(player_id="가", season=2025, evidence="전체 명단 확인")])
    detail = realized_seasons(deals, bat, bat.iloc[:0], absences=absent, last_season=2026)
    assert detail.status.tolist() == ["기록 있음", "계산 불가", "무출전 확인", "미수집"]
    assert detail.loc[[1, 3], ["war", "cost"]].isna().all(axis=None)
    assert detail.loc[2, "war"] == 0
    row = summarize_realized(detail).iloc[0]
    assert (row.seasons, row.absent, row.pending, row.war, row.cost, row.cost_per_war) == (2, 1, 2, 2, 20, 10)
    with pytest.raises(ValueError, match="충돌"):
        realized_seasons(deals, bat, bat.iloc[:0], absences=absent.assign(season=2024))


def test_replacement_deal_ends_old_term_even_if_new_deal_has_no_verdict():
    deals = pd.DataFrame([dict(player_id="가", fa_year=2025, verdict="적정", term=2, total=20),
                          dict(player_id="가", fa_year=2023, verdict="염가", term=4, total=32)])
    bat = pd.DataFrame(dict(player_id=["가"] * 4, season=[2023, 2024, 2025, 2026], war=[1, 1, 2, 2]))
    detail = realized_seasons(deals, bat, bat.iloc[:0])
    assert not detail.duplicated(["player_id", "season"]).any()
    assert detail.cost.sum() == 36 and detail.war.sum() == 6
    terms = pd.DataFrame([dict(player_id="가", fa_year=2023, effective_years=2, effective_total=18, evidence="계약서")])
    contracts = deals.assign(result="잔류")
    rows = realized_seasons(deals.tail(1), bat, bat.iloc[:0], contracts=contracts)
    assert rows.season.tolist() == [2023, 2024] and rows.cost.sum() == 16
    rows = realized_seasons(deals, bat, bat.iloc[:0], terms=terms)
    assert rows.cost.sum() == 38 and rows.war.sum() == 6
    assert deals.total.sum() == 52
    with pytest.raises(ValueError, match="기간"):
        realized_seasons(deals, bat, bat.iloc[:0], terms=terms.assign(effective_years=5))


@pytest.mark.parametrize("war", [0, -1, np.nan, np.inf])
def test_no_price_per_war_without_positive_war(war):
    deals = pd.DataFrame([dict(player_id="가", fa_year=2026, verdict="적정", term=1, total=10)])
    bat = pd.DataFrame(dict(player_id=["가"], season=[2026], war=[war]))
    row = realized_value(deals, bat, bat.iloc[:0]).iloc[0]
    assert pd.isna(row.cost_per_war)
    assert row.pending == int(not np.isfinite(war))
    if row.pending:
        assert row.contracts == row.seasons == 0 and pd.isna(row.cost)


def test_duplicate_season_rejected_but_two_way_player_has_one_cost():
    deals = pd.DataFrame([dict(player_id="가", fa_year=2026, verdict="적정", term=1, total=10)])
    bat = pd.DataFrame(dict(player_id=["가"], season=[2026], war=[1.0]))
    with pytest.raises(ValueError, match="중복"):
        realized_seasons(deals, pd.concat([bat, bat]), bat.iloc[:0])
    row = realized_value(deals, bat, bat.assign(war=1.5)).iloc[0]
    assert row.war == 2.5 and row.cost == 10 and row.seasons == 1
    assert realized_value(deals, bat, bat.assign(war=np.nan)).iloc[0].pending == 1
