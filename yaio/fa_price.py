"""FA 적정 계약 금액과 시장 거품 지수.

모델은 그 해 시장보다 앞선 시장의 계약으로만 학습한다(연도별 순차 검증).
- 기준선: 예측 WAR 1당 단가 × 예측 WAR × 계약 연수
- 선형 모델: log(총액) ~ 예측 WAR + log(계약 연수) + 나이 + 나이² + 투수 여부 + 예상 출장량 + 예측 WAR × log(계약 연수)
  투수는 같은 예측 WAR에도 총액이 높았고, 나이와 총액의 관계는 직선이 아니었다.
  같은 예측 WAR이라도 주전으로 뛸 선수가 더 받았고, 계약이 길수록 예측 WAR의 값이 커졌다.
- 적정가 구간: 앞선 시장들을 예측했을 때 실제로 난 오차의 분위수. 그런 시장이 아직 적으면 학습 계약의 잔차로 잡는다.
  적정가가 15억보다 작은 계약은 오차가 훨씬 커서(log 오차 표준편차 0.54 대 0.37) 구간을 따로 잡는다. 하나로 잡으면 큰 계약의 구간까지 넓어진다.
  다음 시장의 오차는 앞선 시장들보다 커서 분위수를 그대로 쓰면 덜 덮는다. 그래서 구간을 넓힐 배수를 그 해보다 앞선 시장만 보고 고른다.
- 판정: 안쪽 50% 구간 안이면 적정, 그 밖이지만 80% 구간 안이면 다소 비쌈·다소 쌈, 80% 구간 밖이면 오버페이·염가다.
- 시장 예상가: 선형 모델에 최근 다섯 시즌의 WAR 합계와 FA 직전 시즌 연봉을 더한 것. 적정가는 앞으로의 성적만 보고,
  시장 예상가는 시장이 지난 실적과 이름값에 주는 값까지 본다. 판정은 적정가로만 한다.
- 예상 계약: 계약 전에는 연수를 모른다. 연수별 확률(1~4년, 5년 이상)을 예측 WAR, 나이, 투수 여부, 예상 출장량, 최근 실적으로
  예측하고, 연수별 시장 예상가를 그 확률로 가중해 예상 총액으로 본다. 연수가 한 해만 어긋나도 총액이 크게 달라져 오차가 훨씬 크다.
- 유사 계약: 판정의 근거로 보여 주는 앞선 시장의 비슷한 계약. 총액은 시장 시세 지수로 그 해 시세로 바꿔 함께 적는다. 가격에는 쓰지 않는다. 유사 계약만으로 매긴 값은 선형 모델보다
  오차가 컸고(MAPE 0.40 이상), 선형 모델에 섞어도 나아지지 않았다.

계약 연수(term)는 보장 연수에 옵션 연수를 더한 값이다. 발표 총액에 옵션 기간의 돈이 들어 있기 때문이다.
"""

import numpy as np
import pandas as pd

from .projection import project_batters, project_pitchers

BAND = 0.8  # 적정가 구간이 덮으려는 계약의 비율. 이 밖이면 오버페이·염가다
INNER_BAND = 0.5  # 안쪽 구간이 덮으려는 계약의 비율. 이 안이면 적정, 밖이면 다소 비쌈·다소 쌈이다
BAND_SPLIT = 15.0  # 적정가가 이보다 작은 계약은 구간을 따로 잡는다(억 원)
MIN_GROUP_ERRORS = 25  # 구간을 따로 잡는 데 필요한 앞선 오차의 수. 모자라면 전체 오차로 잡는다
WIDEN_GRID = np.round(np.arange(1.0, 1.51, 0.05), 2)  # 구간을 넓힐 배수의 후보. 1.0은 넓히지 않는 것이다
WIDEN_MIN_MARKETS = 2  # 넓힐 배수를 고르는 데 필요한, 앞선 오차로 구간을 잡아 본 시장의 수
VERDICTS = ["염가", "다소 쌈", "적정", "다소 비쌈", "오버페이"]  # 싼 쪽부터
RECENT_SEASONS = 5  # 시장 예상가가 보는 지난 실적의 길이
CALIBRATION_MARKETS = 3  # 구간을 과거 예측 오차로 잡는 데 필요한 시장 수
TYPICAL_SALARY = 3.0  # FA 직전 연봉의 보통 수준(억 원). 연봉을 모르는 선수에게 쓴다
TERM_CLASSES = [1, 2, 3, 4, 5]  # 예상 계약 연수의 갈래. 5는 5년 이상이다
FULL_PA, FULL_IP = 600, 180  # 예상 출장량을 재는 단위. 주전 타자와 선발 투수의 한 시즌
COMPARABLES = 3  # 판정마다 보여 주는 유사 계약의 수
LEVEL_SHRINK = 10  # 시장 시세 지수를 평균 쪽으로 당기는 세기. 계약이 10건인 시장의 값은 절반만 믿는다


def build_features(contracts, players, batters, pitchers, league) -> pd.DataFrame:
    """계약 한 줄마다 계약 연수(term), 계약 첫 시즌의 나이(age), 투수 여부(pitcher), 예측 WAR(proj_war)을 붙인다.

    proj_time은 예상 출장량이다. 타자는 예측 타석 ÷ 600, 투수는 예측 이닝 ÷ 180이다.

    recent_war는 직전 다섯 시즌의 WAR 합계다. 0보다 작은 시즌은 0으로 센다.

    기록이나 리그 상수가 없어 예측할 수 없는 선수는 proj_war가 NaN이다.
    FA 직전 시즌 기록이 아직 없는 선수도 NaN이다. 그 시즌을 결장으로 보고 예측하면 판정이 틀어진다.
    """
    df = contracts.copy()
    df["term"] = df.years + df.option_years.fillna(0)
    birth_year = players.set_index("player_id").birth_date.str[:4].astype(float)
    df["age"] = df.fa_year - df.player_id.map(birth_year)
    df["pitcher"] = False
    df["proj_war"] = np.nan
    df["proj_time"] = np.nan
    war = pd.concat([batters[["season", "player_id", "war"]], pitchers[["season", "player_id", "war"]]])
    war = war.assign(war=war.war.clip(lower=0)).dropna()
    df["recent_war"] = [
        war[(war.player_id == player) & war.season.between(year - RECENT_SEASONS, year - 1)].war.sum()
        for player, year in zip(df.player_id, df.fa_year)
    ]
    for year, group in df.groupby("fa_year"):
        if year - 1 not in league.index:
            continue
        bat = project_batters(batters, players, league, year)
        pit = project_pitchers(pitchers, players, league, year)
        # 포지션이 빈칸이면 타격 기록이 없는 선수를 투수로 본다
        is_pitcher = group.position.isin(["SP", "RP"]) | (group.position.isna() & ~group.player_id.isin(bat.index))
        df.loc[group.index, "pitcher"] = is_pitcher
        proj = np.where(is_pitcher, group.player_id.map(pit.war), group.player_id.map(bat.war))
        time = np.where(is_pitcher, group.player_id.map(pit.ip) / FULL_IP, group.player_id.map(bat.pa) / FULL_PA)
        last = pd.concat([batters[batters.season == year - 1], pitchers[pitchers.season == year - 1]]).player_id
        df.loc[group.index, "proj_war"] = np.where(group.player_id.isin(last), proj, np.nan)
        df.loc[group.index, "proj_time"] = np.where(group.player_id.isin(last), time, np.nan)
    return df


def fit_baseline(train: pd.DataFrame) -> float:
    """예측 WAR 1당 단가(억 원). 예측 WAR이 음수인 선수는 0으로 본다."""
    return train.total.sum() / (train.proj_war.clip(lower=0) * train.term).sum()


def predict_baseline(price: float, df: pd.DataFrame) -> pd.Series:
    return price * df.proj_war.clip(lower=0) * df.term


def _design(df: pd.DataFrame, market: bool = False) -> np.ndarray:
    years = np.log(df.term)
    columns = [np.ones(len(df)), df.proj_war, years, df.age, df.age**2, df.pitcher, df.proj_time, df.proj_war * years]
    if market:
        # 직전 연봉을 모르는 계약은 보통 수준으로 두고, 모른다는 표시를 따로 넣는다
        unknown = df.prev_salary.isna()
        columns += [df.recent_war, unknown, np.log(df.prev_salary.fillna(TYPICAL_SALARY) / TYPICAL_SALARY)]
    return np.column_stack(columns)


def fit_linear(train: pd.DataFrame, market: bool = False) -> np.ndarray:
    """log(총액)에 대한 최소제곱 계수.

    순서는 절편, 예측 WAR, log(계약 연수), 나이, 나이², 투수 여부, 예상 출장량, 예측 WAR × log(계약 연수)다.

    market이면 최근 실적(recent_war), 직전 연봉을 모른다는 표시, log(직전 연봉 ÷ 3억)의 계수가 끝에 붙는다.
    """
    return np.linalg.lstsq(_design(train, market), np.log(train.total), rcond=None)[0]


def predict_linear(coefficients: np.ndarray, df: pd.DataFrame) -> pd.Series:
    market = len(coefficients) > 8
    return pd.Series(np.exp(_design(df, market) @ coefficients), index=df.index)


def fit_term(train: pd.DataFrame, steps: int = 3000) -> dict:
    """계약 연수의 확률 모델. 1년, 2년, 3년, 4년, 5년 이상 가운데 하나를 고르는 다항 로지스틱 회귀다.

    계약 전에 아는 값만 쓴다. 연수를 숫자로 회귀하면 예측이 평균인 2~3년으로 몰린다.
    KBO FA는 4년 계약이 가장 흔하고, 분류 모델은 그 쏠림을 그대로 배운다.
    """
    raw = _term_inputs(train)
    mean, scale = raw.mean(axis=0), raw.std(axis=0)
    scale[scale == 0] = 1.0
    design = np.column_stack([np.ones(len(raw)), (raw - mean) / scale])
    target = np.eye(len(TERM_CLASSES))[train.term.round().clip(1, TERM_CLASSES[-1]).astype(int) - 1]
    weights = np.zeros((design.shape[1], len(TERM_CLASSES)))
    penalty = np.ones((design.shape[1], 1)) / len(raw)
    penalty[0] = 0  # 절편은 줄이지 않는다
    for _ in range(steps):  # 경사 하강
        weights -= 0.5 * (design.T @ (_softmax(design @ weights) - target) / len(raw) + penalty * weights)
    long = train.term[train.term >= TERM_CLASSES[-1]]
    return {"mean": mean, "scale": scale, "weights": weights, "long_term": float(long.median()) if len(long) else 6.0}


def predict_term(model: dict, df: pd.DataFrame) -> pd.DataFrame:
    """계약 연수별 확률. 열은 TERM_CLASSES(1~5, 5는 5년 이상)다."""
    design = np.column_stack([np.ones(len(df)), (_term_inputs(df) - model["mean"]) / model["scale"]])
    return pd.DataFrame(_softmax(design @ model["weights"]), index=df.index, columns=TERM_CLASSES)


def expected_contract(term_model: dict, market: np.ndarray, df: pd.DataFrame) -> pd.DataFrame:
    """계약 전 예상 계약. term_expected는 연수 확률의 중앙값(짧은 쪽부터 더해 절반을 넘는 연수), term_prob은 그 연수의 확률이다.

    확률이 가장 높은 연수를 고르면 2년과 4년만 나오고 3년이 거의 나오지 않는다. 3년은 늘 2등이기 때문이다.

    total_expected는 연수별 시장 예상가를 연수 확률로 가중한 값이다. 5년 이상은 학습 계약 가운데 장기 계약의 중앙 연수로 값을 매긴다.
    """
    probabilities = predict_term(term_model, df)
    years = [term_model["long_term"] if n == TERM_CLASSES[-1] else n for n in TERM_CLASSES]
    prices = np.column_stack([predict_linear(market, df.assign(term=n)) for n in years])
    chances = probabilities.to_numpy()
    middle = (chances.cumsum(axis=1) < 0.5).sum(axis=1).clip(max=len(years) - 1)
    return pd.DataFrame({
        "term_expected": np.array(years)[middle],
        "term_prob": chances[np.arange(len(df)), middle],
        "total_expected": (probabilities.to_numpy() * prices).sum(axis=1),
    }, index=df.index)


def _term_inputs(df: pd.DataFrame) -> np.ndarray:
    return np.column_stack([df.proj_war, df.age, df.age**2, df.pitcher, df.proj_time, df.recent_war]).astype(float)


def _softmax(scores: np.ndarray) -> np.ndarray:
    scores = np.exp(scores - scores.max(axis=1, keepdims=True))
    return scores / scores.sum(axis=1, keepdims=True)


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


def calibrated_band(errors: list, coefficients: np.ndarray, train: pd.DataFrame, fair, coverage: float = BAND,
                    widen: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """fair(적정가)마다 구간의 아래와 위를 만드는 두 배수.

    errors는 앞선 시장마다 그 전 시장으로만 학습해 예측했을 때의 표이고, 열은 error(log(실제 / 적정가))와 fair(적정가)다.
    학습 계약의 잔차는 다음 시장에서 실제로 나는 오차보다 작다. 시장 수준이 해마다 달라지기 때문이다.
    그래서 예측해 본 시장이 CALIBRATION_MARKETS개 이상이면 그 오차로 구간을 잡고, 모자라면 fit_band로 잡는다.
    앞선 오차로 잡을 때는 적정가가 BAND_SPLIT보다 작은 계약과 큰 계약을 따로 잡고(_error_band),
    가운데를 두고 log 눈금에서 widen배로 넓힌다. widen을 주지 않으면 fit_widen으로 앞선 시장에서 고른다.
    """
    if len(errors) < CALIBRATION_MARKETS:
        low, high = np.empty(len(fair)), np.empty(len(fair))
        low[:], high[:] = fit_band(coefficients, train, coverage)
        return low, high
    if widen is None:
        widen = fit_widen(errors, coverage)
    return _error_band(pd.concat(errors), fair, coverage, widen)


def _error_band(past: pd.DataFrame, fair, coverage: float, widen: float) -> tuple[np.ndarray, np.ndarray]:
    """past의 오차 분위수로 잡은 구간. 적정가가 BAND_SPLIT보다 작은 계약과 큰 계약을 따로 잡고,
    한쪽 오차가 MIN_GROUP_ERRORS개보다 적으면 그쪽은 전체 오차로 잡는다."""
    small = np.asarray(fair, dtype=float) < BAND_SPLIT
    low, high = np.empty(len(small)), np.empty(len(small))
    tail = (1 - coverage) / 2
    for flag in (True, False):
        group = past[(past.fair < BAND_SPLIT) == flag]
        pool = group if len(group) >= MIN_GROUP_ERRORS else past
        bottom, top = np.quantile(pool.error, [tail, 1 - tail])
        middle, half = (bottom + top) / 2, (top - bottom) / 2 * widen
        low[small == flag], high[small == flag] = np.exp(middle - half), np.exp(middle + half)
    return low, high


def fit_widen(errors: list, coverage: float = BAND) -> float:
    """구간을 넓힐 배수. 앞선 시장마다 그보다 먼저 쌓인 오차로 구간을 잡아 보고, 덮은 비율이 coverage에 가장 가까운 배수를 고른다.

    다음 시장의 오차는 앞선 시장들보다 커서 분위수를 그대로 쓰면 덜 덮는다. 그 정도를 그 해보다 앞선 시장만 보고 정한다.
    그렇게 잡아 볼 시장이 WIDEN_MIN_MARKETS개보다 적으면 넓히지 않는다(1.0).
    """
    scored = range(CALIBRATION_MARKETS, len(errors))
    if len(scored) < WIDEN_MIN_MARKETS:
        return 1.0
    gaps = []
    for widen in WIDEN_GRID:
        hits = []
        for j in scored:
            low, high = _error_band(pd.concat(errors[:j]), errors[j].fair, coverage, widen)
            ratio = np.exp(errors[j].error.to_numpy())
            hits.append((low <= ratio) & (ratio <= high))
        gaps.append(abs(np.concatenate(hits).mean() - coverage))
    return float(WIDEN_GRID[int(np.argmin(gaps))])


def market_levels(signed: pd.DataFrame, shrink: float = LEVEL_SHRINK) -> pd.Series:
    """시장 연도별 시세 지수. 같은 조건(적정가 모델의 특성)의 선수가 그 시장에서 평균보다 몇 배를 받았는지다.

    적정가 모델에 시장마다 따로 절편을 두고 한꺼번에 맞춘 뒤, 그 절편을 계약 수 가중 평균이 1이 되게 맞춘다.
    시장마다 계약이 15건 안팎이라 값이 흔들려서, 계약 n건인 시장의 값은 n / (n + shrink)만큼만 믿는다.
    선수 조건을 맞춘 시세는 해마다 고르게 오르지 않고 시장마다 출렁여서, 소비자물가나 연 상승률 대신 이 지수를 쓴다.
    """
    years = sorted(signed.fa_year.unique())
    if len(years) < 2:
        return pd.Series(1.0, index=years)
    dummies = [(signed.fa_year == year).to_numpy(float) for year in years]
    design = np.column_stack([_design(signed)[:, 1:], *dummies])
    effect = pd.Series(np.linalg.lstsq(design, np.log(signed.total), rcond=None)[0][-len(years):], index=years)
    count = signed.fa_year.value_counts().reindex(years)
    effect -= (effect * count).sum() / count.sum()
    return np.exp(effect * count / (count + shrink))


def comparables(past: pd.DataFrame, df: pd.DataFrame, k: int = COMPARABLES, use_term: bool = True,
                levels: pd.Series | None = None) -> pd.Series:
    """df의 계약마다 past에서 가장 비슷한 계약 k건을 "이름(연도 n년 총액억)"으로 이어 적는다.

    levels(market_levels의 값)를 주면 다른 해의 계약에 "→ 그 해 시세 총액억"을 덧붙인다.
    df의 시장이 levels에 없으면 그보다 앞선 가장 최근 시장의 시세로 바꾼다.

    투수는 투수끼리, 타자는 타자끼리 견주고 예측 WAR, 나이, 예상 출장량의 표준화 거리로 고른다.
    use_term이면 log(계약 연수)도 거리에 넣고 두 배로 무겁게 본다. 연수가 다르면 총액이 크게 달라서다.
    """
    columns = ["proj_war", "age", "proj_time"]

    def table(rows):
        out = rows[columns].astype(float)
        return out.assign(log_term=np.log(rows.term)) if use_term else out

    pool = table(past)
    scale = pool.std().replace(0, 1).fillna(1)
    if use_term:
        scale["log_term"] /= 2
    found = {}
    for index, row in table(df).iterrows():
        same = past.pitcher == df.at[index, "pitcher"]
        distance = (((pool[same] - row) / scale) ** 2).sum(axis=1, min_count=1)
        near = past.loc[distance.nsmallest(k).index]
        target = df.at[index, "fa_year"] if levels is not None else None
        known = levels[levels.index <= target] if levels is not None else pd.Series(dtype=float)
        texts = []
        for player, year, term, total in zip(near.player_id, near.fa_year, near.term, near.total):
            text = f"{player.split('_')[0]}({year} {term:g}년 {total:,.1f}억"
            if len(known) and year != target and year in levels.index:
                text += f" → {target} 시세 {total * known.iloc[-1] / levels[year]:,.1f}억"
            texts.append(text + ")")
        found[index] = ", ".join(texts)
    return pd.Series(found, index=df.index, dtype=object)


def presign_band(errors: list, expected) -> tuple[np.ndarray, np.ndarray]:
    """계약 전 예상 총액(expected)의 80% 범위(억 원). errors는 앞선 시장마다 log(실제 / 계약 전 예상 총액)과 그 예상 총액의 표다.

    적정 구간과 같이 앞선 시장의 오차로 잡고, 규모별로 나누고, 넓힐 배수를 앞선 시장에서 고른다.
    오차를 잰 시장이 CALIBRATION_MARKETS개보다 적으면 범위를 비운다(NaN).
    """
    expected = np.asarray(expected, dtype=float)
    if len(errors) < CALIBRATION_MARKETS:
        return np.full(len(expected), np.nan), np.full(len(expected), np.nan)
    low, high = _error_band(pd.concat(errors), expected, BAND, fit_widen(errors))
    return low * expected, high * expected


def _presign_errors(test: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"error": np.log(test.total / test.total_expected), "fair": test.total_expected})


def _signed(features: pd.DataFrame) -> pd.DataFrame:
    """금액과 예측 WAR이 다 있어 학습과 판정에 쓸 수 있는 계약."""
    usable = features.dropna(subset=["total", "term", "age", "proj_war"])
    return usable[(usable.total > 0) & (usable.term > 0)]


def price_unsigned(features: pd.DataFrame, years_options=(1, 2, 3, 4), min_train: int = 30) -> pd.DataFrame:
    """총액이 없는 선수(계약 전이거나 미계약)의 적정 총액을 계약 연수별로 매긴다.

    backtest와 같이 그 해보다 앞선 시장의 계약으로 학습한다. 열 이름은 fair_1y, fair_2y …다.
    band_low와 band_high는 적정 총액에 곱해 구간을 만드는 배수다. 적정가 규모를 가를 때는 예상 연수의 적정가를 쓴다.
    term_expected, term_prob, total_expected는 expected_contract의 값이고 p_1y … p_5y는 연수별 확률이다(p_5y는 5년 이상).
    comparables는 연수를 빼고 고른 유사 계약이다. total_low와 total_high는 예상 총액의 80% 범위다(presign_band).
    """
    signed = _signed(features)
    past = backtest(features, min_train)[0]
    unsigned = features[features.total.isna()].dropna(subset=["age", "proj_war"])
    columns = ["fa_year", "player_id", "age", "proj_war"]
    priced = []
    for year, group in unsigned.groupby("fa_year"):
        train = signed[signed.fa_year < year]
        if len(train) < min_train:
            continue
        coefficients = fit_linear(train)
        estimates = {f"fair_{n}y": predict_linear(coefficients, group.assign(term=n)) for n in years_options}
        errors = [_errors(market) for _, market in past[past.fa_year < year].groupby("fa_year")]
        term_model = fit_term(train)
        chances = predict_term(term_model, group).rename(columns=lambda n: f"p_{n}y")
        expected = expected_contract(term_model, fit_linear(train, market=True), group)
        reference = predict_linear(coefficients, group.assign(term=expected.term_expected))
        low, high = calibrated_band(errors, coefficients, train, reference)
        presign = [_presign_errors(market) for _, market in past[past.fa_year < year].groupby("fa_year")]
        expected["total_low"], expected["total_high"] = presign_band(presign, expected.total_expected)
        similar = comparables(train, group, use_term=False, levels=market_levels(signed)).rename("comparables")
        priced.append(pd.concat([group[columns].assign(**estimates, band_low=low, band_high=high), expected, chances, similar], axis=1))
    if priced:
        return pd.concat(priced)
    extra = ["band_low", "band_high", "term_expected", "term_prob", "total_expected", "total_low", "total_high",
             *(f"p_{n}y" for n in TERM_CLASSES), "comparables"]
    return pd.DataFrame(columns=[*columns, *(f"fair_{n}y" for n in years_options), *extra])


def _errors(test: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"error": np.log(test.total / test.fair_linear), "fair": test.fair_linear})


def backtest(features: pd.DataFrame, min_train: int = 30) -> tuple[pd.DataFrame, pd.DataFrame]:
    """시장 연도마다 그 전 시장의 계약으로 학습해 그 해 계약의 적정가를 매긴다.

    돌려주는 값은 (계약별 판정, 연도별 성적표)다.
    - 판정: fair_baseline, fair_linear(적정 총액), fair_low와 fair_high(80% 구간), fair_inner_low와 fair_inner_high(50% 구간),
      market_linear(시장 예상 총액),
      term_expected, term_prob, total_expected(연수를 모르는 채로 예측한 연수와 그 확률, 총액), total_low와 total_high(그 총액의 80% 범위),
      overpay(실제 총액 / 선형 적정가 - 1), verdict(오버페이, 다소 비쌈, 적정, 다소 쌈, 염가),
      comparables(앞선 시장의 유사 계약)
    - 성적표: 계약 수, WAR 단가, 세 모델의 MAPE, 거품 지수(overpay의 중앙값), 80% 구간과 50% 구간 안에 든 계약의 비율,
      예상 연수가 맞은 비율(5년 이상은 한 갈래로 센다), 계약 전 예상 총액의 MAPE,
      band_calibrated(구간을 앞선 시장의 예측 오차로 잡았는지. 아니면 학습 잔차로 잡아 실제보다 좁다)
    학습할 계약이 min_train건보다 적은 연도는 건너뛴다.
    """
    usable = _signed(features)
    levels = market_levels(usable) if len(usable) else None  # 판정을 설명하는 데만 쓰므로 그 해 계약까지 넣어 구한다
    verdicts, report, errors, presign = [], [], [], []
    for year in sorted(usable.fa_year.unique()):
        train, test = usable[usable.fa_year < year], usable[usable.fa_year == year].copy()
        if len(train) < min_train:
            continue
        price = fit_baseline(train)
        test["fair_baseline"] = predict_baseline(price, test)
        coefficients = fit_linear(train)
        test["fair_linear"] = predict_linear(coefficients, test)
        calibrated = len(errors) >= CALIBRATION_MARKETS
        low, high = calibrated_band(errors, coefficients, train, test.fair_linear)
        inner_low, inner_high = calibrated_band(errors, coefficients, train, test.fair_linear, INNER_BAND)
        errors.append(_errors(test))
        test["fair_low"], test["fair_high"] = low * test.fair_linear, high * test.fair_linear
        test["fair_inner_low"], test["fair_inner_high"] = inner_low * test.fair_linear, inner_high * test.fair_linear
        market = fit_linear(train, market=True)
        test["market_linear"] = predict_linear(market, test)
        test[["term_expected", "term_prob", "total_expected"]] = expected_contract(fit_term(train), market, test)
        test["total_low"], test["total_high"] = presign_band(presign, test.total_expected)
        presign.append(_presign_errors(test))
        test["overpay"] = test.total / test.fair_linear - 1
        test["verdict"] = np.select(
            [test.total > test.fair_high, test.total < test.fair_low, test.total > test.fair_inner_high, test.total < test.fair_inner_low],
            ["오버페이", "염가", "다소 비쌈", "다소 쌈"], "적정",
        )
        test["comparables"] = comparables(train, test, levels=levels)
        verdicts.append(test)
        report.append({
            "fa_year": year,
            "contracts": len(test),
            "price_per_war": price,
            "mape_baseline": ((test.fair_baseline - test.total).abs() / test.total).mean(),
            "mape_linear": ((test.fair_linear - test.total).abs() / test.total).mean(),
            "mape_market": ((test.market_linear - test.total).abs() / test.total).mean(),
            "bubble_index": test.overpay.median(),
            "in_band": test.total.between(test.fair_low, test.fair_high).mean(),
            "in_inner": test.total.between(test.fair_inner_low, test.fair_inner_high).mean(),
            "hit_term": (test.term_expected.clip(upper=TERM_CLASSES[-1]) == test.term.round().clip(upper=TERM_CLASSES[-1])).mean(),
            "mape_presign": ((test.total_expected - test.total).abs() / test.total).mean(),
            "in_presign_band": test.total.between(test.total_low, test.total_high).mean() if calibrated else np.nan,
            "band_calibrated": calibrated,
        })
    columns = [
        "fa_year", "contracts", "price_per_war", "mape_baseline", "mape_linear", "mape_market", "bubble_index", "in_band",
        "in_inner", "hit_term", "mape_presign", "in_presign_band", "band_calibrated",
    ]
    extra = [
        "fair_baseline", "fair_linear", "fair_low", "fair_high", "fair_inner_low", "fair_inner_high", "market_linear", "term_expected", "term_prob", "total_expected",
        "total_low", "total_high", "overpay", "verdict", "comparables",
    ]
    verdicts = pd.concat(verdicts) if verdicts else usable.iloc[:0].reindex(columns=[*usable.columns, *extra])
    return verdicts, pd.DataFrame(report, columns=columns)


def realized_seasons(verdicts: pd.DataFrame, batters: pd.DataFrame, pitchers: pd.DataFrame, *,
                     contracts=None, last_season=None, absences=None, terms=None) -> pd.DataFrame:
    """사후평가용 선수·시즌 원장. 계약 당시 판정에는 사후 정보가 들어가지 않는다.

    다음 체결 계약이 시작되면 기존 계약은 끝난다. 확인된 기간·총액이 있으면
    그 기간에 균등 배분하고, 없으면 발표 총액을 원래 발표 연수로 나눈다.
    미수집과 계산 불가는 비용과 WAR을 모두 보류한다.
    """
    key = ["player_id", "season"]
    columns = ["fa_year", *key, "verdict", "status", "cost_basis", "cost", "war"]
    for frame in (batters, pitchers):
        if frame.duplicated(key).any():
            raise ValueError("선수·시즌 기록이 같은 표에서 중복됐다")
    values = pd.concat([frame[key + ["war"]] for frame in (batters, pitchers)], ignore_index=True)
    last = values.season.max() if last_season is None else last_season
    if pd.isna(last) or verdicts.empty:
        return pd.DataFrame(columns=columns)
    # 투타 겸업 시 한쪽 WAR이 빠져도 합계가 완전해 보이지 않도록 한다.
    grouped = values.groupby(key).war
    war = grouped.sum().where(grouped.count() == grouped.size()).to_dict()
    absent = set()
    overrides = {}
    for frame in (absences, terms):
        if frame is not None and frame.evidence.astype("string").fillna("").str.strip().eq("").any():
            raise ValueError("사후평가 보완 자료에 확인 근거가 없다")
    if absences is not None:
        absent = set(zip(absences.player_id, absences.season))
        if len(absent) != len(absences) or absent.intersection(war):
            raise ValueError("무출전 확인이 중복되거나 시즌 기록과 충돌한다")
    if terms is not None:
        overrides = {(r.player_id, r.fa_year): (r.effective_years, r.effective_total) for r in terms.itertuples()}
        if len(overrides) != len(terms):
            raise ValueError("사후평가 계약 조건이 중복됐다")

    signed = verdicts if contracts is None else contracts[contracts.result.isin(["잔류", "이적", "사인앤트레이드"])]
    keys = ["player_id", "fa_year"]
    if signed.duplicated(keys).any() or verdicts.duplicated(keys).any():
        raise ValueError("같은 시장에서 선수의 계약이 중복됐다")
    markets = pd.concat([signed[keys], verdicts[keys]]).drop_duplicates().sort_values(keys)
    markets["next_year"] = markets.groupby("player_id").fa_year.shift(-1)
    rows = []
    for c in verdicts.merge(markets, on=keys, validate="1:1").itertuples():
        deal = (c.player_id, c.fa_year)
        years, total = overrides.get(deal, (c.term, c.total))
        if not (0 < years <= c.term and float(years).is_integer() and 0 < total <= c.total and np.isfinite(total)):
            raise ValueError(f"{deal} 사후평가 기간 또는 금액이 잘못됐다")
        stop = min(c.fa_year + int(years), int(last) + 1)
        if pd.notna(c.next_year):
            stop = min(stop, int(c.next_year))
        for season in range(c.fa_year, stop):
            player_season = (c.player_id, season)
            earned = war.get(player_season, np.nan)
            if player_season in absent:
                status, earned = "무출전 확인", 0.0
            elif np.isfinite(earned):
                status = "기록 있음"
            else:
                status = "계산 불가" if player_season in war else "미수집"
                earned = np.nan
            basis = "확인 기간" if deal in overrides else "발표 기간"
            if deal not in overrides and season >= c.fa_year + getattr(c, "years", c.term):
                basis = "옵션 기간 추정"
            cost = total / years if pd.notna(earned) else np.nan
            rows.append((c.fa_year, c.player_id, season, c.verdict, status, basis, cost, earned))
    return pd.DataFrame(rows, columns=columns)


def summarize_realized(seasons: pd.DataFrame) -> pd.DataFrame:
    """비용과 WAR에 같은 시즌만 포함한다. 양의 WAR이 없으면 단가를 표시하지 않는다."""
    columns = ["verdict", "contracts", "seasons", "cost", "war", "cost_per_war", "war_per_season", "absent", "pending"]
    if seasons.empty:
        return pd.DataFrame(columns=columns)
    included = seasons[seasons.war.notna()]
    out = seasons.assign(absent=seasons.status.eq("무출전 확인"), pending=seasons.war.isna()).groupby("verdict").agg(
        seasons=("war", "count"), absent=("absent", "sum"), pending=("pending", "sum"))
    out["contracts"] = included.drop_duplicates(["player_id", "fa_year"]).groupby("verdict").size().reindex(out.index, fill_value=0)
    out[["cost", "war"]] = included.groupby("verdict")[["cost", "war"]].sum()
    out["cost_per_war"] = out.cost / out.war.where(out.war > 0)
    out["war_per_season"] = out.war / out.seasons.where(out.seasons > 0)
    return out.reindex([v for v in VERDICTS if v in out.index]).reset_index()[columns]


def realized_value(verdicts: pd.DataFrame, batters: pd.DataFrame, pitchers: pd.DataFrame, **kwargs) -> pd.DataFrame:
    """계약 판정별 사후평가. 선택 인자는 realized_seasons와 같다."""
    return summarize_realized(realized_seasons(verdicts, batters, pitchers, **kwargs))
