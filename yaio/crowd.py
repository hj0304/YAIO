"""팬 예측(군중 예측). 팬들이 계약 전에 적어 낸 연수와 총액을 모아 중앙값으로 본다.

경쟁 구단의 수나 예우처럼 기록에 없는 사정은 모델이 보지 못한다. 팬들은 그런 소식을 보고 예측하므로,
모델과 견주어 어느 쪽이 실제 계약에 가까웠는지 성적표로 남긴다. 평균은 터무니없는 값 하나에 끌려가서 중앙값을 쓴다.
"""

import pandas as pd

MIN_VOTES = 3  # 팬 예상을 내는 데 필요한 예측 수


def consensus(crowd: pd.DataFrame, min_votes: int = MIN_VOTES) -> pd.DataFrame:
    """선수마다 팬 예측의 수(votes)와 연수·총액의 중앙값(crowd_years, crowd_total).

    같은 사람이 같은 선수를 여러 번 예측했으면 마지막 것만 센다. submitted_at이 가장 늦은 것이고, 같은 날이면 파일에서 아래에 있는 것이다.
    예측이 min_votes보다 적은 선수는 뺀다.
    """
    columns = ["fa_year", "player_id", "votes", "crowd_years", "crowd_total"]
    usable = crowd.dropna(subset=["years", "total"])
    latest = usable.sort_values("submitted_at", kind="stable", na_position="first").drop_duplicates(["fa_year", "player_id", "user"], keep="last")
    out = latest.groupby(["fa_year", "player_id"]).agg(
        votes=("user", "size"), crowd_years=("years", "median"), crowd_total=("total", "median"),
    ).reset_index()
    return out[out.votes >= min_votes].reset_index(drop=True).reindex(columns=columns)


def scorecard(crowd: pd.DataFrame, verdicts: pd.DataFrame) -> pd.DataFrame:
    """시장마다 팬 예상과 모델의 계약 전 예상 총액(total_expected)을 실제 총액에 견준 MAPE.

    팬 예상이 있는 계약만 센다. 둘 다 연수를 모르는 채로 낸 값이다.
    """
    columns = ["fa_year", "contracts", "mape_crowd", "mape_model", "hit_term_crowd"]
    both = verdicts.merge(crowd, on=["fa_year", "player_id"])
    if both.empty:
        return pd.DataFrame(columns=columns)
    both = both.assign(
        crowd_error=(both.crowd_total - both.total).abs() / both.total,
        model_error=(both.total_expected - both.total).abs() / both.total,
        crowd_hit=both.crowd_years.round() == both.term.round(),
    )
    out = both.groupby("fa_year").agg(
        contracts=("player_id", "size"), mape_crowd=("crowd_error", "mean"), mape_model=("model_error", "mean"),
        hit_term_crowd=("crowd_hit", "mean"),
    )
    return out.reset_index()[columns]
