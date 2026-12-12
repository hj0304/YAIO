import pandas as pd
import pytest

from conftest import write_csv
from yaio.crowd import consensus, scorecard
from yaio.data import load
from yaio.validate import validate


def votes(rows):
    return pd.DataFrame(rows, columns=["fa_year", "player_id", "user", "years", "total", "submitted_at"])


def test_consensus_takes_the_median_of_each_fans_latest_vote():
    crowd = votes([
        (2027, "가", "a", 4, 100.0, "2026-11-20"),
        (2027, "가", "a", 2, 10.0, "2026-11-01"),  # a가 먼저 낸 예측은 버린다
        (2027, "가", "b", 4, 80.0, "2026-11-02"),
        (2027, "가", "c", 3, 900.0, "2026-11-03"),  # 터무니없는 값 하나는 중앙값을 끌고 가지 못한다
        (2027, "나", "a", 1, 5.0, "2026-11-02"),
        (2027, "나", "b", 1, 6.0, "2026-11-02"),
    ])
    out = consensus(crowd)
    assert out.player_id.tolist() == ["가"]  # 나는 예측이 두 명뿐이다
    assert out.iloc[0][["votes", "crowd_years", "crowd_total"]].tolist() == [3, 4, 100.0]


def test_scorecard_compares_fans_and_model_on_the_same_contracts():
    crowd = pd.DataFrame(dict(fa_year=[2027, 2027], player_id=["가", "나"], votes=[3, 5], crowd_years=[4.0, 2.0],
                              crowd_total=[90.0, 20.0]))
    verdicts = pd.DataFrame(dict(fa_year=[2027, 2027, 2027], player_id=["가", "나", "다"], term=[4.0, 3.0, 2.0],
                                 total=[100.0, 20.0, 5.0], total_expected=[50.0, 30.0, 5.0]))
    row = scorecard(crowd, verdicts).iloc[0]
    assert row.contracts == 2
    assert row.mape_crowd == pytest.approx((0.1 + 0.0) / 2) and row.mape_model == pytest.approx((0.5 + 0.5) / 2)
    assert row.hit_term_crowd == 0.5
    assert scorecard(crowd.iloc[:0], verdicts).empty


def test_fan_file_is_optional_and_checked_when_present(tmp_path):
    assert load("crowd_predictions", tmp_path).empty
    assert not [issue for issue in validate(tmp_path) if issue.table == "crowd_predictions"]
    write_csv(tmp_path, "crowd_predictions", [
        dict(fa_year=2027, player_id="", user="a", years=0, total=-1, submitted_at="11월"),
        dict(fa_year=2027, player_id="", user="a", years=4, total=80, submitted_at="2026-11-02"),
    ])
    found = [issue.message for issue in validate(tmp_path) if issue.table == "crowd_predictions"]
    for start in ["years가 1보다 작다", "total이 0 이하다", "submitted_at: YYYY-MM-DD 날짜가 아니다", "player_id: 값이 비어 있다",
                  "같은 사람이 같은 선수를 여러 번"]:
        assert any(message.startswith(start) for message in found), start
