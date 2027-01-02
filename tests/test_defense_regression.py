import pandas as pd
import pytest

from experiments.defense_regression import estimate


def sample(ip):
    return pd.DataFrame(
        {
            "season": [2021, 2022, 2023, 2024],
            "ip_match": True,
            "outs": ip * 3,
            "field": [10, 10, 10, -1000],
            "pos": "SS",
        }
    )


def test_regression_uses_prior_seasons_only():
    s = sample(1000)
    result = estimate(s, 2024)
    assert result == estimate(s.iloc[:3], 2024)
    assert result["K2400"] == pytest.approx(5)
    assert result["effective_ip"] == pytest.approx(2400)
    assert result["raw"] == pytest.approx(10)
    assert result["K4800"] < result["K2400"] < result["K1200"]


def test_small_sample_shrinks_more_and_bad_previous_record_is_rejected():
    s = sample(300)
    assert estimate(s, 2024)["K2400"] == pytest.approx(10 * 720 / 3120)
    s.loc[2, "ip_match"] = False
    assert estimate(s, 2024) is None
    assert estimate(sample(99), 2024) is None
    assert estimate(s.iloc[:2], 2024) is None


def test_earlier_mismatch_is_not_scored_as_zero():
    s = sample(400)
    s.loc[1, "ip_match"] = False
    result = estimate(s, 2024)
    assert result["effective_ip"] == pytest.approx(640)
    assert result["expected_ip"] == pytest.approx(400)
    assert result["raw"] == pytest.approx(10)
