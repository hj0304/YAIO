"""가상 스토브리그 시뮬레이터 테스트."""
import pandas as pd
import pytest

from yaio import stove


def test_stove_options_and_simulation_on_fake_league(processed):
    league_dir = processed.parent / "raw"
    opts = stove.options(processed_dir=processed, raw_dir=league_dir)
    assert opts["FA 시장"] == 2027
    assert set(opts["구단"]) == {"가", "나"}
    unsigned = [p for p in opts["선수"] if p["상태"] == "미계약"]
    assert len(unsigned) == 1

    target = unsigned[0]
    other_team = "나" if target["원 소속구단"] == "가" else "가"
    result = stove.simulate(
        [{"player": target["선수"], "new_team": other_team, "years": 3, "total": 40.0}],
        n_sims=1000,
        processed_dir=processed,
        raw_dir=league_dir,
    )
    assert len(result["계약 평가"]) == 1
    deal = result["계약 평가"][0]
    assert deal["선수"] == target["선수"]
    assert deal["판정"] in {"염가", "다소 쌈", "적정", "다소 비쌈", "오버페이"}
    assert "→" in deal["이동"]
    assert len(result["순위 변화"]) == 2
    with pytest.raises(ValueError):
        stove.simulate([], processed_dir=processed, raw_dir=league_dir)


def test_compensation_terms_cover_stay_a_b_c_and_veteran():
    base = pd.Series({"fa_year": 2027, "prev_team": "한화", "prev_salary": 5.0, "age": 31.0,
                      "fa_grade": "A", "fa_type": "신규", "note": ""})
    assert stove.compensation_terms(base, "한화")["protected"] is None
    a_term = stove.compensation_terms(base, "LG")
    assert a_term["protected"] == 20 and a_term["cash_with_pick"] == 10.0 and a_term["cash_only"] == 15.0

    b_term = stove.compensation_terms(base.assign if False else pd.Series({**base, "fa_grade": "B"}), "LG")
    assert b_term["protected"] == 25 and b_term["cash_with_pick"] == 5.0 and b_term["cash_only"] == 10.0

    c_term = stove.compensation_terms(pd.Series({**base, "fa_grade": "C"}), "LG")
    assert c_term["protected"] is None and c_term["cash_only"] == 7.5

    vet_term = stove.compensation_terms(pd.Series({**base, "age": 36.0, "fa_grade": "A"}), "LG")
    assert vet_term["protected"] is None and vet_term["cash_only"] == 7.5
