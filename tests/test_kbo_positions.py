import pandas as pd
import pytest

from experiments.kbo_lineups import parse
from experiments.kbo_positions import classify, reconcile


def test_majority_requires_agreement_and_no_dh_inference():
    rows = pd.DataFrame(
        [["1B", 60, 68, 1357], ["LF", 56, 75, 1556]],
        columns=["position", "GS", "G", "outs"],
    )
    assert classify(rows, 117)[1] == ""
    assert classify(rows.iloc[:0], 117)[1] == ""
    assert classify(rows.iloc[:1], 120)[1] == ""
    assert classify(rows.iloc[:1], 117)[1] == "1B"
    with pytest.raises(ValueError):
        classify(rows, 100)


def test_duplicate_across_pages_reconciled_only_with_evidence():
    a = pd.DataFrame(
        [["2012", "42", "좌익수", "1", 1, 1], ["2012", "42", "좌익수", "1", 2, 1]],
        columns=["season", "pid", "POS", "IP", "page", "순위"],
    )
    with pytest.raises(ValueError):
        reconcile(a, a)
    assert len(reconcile(a, a.iloc[:1].assign(POS="우익수"))) == 2
    with pytest.raises(ValueError):
        reconcile(a, a.assign(IP="2"))


def test_box_start_and_substitutes():
    lineup = [
        (str(i), role, "테스트") for i, role in enumerate("중유지좌우一三二포", 1)
    ]
    events = list(parse(lineup + [("3", "타지", "대타"), ("3", "주", "대주자")]))
    assert events[2][2:] == ("DH", True)
    assert events[-2][2:] == ("PH", False)
    assert events[-1][2:] == ("PR", False)


def test_dh_and_unconfirmed_roles():
    from types import SimpleNamespace

    from experiments.kbo_lineups import decide

    record = SimpleNamespace(g="110", proposed="", box_majority="DH", matched=True)
    assert decide(record)[0] == "DH"
    record.proposed = "1B"
    assert decide(record)[0] == ""
    record.box_majority = "1B"
    record.matched = False
    assert decide(record)[0] == ""


def test_historical_club_names():
    from experiments.kbo_lineups import club

    assert club("2009", "키움") == "히어로즈"
    assert club("2020", "SK") == "SK"
    assert club("2021", "SK") == "SSG"
