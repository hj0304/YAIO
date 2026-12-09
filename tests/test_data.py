import math

import pytest

from conftest import write_csv
from yaio.data import load, parse_ip


@pytest.mark.parametrize(
    "text, innings",
    [("123", 123), ("123.0", 123), ("123.1", 123 + 1 / 3), ("123.2", 123 + 2 / 3), ("123 1/3", 123 + 1 / 3),
     ("0 2/3", 2 / 3), ("2/3", 2 / 3)],
)
def test_parse_ip(text, innings):
    assert parse_ip(text) == pytest.approx(innings)


@pytest.mark.parametrize("text", ["123.3", "123.33", "abc", "12 3/4", ""])
def test_parse_ip_rejects_other_notations(text):
    with pytest.raises(ValueError):
        parse_ip(text)


def test_load_converts_numbers_blanks_and_innings(tmp_path):
    write_csv(tmp_path, "pitching_seasons", [
        dict(season=2026, player_id="홍길동_19900101", team="가", g=30, gs=30, ip="180 1/3", so=150),
        dict(season=2025, player_id="홍길동_19900101", team="가", g=5),
    ])
    df = load("pitching_seasons", tmp_path)
    assert df.player_id[0] == "홍길동_19900101"
    assert df.ip[0] == pytest.approx(180 + 1 / 3)
    assert df.so[0] == 150
    assert math.isnan(df.ip[1]) and math.isnan(df.so[1])
