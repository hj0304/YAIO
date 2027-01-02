import pandas as pd
import pytest

from yaio.official import KEY, compare


def test_official_coverage_checks_both_sides_and_sources():
    def row(field, value):
        return ["pitching", "2025", "A", field, value]

    actual = pd.DataFrame(
        [
            row("ip", "1 2/3"),
            row("h", "1"),
            row("g", "2"),
            row("bb", ""),
            row("gs", "1"),
        ],
        columns=KEY + ["actual"],
    )
    reference = pd.DataFrame(
        [
            row("ip", "1.2"),
            row("h", "2"),
            row("so", "0"),
            row("bb", ""),
            row("gs", "1"),
        ],
        columns=KEY + ["official"],
    )
    reference["source"] = ["표", "표", "표", "표", ""]
    result = compare(actual, reference)
    assert len(result) == 6
    assert result.loc[result.match, "field"].tolist() == ["ip"]
    with pytest.raises(pd.errors.MergeError):
        compare(actual, pd.concat([reference, reference]))
