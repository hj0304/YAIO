"""저장된 공식 대조표를 기준으로 시즌 CSV의 누락, 추가 및 값 변동을 검사한다."""

from pathlib import Path

import pandas as pd

from .data import COLUMNS, RAW_DIR, parse_ip, read_raw

KEY = ["table", "season", "id", "field"]
TABLES = ("team", "batting", "pitching")


def numeric_fields(folder):
    for table in TABLES:
        name = table + "_seasons"
        frame = read_raw(name, folder)
        identifier = "team" if table == "team" else "player_id"
        fields = [
            c for c in COLUMNS[name] if c not in {"season", "team", "player_id", "pos"}
        ]
        values = frame.melt(
            id_vars=["season", identifier],
            value_vars=fields,
            var_name="field",
            value_name="actual",
        )
        yield values.rename(columns={identifier: "id"}).assign(table=table)


def _outs(value):
    try:
        return round(3 * parse_ip(value))
    except ValueError:
        return None


def compare(actual, reference):
    """비교 대상은 양쪽 키의 합집합이다. 미확인 값과 빈칸은 일치로 세지 않는다."""
    ref = reference.loc[reference.field != "pos", KEY + ["official", "source"]]
    result = actual.merge(
        ref, how="outer", on=KEY, validate="one_to_one", indicator=True
    )
    result = result.drop(columns="_merge").fillna("")
    same = result.actual.eq(result.official)
    ip = result.field.eq("ip")
    outs = result.loc[ip, "actual"].map(_outs)
    same.loc[ip] = outs.notna() & outs.eq(result.loc[ip, "official"].map(_outs))
    result["match"] = same & result.official.ne("") & result.source.str.strip().ne("")
    return result


def audit(folder=RAW_DIR):
    folder = Path(folder)
    review = folder / "official_review"
    reference = read_raw("ledger", review)
    actual = pd.concat(numeric_fields(folder), ignore_index=True)
    result = compare(actual, reference)
    result.to_csv(review / "comparison.csv", index=False, encoding="utf-8-sig")
    return result


if __name__ == "__main__":
    result = audit()
    print(result.groupby("table").match.agg(["sum", "size"]))
    failed = result.loc[~result.match]
    if not failed.empty:
        print(failed.head(10).to_string(index=False))
        raise SystemExit(1)
