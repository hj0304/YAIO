"""선수 및 구단별 타석을 경기에서 대조한 방해 출루 수로 검산한다."""

from pathlib import Path

import pandas as pd

PARTS = ["ab", "bb", "hbp", "sh", "sf"]
KEYS = {"batting_seasons": "player_id", "team_seasons": "team"}


def attach_interference(frame, table, folder):
    path = Path(folder) / "pa_interference.csv"
    if not path.exists():
        return frame
    ref = pd.read_csv(path, dtype=str, keep_default_na=False)
    if (
        list(ref.columns) != ["table", "season", "id", "interference"]
        or not ref.table.isin(KEYS).all()
    ):
        raise ValueError("방해 출루 대조표 형식 오류")
    if (
        ref.duplicated(["table", "season", "id"]).any()
        or ref.id.str.strip().eq("").any()
    ):
        raise ValueError("방해 출루 대조표 키 중복 또는 누락")
    for field in ["season", "interference"]:
        if not ref[field].str.fullmatch("[0-9]+").all():
            raise ValueError(f"방해 출루 {field} 값은 0 이상의 정수여야 한다")
        ref[field] = pd.to_numeric(ref[field])
    key = KEYS[table]
    counts = ref[ref.table == table].rename(columns={"id": key})
    result = frame.join(
        counts.set_index(["season", key]).interference,
        on=["season", key],
        validate="many_to_one",
    )
    if result.interference.isna().any():
        raise ValueError(
            f"{table} 방해 출루 대조표 누락. 새 시즌의 경기 기록을 대조해야 한다"
        )
    return result


def plate_totals(frame):
    """고의4구는 bb에 이미 포함된다. 항목이 비면 검산 결과도 미상이다."""
    return frame[PARTS].sum(axis=1, min_count=len(PARTS)) + frame.get("interference", 0)
