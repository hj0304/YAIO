"""자체 WAR 근사치를 공개된 WAR과 견준다. 기획서가 가치 지표의 평가로 정한 "공개된 WAR 순위와의 상관"이다.

    python experiments/war_reference.py 타격.csv 투구.csv

기준은 선수별 시즌 기록 파일(1982~2025, 스탯티즈 형식 컬럼)의 WAR 칸이다. 사용자가 갖고 있던 파일이고 출처는 확인하지 못했다.
그 WAR은 모델에 넣지 않는다. 우리 계산이 얼마나 비슷한 순서를 내는지 보는 데만 쓰고, 값은 저장소에 올리지 않는다.
이 파일의 타석·이닝 같은 기본 기록으로 우리 자료의 빈칸을 채운 적이 있어서(data/raw/player_file_import) 입력은 대부분 같다.
그래서 이 비교가 보는 것은 입력이 아니라 계산식의 차이다.

결과(2008~2025 시즌, 우리 자료에 있는 선수. 순위 상관은 스피어먼):
- 타자 1,522시즌 0.93, 300타석 이상 920시즌 0.91. 시즌별로는 0.80~0.94.
- 투수 1,028시즌 0.79, 50이닝 이상 618시즌 0.78. 시즌별로는 0.53~0.90으로 들쭉날쭉하다.
  우리 값은 FIP(삼진, 볼넷, 홈런)로 만들고, 기준 파일에는 실점 기준 칸(rRA9)이 있어 실점으로 만든 값으로 보인다. 같은 것을 재지 않는다.
- 우리 값이 평균 0.4~0.7 작다. 순서는 비슷하고 눈금이 다르다. 적정가 모델은 우리 WAR 1당 단가를 따로 학습하므로 눈금 차이는 값에 흡수된다.
- 타자의 차이는 지명타자(-1.0)와 우익수·유격수(-0.8)에서 크고 3루수(-0.2)와 포수(-0.3)에서 작다. 우리 값에는 수비 기록이 없고 포지션 보정만 있다.
"""
import sys
from pathlib import Path

import pandas as pd

from yaio.data import load
from yaio.league import league_constants
from yaio.pipeline import OUTPUT_DIR
from yaio.value import batter_values, pitcher_values

REGULAR = {"타자": ("pa", 300, "300타석 이상"), "투수": ("ip", 50, "50이닝 이상")}


def reference(path, column: str = "WAR") -> pd.Series:
    """(시즌, 선수)마다 기준 지표(WAR 또는 oWAR). 한 시즌에 두 구단에서 뛴 선수는 더한다."""
    df = pd.read_csv(path)
    if column not in df.columns:
        return pd.Series(dtype=float, name="ref_war")
    date = df.Birthdate.str.extract(r"(\d+)년 (\d+)월 (\d+)일").astype(float)
    player_id = df.Name + "_" + (date[0] * 10000 + date[1] * 100 + date[2]).astype("Int64").astype(str)
    return df[column].groupby([df.Year.rename("season"), player_id.rename("player_id")]).sum().rename("ref_war")


def compare(kind: str, values: pd.DataFrame, ref: pd.Series, metric_key: str | None = None) -> list[dict]:
    both = values.join(ref, on=["season", "player_id"]).dropna(subset=["war", "ref_war"])
    size, floor, label = REGULAR[metric_key or kind]
    rows = []
    for sample, part in (("전체", both), (label, both[both[size] >= floor])):
        diff = part.war - part.ref_war
        by_season = part.groupby("season").filter(lambda g: len(g) >= 15).groupby("season")[["war", "ref_war"]].corr(method="spearman").xs("war", level=1).ref_war
        rows.append({"kind": kind, "sample": sample, "seasons": f"{int(part.season.min())}~{int(part.season.max())}", "rows": len(part),
                     "spearman": part.war.corr(part.ref_war, method="spearman"), "pearson": part.war.corr(part.ref_war),
                     "spearman_min": by_season.min(), "spearman_max": by_season.max(), "mean_diff": diff.mean(), "mae": diff.abs().mean()})
    return rows


def main():
    batting_path, pitching_path = sys.argv[1:3]
    league = league_constants(load("team_seasons"))
    batters, pitchers = batter_values(load("batting_seasons"), league), pitcher_values(load("pitching_seasons"), league)
    rows = []
    ref_owar = reference(batting_path, "oWAR")
    if len(ref_owar):
        rows += compare("타자(공개 oWAR 비교)", batters, ref_owar, metric_key="타자")
    rows += compare("타자", batters, reference(batting_path, "WAR"))
    rows += compare("투수", pitchers, reference(pitching_path, "WAR"))
    report = pd.DataFrame(rows)
    print(report.round(3).to_string(index=False))
    regular = batters.join(reference(batting_path), on=["season", "player_id"]).dropna(subset=["war", "ref_war"]).query("pa >= 300")
    print("\n타자 포지션별 평균 차이(우리 − 기준, 300타석 이상)")
    print((regular.war - regular.ref_war).groupby(regular.pos.fillna("")).agg(["mean", "count"]).round(2).to_string())
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report.to_csv(Path(OUTPUT_DIR) / "war_reference_report.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
