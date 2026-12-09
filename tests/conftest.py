import pandas as pd
import pytest

from yaio.data import COLUMNS

# 구단 하나의 한 시즌 합계. KBO 한 시즌과 비슷한 크기의 가짜 값이다.
TEAM_LINE = dict(
    g=144, w=72, l=70, d=2, rs=720, ra=720, pa=5585, ab=4900, h=1330, doubles=240, triples=20, hr=140,
    sb=100, cs=40, bb=520, ibb=20, hbp=70, so=1050, sh=50, sf=45,
    ip=1285.0, p_h=1330, p_hr=140, p_bb=520, p_hbp=70, p_so=1050, er=660,
)


def make_team_seasons(seasons, teams=("가", "나")) -> pd.DataFrame:
    rows = [dict(season=season, team=team, **TEAM_LINE) for season in seasons for team in teams]
    return pd.DataFrame(rows, columns=COLUMNS["team_seasons"])


@pytest.fixture
def team_seasons():
    return make_team_seasons([2024, 2025, 2026])


def batter_rows(league, player_id, seasons, pa=600, ratio=1.2):
    """리그 평균보다 wOBA가 ratio배인 타자의 batter_values 결과를 흉내 낸다."""
    rows = pd.DataFrame(dict(season=seasons, player_id=player_id, pa=pa, g=pa / 4, pos="CF", sb_runs=1.5))
    rows = rows.join(league, on="season")
    return rows.assign(woba=ratio * rows.lg_woba)


def pitcher_rows(league, player_id, seasons, ip=180.0, g=30, gs=30, ratio=0.8):
    """리그 평균보다 FIP가 ratio배인 투수의 pitcher_values 결과를 흉내 낸다."""
    rows = pd.DataFrame(dict(season=seasons, player_id=player_id, ip=ip, g=g, gs=gs)).join(league, on="season")
    return rows.assign(fipr9=ratio * rows.lg_ra9)


def write_csv(folder, name, rows):
    """rows(dict 목록)를 템플릿 컬럼 순서로 저장한다. 없는 컬럼은 빈칸이다."""
    df = pd.DataFrame(rows, columns=COLUMNS[name])
    df.to_csv(folder / f"{name}.csv", index=False, encoding="utf-8-sig")
