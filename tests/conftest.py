import pandas as pd
import pytest

from yaio.data import COLUMNS
from yaio.value import add_batter_war, batter_values, pitcher_values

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
    """리그 평균 타자의 볼넷, 홈런, 인플레이 타율에 ratio를 곱한 타자의 batter_values 결과. 도루 득점은 1.5로 둔다."""
    lg = league.loc[seasons].reset_index(drop=True)
    free = ratio * lg.lg_bb * pa
    hbp, ibb, sf, sh = free * lg.lg_hbp_share, lg.lg_ibb * pa, lg.lg_sf * pa, lg.lg_sh * pa
    ab = pa - free - ibb - sf - sh
    so, hr = lg.lg_so * pa, ratio * lg.lg_hr * pa
    hits_in_play = ratio * lg.lg_babip * (ab - so - hr + sf)
    extra = lg.lg_xb * hits_in_play
    triples = extra * lg.lg_triple_share
    rows = pd.DataFrame(dict(
        season=seasons, player_id=player_id, pos="CF", g=pa / 4, pa=float(pa), ab=ab, h=hits_in_play + hr,
        doubles=extra - triples, triples=triples, hr=hr, bb=free - hbp + ibb, ibb=ibb, hbp=hbp, so=so, sh=sh, sf=sf, sb=0.0, cs=0.0,
    ))
    return add_batter_war(batter_values(rows, league).assign(sb_runs=1.5))


def pitcher_rows(league, player_id, seasons, ip=180.0, g=30, gs=30, ratio=0.8):
    """리그 평균 투수보다 홈런과 볼넷이 ratio배이고 삼진이 1/ratio배인 투수의 pitcher_values 결과."""
    lg = league.loc[seasons].reset_index(drop=True)
    faced = lg.lg_tbf_ip * ip
    rows = pd.DataFrame(dict(
        season=seasons, player_id=player_id, ip=ip, g=g, gs=gs, tbf=faced,
        hr=ratio * lg.lg_p_hr * faced, bb=ratio * lg.lg_p_bb * faced, hbp=0.0, so=lg.lg_p_so * faced / ratio,
    ))
    return pitcher_values(rows, league)


def write_csv(folder, name, rows):
    """rows(dict 목록)를 템플릿 컬럼 순서로 저장한다. 없는 컬럼은 빈칸이다."""
    df = pd.DataFrame(rows, columns=COLUMNS[name])
    df.to_csv(folder / f"{name}.csv", index=False, encoding="utf-8-sig")


@pytest.fixture(scope="session")
def processed(tmp_path_factory):
    """가짜 리그로 파이프라인을 돌려 저장한 결과 표 폴더. 도구와 서버 테스트가 함께 쓴다."""
    from test_pipeline import write_league
    from yaio import pipeline

    folder = tmp_path_factory.mktemp("data")
    (folder / "raw").mkdir()
    (folder / "processed").mkdir()
    write_league(folder / "raw")
    for name, table in pipeline.run(folder / "raw").items():
        table.to_csv(folder / "processed" / f"{name}.csv", index=False, encoding="utf-8-sig")
    return folder / "processed"
