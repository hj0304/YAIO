import pandas as pd
import pytest

from conftest import TEAM_LINE
from yaio.league import league_constants
from yaio.value import DH_OFFSET, FULL_PA, POSITION_RUNS, batter_values, pitcher_values


@pytest.fixture
def league(team_seasons):
    return league_constants(team_seasons)


def league_line(team_seasons, season=2026):
    """리그 전체 합계를 선수 한 명의 기록처럼 만든다."""
    return team_seasons[team_seasons.season == season].drop(columns="team").sum()


def test_league_woba_equals_on_base_rate(league):
    t = TEAM_LINE
    on_base = t["h"] + t["bb"] - t["ibb"] + t["hbp"]
    assert league.lg_woba[2026] == pytest.approx(on_base / (t["ab"] + t["bb"] - t["ibb"] + t["hbp"] + t["sf"]))


def test_woba_weights_are_ordered(league):
    lg = league.loc[2026]
    assert 0 < lg.w_bb < lg.w_hbp < lg.w_1b < lg.w_2b < lg.w_3b < lg.w_hr
    assert 1.0 < lg.woba_scale < 1.4
    assert lg.run_cs < 0
    assert lg.lg_ra9 == pytest.approx(720 * 9 / 1285)
    assert lg.rpw == pytest.approx(9 * (720 / 1285) * 1.5 + 3)


def test_league_average_batter_is_worth_only_replacement_runs(team_seasons, league):
    line = league_line(team_seasons)
    batting = pd.DataFrame([dict(season=2026, player_id="리그", pos=None, **line[["g", "pa", "ab", "h", "doubles",
                            "triples", "hr", "sb", "cs", "bb", "ibb", "hbp", "sf"]])])
    values = batter_values(batting, league).iloc[0]
    assert values.woba == pytest.approx(league.lg_woba[2026])
    assert values.bat_runs == pytest.approx(0, abs=1e-9)
    assert values.sb_runs == pytest.approx(0, abs=1e-9)
    # 리그 전체 타자 WAR은 2,430경기당 570이다
    assert values.war == pytest.approx(570 * league.lg_games[2026] / 2430)


def test_position_adjustment_is_prorated_by_pa_and_zero_sum_across_nine_positions(team_seasons, league):
    line = league_line(team_seasons)[["ab", "h", "doubles", "triples", "hr", "sb", "cs", "bb", "ibb", "hbp", "sf"]]
    half_pa = FULL_PA / 2
    batting = pd.DataFrame([dict(season=2026, player_id=pos, pos=pos, g=120, pa=half_pa, **line) for pos in POSITION_RUNS])
    values = batter_values(batting, league).set_index("player_id")
    # 9개 타순 포지션이 같은 타석을 소화하면 포지션 보정 총합은 정확히 0이다
    assert values.pos_runs.sum() == pytest.approx(0.0, abs=1e-9)
    assert values.loc["C", "pos_runs"] - values.loc["DH", "pos_runs"] == pytest.approx(15.0)
    assert values.loc["C", "war"] - values.loc["DH", "war"] == pytest.approx(15.0 / league.rpw[2026])
    # 경기 수(120경기)가 많아도 타석(135타석 = 풀타임의 20%)이 적으면 타석 비율만큼만 보정받는다
    backup = batter_values(pd.DataFrame([dict(season=2026, player_id="백업", pos="C", g=120, pa=135.0, **line)]), league).iloc[0]
    assert backup.pos_runs == pytest.approx((12.5 + DH_OFFSET) * 0.2)


def test_better_hitter_has_more_war(team_seasons, league):
    base = dict(season=2026, pos="LF", g=140, pa=600, ab=520, doubles=30, triples=3, sb=10, cs=4, bb=65,
                ibb=3, hbp=8, sf=7)
    batting = pd.DataFrame([dict(player_id="강타자", h=175, hr=30, **base), dict(player_id="약타자", h=125, hr=5, **base)])
    values = batter_values(batting, league)
    assert values.war[0] > 3 > 0.5 > values.war[1]


def test_league_average_pitcher(team_seasons, league):
    line = league_line(team_seasons)
    pitching = pd.DataFrame([dict(season=2026, player_id="리그", g=288, gs=288, ip=line.ip, hr=line.p_hr,
                                  bb=line.p_bb, hbp=line.p_hbp, so=line.p_so)])
    values = pitcher_values(pitching, league).iloc[0]
    assert values.fip == pytest.approx(league.lg_era[2026])
    assert values.fipr9 == pytest.approx(league.lg_ra9[2026])
    assert values.war == pytest.approx(0.12 * line.ip / 9)


def test_pitcher_war_matches_fangraphs_worked_example():
    # FanGraphs "Calculating Pitcher WAR, A Complete Example"의 2016년 Marcus Stroman.
    # 내야 뜬공 7개는 삼진에 더했고 구장 보정은 뺐다. 그 조건으로 손으로 계산한 값이 3.65다.
    league = pd.DataFrame(dict(c_fip=3.34, lg_era=4.23, lg_ra9=4.56), index=[2016])
    pitching = pd.DataFrame([dict(season=2016, g=32, gs=32, ip=204.0, hr=21, bb=54, hbp=4, so=173)])
    values = pitcher_values(pitching, league).iloc[0]
    assert values.fip == pytest.approx(3.835, abs=0.001)
    assert values.war == pytest.approx(3.65, abs=0.01)


def test_reliever_has_lower_replacement_level(league):
    line = dict(season=2026, ip=60.0, hr=5, bb=20, hbp=2, so=60, g=60)
    pitching = pd.DataFrame([dict(gs=0, **line), dict(gs=60, **line)])
    values = pitcher_values(pitching, league)
    assert values.war[1] - values.war[0] == pytest.approx(0.09 * 60 / 9)


def test_pitcher_war_blends_ra9_by_role_and_applies_reliever_leverage(league):
    # 같은 FIP와 이닝이라도 실점 억제(r)와 마무리 세이브(sv)가 있는 필승조가 추격조보다 WAR이 높다
    base = dict(season=2026, ip=60.0, hr=4, bb=15, hbp=1, so=70, g=60, gs=0, r=18)
    pitching = pd.DataFrame([
        dict(player_id="마무리", sv=35, hld=0, **base),
        dict(player_id="추격조", sv=0, hld=0, **base),
    ])
    values = pitcher_values(pitching, league).set_index("player_id")
    assert values.loc["마무리", "war"] > values.loc["추격조", "war"]
    # 선발(gs=g)은 세이브·홀드 유무와 무관하게 레버리지 배수가 1이며 FIP 70% + RA9 30%가 반영된다
    sp_low_r = pitcher_values(pd.DataFrame([dict(season=2026, g=30, gs=30, ip=180.0, hr=15, bb=45, hbp=4, so=160, r=50, sv=0, hld=0)]), league).iloc[0]
    sp_high_r = pitcher_values(pd.DataFrame([dict(season=2026, g=30, gs=30, ip=180.0, hr=15, bb=45, hbp=4, so=160, r=90, sv=0, hld=0)]), league).iloc[0]
    assert sp_low_r.war > sp_high_r.war


def test_season_with_a_blank_team_total_has_no_constants(team_seasons):
    team_seasons.loc[0, "ibb"] = None  # 2024 시즌의 구단 하나
    league = league_constants(team_seasons)
    assert pd.isna(league.lg_woba[2024]) and pd.notna(league.lg_era[2024])
    assert league.loc[[2025, 2026]].notna().all().all()


def test_blank_plate_appearances_are_summed_from_their_parts(league):
    line = dict(season=2026, pos="LF", g=140, ab=520, h=150, doubles=30, triples=3, hr=20, sb=10, cs=4, bb=65,
                ibb=3, hbp=8)
    batting = pd.DataFrame([dict(pa=600, sh=0, sf=7, **line), dict(pa=None, sh=0, sf=7, **line),
                            dict(pa=None, sh=None, sf=None, **line)])
    values = batter_values(batting, league)
    assert values.pa.tolist() == [600, 600, 593]
    assert values.war[1] == pytest.approx(values.war[0])
    assert values.war[2] > 0


def test_blank_starts_are_estimated_from_innings_per_game(league):
    line = dict(season=2026, hr=5, bb=20, hbp=2, so=60)
    pitching = pd.DataFrame([dict(g=30, ip=180.0, gs=None, **line), dict(g=60, ip=60.0, gs=None, **line),
                             dict(g=40, ip=132.0, gs=None, **line), dict(g=30, ip=180.0, gs=20, **line)])
    values = pitcher_values(pitching, league)
    assert values.gs.tolist() == pytest.approx([30, 0, 20, 20])  # 등판당 6이닝, 1이닝, 3.3이닝, 입력한 값
    assert values.war.notna().all()

def test_missing_pa_counts_interference_once_without_changing_woba(league):
    row = dict(season=2026, pos="C", ab=10, h=3, doubles=0, triples=0, hr=1, bb=2,
               ibb=1, hbp=1, sh=1, sf=1, sb=0, cs=0, interference=2)
    values = batter_values(pd.DataFrame([row, dict(row, pa=17), dict(row, interference=0)]), league)
    assert values.pa.tolist() == [17, 17, 15]
    assert values.woba.nunique() == 1
    assert values.war.iloc[0] == values.war.iloc[1]
