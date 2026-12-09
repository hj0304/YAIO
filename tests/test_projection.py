import pandas as pd
import pytest

from conftest import batter_rows, pitcher_rows
from yaio.league import league_constants
from yaio.projection import age_factor, project_batters, project_pitchers

PLAYERS = pd.DataFrame(dict(
    player_id=["서른", "스물다섯", "서른다섯"],
    birth_date=["1997-03-01", "2002-03-01", "1992-03-01"],
))


@pytest.fixture
def league(team_seasons):
    return league_constants(team_seasons)


def test_age_factor():
    ages = pd.Series([25, 29, 35])
    assert age_factor(ages).tolist() == pytest.approx([1.024, 1.0, 0.982])


def test_batter_projection_follows_marcel(league):
    values = batter_rows(league, "서른", [2024, 2025, 2026])
    p = project_batters(values, PLAYERS, league, 2027).loc["서른"]
    assert p.age == 30
    assert p.pa == pytest.approx(0.5 * 600 + 0.1 * 600 + 200)
    ratio = (5 * 600 * 1.2 + 4 * 600 * 1.2 + 3 * 600 * 1.2 + 1200) / (12 * 600 + 1200) * 0.997
    assert p.woba == pytest.approx(ratio * league.lg_woba[2026])
    assert p.sb_runs == pytest.approx(12 * 1.5 / (12 * 600 + 1200) * 560)
    assert p.g == pytest.approx(560 / 4)
    assert p.pos == "CF"
    assert p.war > 2


def test_small_sample_is_pulled_to_league_average(league):
    values = pd.concat([
        batter_rows(league, "서른", [2024, 2025, 2026]),
        batter_rows(league, "서른다섯", [2026], pa=100),
    ])
    p = project_batters(values, PLAYERS, league, 2027)
    assert league.lg_woba[2026] < p.woba["서른다섯"] < p.woba["서른"]
    assert p.pa["서른다섯"] == pytest.approx(0.5 * 100 + 200)


def test_missing_last_season_counts_as_zero_playing_time(league):
    values = batter_rows(league, "서른", [2024, 2025])
    p = project_batters(values, PLAYERS, league, 2027).loc["서른"]
    assert p.pa == pytest.approx(0.1 * 600 + 200)
    assert p.woba == pytest.approx((7 * 600 * 1.2 + 1200) / (7 * 600 + 1200) * 0.997 * league.lg_woba[2026])


def test_player_whose_last_season_cannot_be_valued_is_not_projected(league):
    values = pd.concat([
        batter_rows(league, "서른", [2024, 2025, 2026]),
        batter_rows(league, "스물다섯", [2024, 2025, 2026]),
        batter_rows(league, "서른다섯", [2024, 2025, 2026]),
    ], ignore_index=True).assign(bb=50.0)
    values.loc[(values.player_id == "서른") & (values.season == 2026), ["bb", "pa", "woba"]] = float("nan")  # 볼넷 칸이 비었다
    # 희생번트 하나뿐인 시즌은 wOBA가 0/0이지만 기록을 모르는 것이 아니다
    values.loc[(values.player_id == "스물다섯") & (values.season == 2026), ["bb", "pa", "woba"]] = [0, 1, float("nan")]
    p = project_batters(values, PLAYERS, league, 2027)
    assert sorted(p.index) == ["서른다섯", "스물다섯"]
    assert p.pa["스물다섯"] == pytest.approx(0.1 * 600 + 200)  # 2026 시즌은 빠지고 2025 시즌이 t2로 들어간다


def test_season_without_league_constants_is_left_out(league):
    values = batter_rows(league, "서른", [2024, 2025, 2026])
    values.loc[values.season == 2025, "woba"] = float("nan")  # 2025 시즌 구단 합계가 아직 없을 때
    p = project_batters(values, PLAYERS, league, 2027).loc["서른"]
    assert p.woba == pytest.approx((8 * 600 * 1.2 + 1200) / (8 * 600 + 1200) * 0.997 * league.lg_woba[2026])


def test_seasons_outside_the_window_are_ignored(league):
    values = batter_rows(league, "서른", [2024, 2025, 2026])
    assert project_batters(values, PLAYERS, league, 2026).loc["서른"].pa == pytest.approx(0.5 * 600 + 0.1 * 600 + 200)


def test_pitcher_projection_follows_marcel(league):
    values = pitcher_rows(league, "스물다섯", [2024, 2025, 2026])
    p = project_pitchers(values, PLAYERS, league, 2027).loc["스물다섯"]
    assert p.ip == pytest.approx(0.5 * 180 + 0.1 * 180 + 60)
    ratio = (6 * 180 * 0.8 + 280) / (6 * 180 + 280) / 1.024
    assert p.fipr9 == pytest.approx(ratio * league.lg_ra9[2026])
    assert p.g == pytest.approx(168 / 6)
    assert p.gs == pytest.approx(p.g)
    assert p.war > 2


def test_reliever_gets_fewer_added_innings(league):
    values = pitcher_rows(league, "서른", [2025, 2026], ip=60.0, g=60, gs=0)
    p = project_pitchers(values, PLAYERS, league, 2027).loc["서른"]
    assert p.ip == pytest.approx(0.5 * 60 + 0.1 * 60 + 25)
    assert p.gs == 0
