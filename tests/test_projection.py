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


def test_league_average_players_project_to_the_league_average(league):
    batters = batter_rows(league, "서른", [2024, 2025, 2026], ratio=1.0)
    assert project_batters(batters, PLAYERS, league, 2027).woba["서른"] == pytest.approx(0.997 * league.lg_woba[2026])
    pitchers = pitcher_rows(league, "서른", [2024, 2025, 2026], ratio=1.0)
    assert project_pitchers(pitchers, PLAYERS, league, 2027).fipr9["서른"] == pytest.approx(league.lg_ra9[2026] / 0.997)


def test_batter_projection_follows_marcel(league):
    values = batter_rows(league, "서른", [2024, 2025, 2026])
    p = project_batters(values, PLAYERS, league, 2027).loc["서른"]
    assert p.age == 30
    assert p.pa == pytest.approx(0.70 * 600 + 0.08 * 600 + 58)
    assert league.lg_woba[2026] < p.woba < values.woba.iloc[-1]  # 리그 평균 쪽으로 당겨진다
    assert p.sb_runs == pytest.approx(12 * 1.5 / (12 * 600 + 1200) * 526)
    assert p.g == pytest.approx(526 / 4)
    assert p.pos == "CF"
    assert p.war > 2


def test_small_sample_is_pulled_to_league_average(league):
    values = pd.concat([
        batter_rows(league, "서른", [2024, 2025, 2026]),
        batter_rows(league, "서른다섯", [2026], pa=100),
    ])
    p = project_batters(values, PLAYERS, league, 2027)
    assert league.lg_woba[2026] < p.woba["서른다섯"] < p.woba["서른"]
    assert p.pa["서른다섯"] == pytest.approx(0.70 * 100 + 58)


def test_missing_last_season_counts_as_zero_playing_time(league):
    values = batter_rows(league, "서른", [2024, 2025])
    p = project_batters(values, PLAYERS, league, 2027).loc["서른"]
    assert p.pa == pytest.approx(0.08 * 600 + 58)
    assert league.lg_woba[2026] < p.woba < project_batters(batter_rows(league, "서른", [2024, 2025, 2026]), PLAYERS, league, 2027).woba["서른"]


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
    assert p.pa["스물다섯"] == pytest.approx(0.08 * 600 + 58)  # 2026 시즌은 빠지고 2025 시즌이 t2로 들어간다


def test_season_without_league_constants_is_left_out(league):
    values = batter_rows(league, "서른", [2024, 2025, 2026])
    values.loc[values.season == 2025, "woba"] = float("nan")  # 2025 시즌 구단 합계가 아직 없을 때
    p = project_batters(values, PLAYERS, league, 2027).loc["서른"]
    without = project_batters(values[values.season != 2025], PLAYERS, league, 2027).loc["서른"]
    assert p.woba == pytest.approx(without.woba)


def test_fourth_season_back_gets_the_smallest_weight(league):
    values = batter_rows(league, "서른", [2024, 2025, 2026])
    oldest = values[values.season == 2024].assign(season=2023)
    oldest[["h", "doubles", "triples", "hr"]] *= 0.5  # 네 시즌 전에는 훨씬 못 쳤다
    recent = project_batters(values, PLAYERS, league, 2027).woba["서른"]
    worst = project_batters(pd.concat([oldest.assign(season=2026), values[values.season < 2026]]), PLAYERS, league, 2027).woba["서른"]
    p = project_batters(pd.concat([oldest, values], ignore_index=True), PLAYERS, league, 2027).loc["서른"]
    assert worst < p.woba < recent  # 같은 부진이라도 오래된 시즌일수록 덜 반영한다


def test_seasons_outside_the_window_are_ignored(league):
    values = batter_rows(league, "서른", [2024, 2025, 2026])
    assert project_batters(values, PLAYERS, league, 2026).loc["서른"].pa == pytest.approx(0.70 * 600 + 0.08 * 600 + 58)


def test_pitcher_projection_follows_marcel(league):
    values = pitcher_rows(league, "스물다섯", [2024, 2025, 2026])
    p = project_pitchers(values, PLAYERS, league, 2027).loc["스물다섯"]
    assert p.ip == pytest.approx(0.5 * 180 + 0.02 * 180 + 19 + 31)
    assert values.fipr9.iloc[-1] < p.fipr9 < league.lg_ra9[2026]  # 리그 평균 쪽으로 당겨진다
    assert p.g == pytest.approx(143.6 / 6)
    assert p.gs == pytest.approx(p.g)
    assert p.war > 2


def test_reliever_gets_fewer_added_innings(league):
    values = pitcher_rows(league, "서른", [2025, 2026], ip=60.0, g=60, gs=0)
    p = project_pitchers(values, PLAYERS, league, 2027).loc["서른"]
    assert p.ip == pytest.approx(0.5 * 60 + 0.02 * 60 + 19)
    assert p.gs == 0
