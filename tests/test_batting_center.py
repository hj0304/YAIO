import pandas as pd
import pytest
from conftest import batter_rows

from yaio.batting_center import FIELDS, adjustments
from yaio.league import league_constants
from yaio.projection import project_batters
from yaio.value import batter_values


def sample(teams):
    a = teams[FIELDS + ["season"]].copy()
    a["pid"] = teams.team
    # 한 선수에게 희생번트를 몰아주고 OPS 성분이 달라지도록 안타를 재배분한다.
    first = teams.team.eq("가")
    a["h"] += first.map({True: 100, False: -100})
    a["sh"] += first.map({True: 50, False: -50})
    a["pa"] += first.map({True: 50, False: -50})
    return a.assign(pos="C", sb=0)


def test_zero_per_season_and_same_adjustment_for_any_subset(team_seasons):
    a = sample(team_seasons)
    offsets = adjustments(team_seasons, a)
    assert offsets.lt(0).all()
    league = league_constants(team_seasons.join(offsets, on="season"))
    result = batter_values(a, league)
    assert result.groupby("season").bat_runs.sum().abs().max() < 1e-9
    before = batter_values(a, league_constants(team_seasons))
    pd.testing.assert_series_equal(result.woba, before.woba)
    assert result.bat_runs_raw.tolist() == before.bat_runs.tolist()
    part = batter_values(a.iloc[:1], league)
    assert part.bat_runs.iloc[0] == result.bat_runs.iloc[0]
    assert abs(part.bat_runs.iloc[0]) > 1


def test_excluded_pa_has_no_fabricated_woba(team_seasons):
    a = sample(team_seasons)
    sac = dict.fromkeys(FIELDS, 0)
    sac.update(pa=1, sh=1, season=2024, pid="다", pos="DH", sb=0)
    a.loc[a.index[0], ["pa", "sh"]] -= 1
    a = pd.concat([a, pd.DataFrame([sac])], ignore_index=True)
    lg = league_constants(team_seasons.join(adjustments(team_seasons, a), on="season"))
    values = batter_values(a, lg)
    assert pd.isna(values.woba.iloc[-1])
    assert values.bat_runs_raw.iloc[-1] == 0
    assert values.bat_runs.iloc[-1] == pytest.approx(lg.loc[2024, "bat_adjust_per_pa"])
    assert values.groupby("season").bat_runs.sum().abs().max() < 1e-9


def test_incomplete_or_duplicated_reference_rejected(team_seasons):
    a = sample(team_seasons)
    for broken in [a.iloc[1:], pd.concat([a, a.iloc[:1]]), a.assign(ibb=a.ibb + 1)]:
        with pytest.raises(ValueError):
            adjustments(team_seasons, broken)


def test_projection_cannot_use_same_year_adjustment(team_seasons):
    lg = league_constants(team_seasons)
    people = pd.DataFrame({"player_id": ["A"], "birth_date": ["1994-03-01"]})
    a = batter_rows(lg, "A", [2024, 2025])
    lg["bat_adjust_per_pa"] = [0.0002, 0.0001, 99.0]
    forecast = project_batters(a, people, lg, 2026).loc["A"]
    assert forecast.bat_adjust == pytest.approx(0.0001 * forecast.pa)
