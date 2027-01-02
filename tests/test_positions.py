import pandas as pd
import pytest
from conftest import batter_rows

from yaio.league import league_constants
from yaio.positions import FIELD, attach_positions, position_values, validate_usage
from yaio.projection import project_batters
from yaio.value import FULL_PA, batter_values


def sample():
    data = pd.DataFrame(
        [
            {
                "pid": "1",
                "player_id": "A",
                "season": 2025,
                "games": 2,
                "C": 27,
                "DH": 1,
            },
            {
                "pid": "2",
                "player_id": "B",
                "season": 2025,
                "games": 2,
                "C": 26,
                "DH": 0,
            },
            {"pid": "3", "player_id": "C", "season": 2025, "games": 2, "DH": 1},
            {"pid": "4", "player_id": "D", "season": 2025, "games": 2, "DH": 0},
        ]
    ).fillna(0)
    for field in FIELD:
        if field != "C":
            data[field] = [0, 0, 26, 27]
    return data


def test_centered_by_season_across_all_positions_and_teams():
    d = sample()
    out = position_values(
        pd.concat([d, d.assign(season=2026, DH=0)], ignore_index=True)
    )
    assert out.loc[0, "pos_mean"] == pytest.approx(-17.5 * 54 / (8 * 53 + 54))
    assert out.loc[4, "pos_mean"] == pytest.approx(0, abs=1e-10)
    assert out.loc[0, "pos_gross"] == pytest.approx((12.5 - 17.5) / 162)
    assert out.groupby("season").role_runs.sum().abs().max() < 1e-9


def test_league_mean_precedes_player_filter(tmp_path):
    d = sample()
    d.to_csv(tmp_path / "position_usage.csv", index=False)
    pd.DataFrame([{"season": 2025, "g": 2, "ip": "17.2"}]).to_csv(
        tmp_path / "team_seasons.csv", index=False
    )
    selected = pd.DataFrame([{"season": 2025, "g": 2, "player_id": "A"}])
    joined = attach_positions(selected, tmp_path)
    assert joined.role_runs.iloc[0] == pytest.approx(
        position_values(d).role_runs.iloc[0]
    )
    assert joined.role_runs.iloc[0] != 0
    with pytest.raises(ValueError):
        attach_positions(selected.assign(g=1), tmp_path)


def test_incomplete_usage_rejected():
    d = sample()
    teams = pd.DataFrame([{"season": 2025, "g": 2, "ip": "17.2"}])
    validate_usage(d, teams)
    for broken in [
        d.assign(DH=0),
        d.assign(C=1),
        d.assign(C=-1),
        d.assign(DH=0.5),
        pd.concat([d, d]),
    ]:
        with pytest.raises(ValueError):
            validate_usage(broken, teams)


def test_no_plate_appearance_still_gets_fielding_credit(team_seasons):
    league = league_constants(team_seasons)
    tiny = pd.DataFrame(
        [
            {
                "season": 2026,
                "player_id": "A",
                "pos": "DH",
                "pa": 0,
                "g": 1,
                "ab": 0,
                "h": 0,
                "doubles": 0,
                "triples": 0,
                "hr": 0,
                "bb": 0,
                "sb": 0,
                "role_runs": 0.02,
            }
        ]
    )
    row = batter_values(tiny, league).iloc[0]
    assert pd.isna(row.woba)
    assert row.war == pytest.approx(0.02 / row.rpw)


def test_projection_uses_only_prior_role_mix(team_seasons):
    league = league_constants(team_seasons)
    players = pd.DataFrame([{"player_id": "A", "birth_date": "1997-01-01"}])
    bat = batter_rows(league, "A", [2024, 2025, 2026])
    bat["pos_weight"] = [0.1, 0.5, 0.9]
    bat["role_runs"] = [1, -4, 100]
    p = project_batters(bat, players, league, 2026).loc["A"]
    assert p.pos_runs == pytest.approx((4 - 20) / (0.4 + 2.5) * p.pa / FULL_PA)
    zero = project_batters(
        bat.assign(pos_weight=0, role_runs=0), players, league, 2026
    ).loc["A"]
    assert zero.pos_runs == 0
