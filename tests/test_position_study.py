import numpy as np
import pandas as pd

from experiments import position_study as study


def test_resampling_keeps_all_rows_of_a_group():
    diff = pd.Series([-2.0, 2.0, 0.0])
    np.testing.assert_allclose(study.paired(diff, [1, 1, 2]), 0)
    np.testing.assert_allclose(study.paired(diff, [1, 2, 3]), [-2, 2])


def test_centering_splits_excluded_pa_and_handles_sacrifice_only(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "OUT", tmp_path)
    t = pd.DataFrame(
        {
            "season": [2021] * 3,
            "pid": [1, 2, 3],
            "name": ["A", "B", "C"],
            "pa": [3, 5, 1],
            "ab": [2, 2, 0],
            "bb": [1, 0, 0],
            "ibb": [1, 0, 0],
            "hbp": 0,
            "sf": 0,
            "sh": [0, 2, 1],
            "woba": [0.5, 0.1, np.nan],
            "lg_woba": 0.3,
            "woba_scale": 1.0,
            "pos": "C",
            "rpw": 10,
            "war": [1, 1, np.nan],
            "lg_pa": 9,
            "bat_runs": [0.6, -1.0, np.nan],
        }
    )
    study.centering(t)
    result = pd.read_csv(tmp_path / "batting_center.csv").iloc[0]
    np.testing.assert_allclose(
        result[
            ["current", "sacrifice", "intentional", "other", "denominator", "shift"]
        ],
        [-0.4, -0.4, 0.2, -0.2, 0, 0],
        atol=1e-12,
    )
    assert pd.read_csv(tmp_path / "undefined.csv").pid.tolist() == [3]


def test_fixed_role_scaling_commutes_with_centering():
    t = pd.DataFrame(
        {
            "season": [2021, 2021, 2022, 2022],
            "C": [270, 0, 130, 80],
            "DH": [0, 12, 11, 7],
        }
    )
    for p in study.POS:
        if p not in t:
            t[p] = 0
    v = study.position_values(t)
    for k in study.GRID:
        scaled = v.role_runs * k / 100
        np.testing.assert_allclose(scaled.groupby(t.season).sum(), 0, atol=1e-12)
        expected = (v.pos_gross * k / 100) - (v.pos_weight * v.pos_mean * k / 100)
        np.testing.assert_allclose(scaled, expected, atol=1e-12)
