"""The OGLE Cepheid loader (multiline/cepheids.py)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from multiline.cepheids import W_COEF_VI, load_ogle_cepheids

ROOT = Path(__file__).resolve().parent.parent
CATALOGS = {g: ROOT / f"data/ogle_cepheids/ogle_{g}_cepheids.parquet" for g in ("lmc", "smc")}


def _write(tmp_path, rows):
    cols = ["RA", "Dec", "I_mag", "V_mag", "period", "mode"]
    path = tmp_path / "cep.parquet"
    pd.DataFrame(rows, columns=cols).to_parquet(path)
    return path


def test_wesenheit_and_log_period(tmp_path):
    path = _write(
        tmp_path, [[10.0, -70.0, 15.0, 16.0, 10.0, "F"], [11.0, -71.0, 14.0, 14.5, 1.0, "1O"]]
    )
    t = load_ogle_cepheids(path)
    np.testing.assert_allclose(t["x"], [1.0, 0.0])
    np.testing.assert_allclose(t["w"], [15.0 - W_COEF_VI * 1.0, 14.0 - W_COEF_VI * 0.5])
    assert list(t["mode"]) == ["F", "1O"]
    np.testing.assert_allclose(t["ra"], [10.0, 11.0])
    np.testing.assert_allclose(t["dec"], [-70.0, -71.0])
    # Another coefficient changes W only.
    t2 = load_ogle_cepheids(path, w_coef=2.0)
    np.testing.assert_allclose(t2["w"], [15.0 - 2.0, 14.0 - 1.0])
    np.testing.assert_allclose(t2["x"], t["x"])


def test_stars_without_period_or_a_magnitude_are_dropped(tmp_path):
    nan = float("nan")
    rows = [
        [1.0, -70.0, 15.0, 16.0, 3.0, "F"],
        [2.0, -70.0, 15.0, nan, 3.0, "F"],  # no V
        [3.0, -70.0, nan, 16.0, 3.0, "F"],  # no I
        [4.0, -70.0, 15.0, 16.0, nan, "F/1O"],  # multi-mode: no primary period
        [5.0, -70.0, 15.0, 16.0, 0.0, "F"],  # not a period
        [6.0, -70.0, 15.0, 16.0, 2.0, " 1O "],
    ]
    t = load_ogle_cepheids(_write(tmp_path, rows))
    np.testing.assert_allclose(t["ra"], [1.0, 6.0])
    assert list(t["mode"]) == ["F", "1O"]  # the label is stripped
    assert np.isfinite(t[["x", "w"]].to_numpy()).all()


@pytest.mark.parametrize("galaxy", ["lmc", "smc"])
def test_catalogs_load(galaxy):
    raw = pd.read_parquet(CATALOGS[galaxy])
    t = load_ogle_cepheids(CATALOGS[galaxy])
    assert 0 < len(t) <= len(raw)
    assert np.isfinite(t[["x", "w", "ra", "dec"]].to_numpy()).all()
    # Fundamental and first-overtone stars dominate, and both are present.
    counts = t["mode"].value_counts()
    assert counts.index[:2].isin(["F", "1O"]).all()
    assert (counts[["F", "1O"]] > 1000).all()
