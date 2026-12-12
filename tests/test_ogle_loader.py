"""multiline.ogle loaders: Wesenheit, its propagated error, positions and types."""

import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from multiline.ogle import W_COEF, dedupe_ogle_matches, load_ogle_lpvs, load_ogle_table


@pytest.fixture
def catalog(tmp_path):
    d = pd.DataFrame(
        {
            "Per1": [10.0, 100.0, np.nan, 50.0],
            "Jmag": [12.0, 10.0, 11.0, np.nan],
            "Kmag": [11.0, 8.5, 10.0, 9.0],
            "e_Jmag": [0.03, 0.02, 0.02, 0.02],
            "e_Kmag": [0.04, 0.01, 0.02, 0.02],
            "e_W_JK": [9.9, 9.9, 9.9, 9.9],  # deliberately wrong; must be ignored
        }
    )
    path = tmp_path / "cat.parquet"
    d.to_parquet(path)
    return path


@pytest.mark.parametrize("c", [W_COEF, 0.5])
def test_wesenheit_and_error(catalog, c):
    x, w, sw = load_ogle_lpvs(catalog, c)
    np.testing.assert_allclose(x, np.log10([10.0, 100.0]))
    J, K = np.array([12.0, 10.0]), np.array([11.0, 8.5])
    eJ, eK = np.array([0.03, 0.02]), np.array([0.04, 0.01])
    np.testing.assert_allclose(w, K - c * (J - K))
    np.testing.assert_allclose(sw, np.sqrt(((1 + c) * eK) ** 2 + (c * eJ) ** 2))


def test_table_without_positions_or_types(catalog):
    """A catalog with only the photometry gives the same rows, with blanks."""
    t = load_ogle_table(catalog)
    x, w, sw = load_ogle_lpvs(catalog)
    np.testing.assert_array_equal(t["x"], x)
    np.testing.assert_array_equal(t["w"], w)
    np.testing.assert_array_equal(t["sigma_w"], sw)
    assert t["ra"].isna().all() and t["dec"].isna().all()
    assert list(t["spectral_type"]) == ["", ""] and list(t["var_type"]) == ["", ""]


@pytest.mark.parametrize("sp_col", ["SpT", "Sp"])  # LMC and SMC column names
def test_table_carries_positions_and_types(tmp_path, sp_col):
    d = pd.DataFrame(
        {
            "Per1": [10.0, np.nan, 100.0, 30.0],
            "Jmag": [12.0, 11.0, 10.0, 11.5],
            "Kmag": [11.0, 10.0, 8.5, 10.5],
            "e_Jmag": [0.03, 0.02, 0.02, 0.02],
            "e_Kmag": [0.04, 0.02, 0.01, 0.02],
            "ra": [80.1, 80.2, 80.3, 80.4],
            "dec": [-69.1, -69.2, -69.3, -69.4],
            "_RAJ2000": [0.0, 0.0, 0.0, 0.0],  # not used when ra/dec exist
            "_DEJ2000": [0.0, 0.0, 0.0, 0.0],
            sp_col: ["O", "C", " C ", None],
            "Type": ["OSARG", "SRV", "Mira", "SRV"],
        }
    )
    path = tmp_path / "cat.parquet"
    d.to_parquet(path)
    t = load_ogle_table(path)
    assert len(t) == 3  # the row without a period is dropped; the rest stay aligned
    np.testing.assert_allclose(t["ra"], [80.1, 80.3, 80.4])
    np.testing.assert_allclose(t["dec"], [-69.1, -69.3, -69.4])
    assert list(t["spectral_type"]) == ["O", "C", ""]
    assert list(t["var_type"]) == ["OSARG", "Mira", "SRV"]
    # Without ra/dec the OGLE positions are used.
    d.drop(columns=["ra", "dec"]).to_parquet(path)
    assert (load_ogle_table(path)["ra"] == 0.0).all()


def test_duplicate_matches_keep_the_nearest(tmp_path):
    """A star matched to two counterparts keeps the nearest, even without J."""
    d = pd.DataFrame(
        {
            "Star": ["A", "B", "A", "C", "B"],
            "angDist": [1.5, 0.2, 0.3, 0.1, 4.0],
            "Per1": [10.0, 20.0, 11.0, 30.0, 21.0],
            "Jmag": [12.0, np.nan, 12.1, 11.5, 10.0],
            "Kmag": [11.0, 9.0, 11.1, 10.5, 9.5],
            "e_Jmag": [0.03, 0.02, 0.03, 0.02, 0.02],
            "e_Kmag": [0.04, 0.02, 0.04, 0.02, 0.02],
        }
    )
    path = tmp_path / "cat.parquet"
    d.to_parquet(path)
    t = load_ogle_table(path)
    # A keeps its 0.3" match (row 2); B's nearest match has no J, so B is
    # dropped rather than replaced by its 4" match; C is unique.
    np.testing.assert_allclose(t["x"], np.log10([11.0, 30.0]))


def test_real_catalogs_have_one_row_per_star():
    root = Path(__file__).resolve().parent.parent
    with (root / "figures_and_tables" / "runs.toml").open("rb") as f:
        cfg = tomllib.load(f)["lmc_smc"]
    for g in ("lmc", "smc"):
        path = root / cfg[f"data_{g}"]
        if not path.exists() or path.stat().st_size < 10_000:  # LFS pointer
            pytest.skip(f"{path.name} not available")
        raw = pd.read_parquet(path)
        assert raw["Star"].duplicated().any()  # the catalogs do have repeats
        kept = dedupe_ogle_matches(raw)
        assert not kept["Star"].duplicated().any()
        assert kept["Star"].nunique() == raw["Star"].nunique()


def test_real_catalogs_have_positions_and_spectral_types():
    """Both OGLE catalogs carry a position and an O/C flag for every star used."""
    root = Path(__file__).resolve().parent.parent
    with (root / "figures_and_tables" / "runs.toml").open("rb") as f:
        cfg = tomllib.load(f)["lmc_smc"]
    for g, ra_range in (("lmc", (60.0, 100.0)), ("smc", (0.0, 30.0))):
        path = root / cfg[f"data_{g}"]
        if not path.exists() or path.stat().st_size < 10_000:  # LFS pointer
            pytest.skip(f"{path.name} not available")
        t = load_ogle_table(path)
        x, w, sw = load_ogle_lpvs(path)
        np.testing.assert_array_equal(t["x"], x)
        np.testing.assert_array_equal(t["w"], w)
        assert t["ra"].between(*ra_range).all() and t["dec"].between(-76.0, -65.0).all()
        assert set(t["spectral_type"]) == {"O", "C"}
        assert set(t["var_type"]) == {"OSARG", "SRV", "Mira"}


def test_sky_half_splits_at_the_medians():
    from multiline.ogle import sky_half

    rng = np.random.default_rng(3)
    ra = 80 + rng.normal(0, 3, 1001)
    dec = -69 + rng.normal(0, 1.5, 1001)
    east, west = sky_half(ra, dec, "east"), sky_half(ra, dec, "west")
    inner, outer = sky_half(ra, dec, "inner"), sky_half(ra, dec, "outer")
    assert np.all(east ^ west) and np.all(inner ^ outer)
    assert east.sum() == 501 and inner.sum() == 501  # the median star goes to east / inner
    assert ra[east].min() >= ra[west].max()
    r = np.hypot((ra - np.median(ra)) * np.cos(np.radians(np.median(dec))), dec - np.median(dec))
    assert r[inner].max() <= r[outer].min()
    with pytest.raises(ValueError, match="which must be"):
        sky_half(ra, dec, "north")
    with pytest.raises(ValueError, match="finite position"):
        sky_half(np.r_[ra, np.nan], np.r_[dec, 0.0], "east")
    with pytest.raises(ValueError, match="wrap"):
        sky_half(np.array([359.0, 1.0]), np.array([0.0, 0.0]), "east")
