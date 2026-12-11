"""experiments/ungated_ogle_scan.py: the region-free experiment's data, starts and cache key."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from multiline.cache_utils import compute_hash
from multiline.joint import JointData

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def script():
    path = ROOT / "experiments" / "ungated_ogle_scan.py"
    spec = importlib.util.spec_from_file_location("ungated_ogle_scan_under_test", path)
    module = importlib.util.module_from_spec(spec)
    saved = list(sys.path)
    try:
        spec.loader.exec_module(module)  # reads runs.toml; runs no fit
    finally:
        sys.path[:] = saved
    return module


CHANGED = {
    "box_logp": [1.0, 3.0],
    "box_w": [8.0, 14.0],
    "bin_width": 0.2,
    "K": [6],
    "start_slopes": [-4.0],
    "max_iter": 3,
    "tol": 0.5,
    "test_fraction": 0.5,
    "seed": 1,
}


@pytest.mark.parametrize("key", [*CHANGED, "workers"])
def test_each_setting_changes_the_cache_key(script, monkeypatch, key):
    before = compute_hash(script.scan_arguments())
    value = {**CHANGED, "workers": 3}[key]
    assert script.CFG[key] != value
    monkeypatch.setitem(script.CFG, key, value)
    after = compute_hash(script.scan_arguments())
    assert (before != after) == (key != "workers")  # worker count does not change results


@pytest.mark.parametrize("key,value", [("w_coef", 0.7), ("nu", 7.0), ("sigma_mode", "shared")])
def test_model_settings_of_the_ogle_fit_are_in_the_key(script, monkeypatch, key, value):
    before = compute_hash(script.scan_arguments())
    monkeypatch.setitem(script.OGLE, key, value)
    assert compute_hash(script.scan_arguments()) != before


def test_box_data_and_split(script):
    settings = script.scan_settings()
    x, y, sy, sample = script.load_box(script.input_fingerprint(), settings)
    (x_lo, x_hi), (w_lo, w_hi) = settings["box_logp"], settings["box_w"]
    assert x.min() >= x_lo and x.max() <= x_hi and y.min() >= w_lo and y.max() <= w_hi
    assert set(np.unique(sample)) == {0, 1} and np.all(np.diff(sample) >= 0)
    held = script.split_mask(len(y), settings)
    assert np.array_equal(held, script.split_mask(len(y), settings))  # same split every fit
    assert abs(held.mean() - settings["test_fraction"]) < 0.01
    keep = slice(None, None, 50)
    data = script.make_data(x[keep], y[keep], sy[keep], sample[keep], 3, settings)
    n_bins = int(np.ceil((x_hi - x_lo) / settings["bin_width"] - 1e-9))
    assert data.has_bg and data.truncated and data.K == 3
    assert 2 * n_bins >= data.G and data.wgroup.max() < 2 * n_bins
    # Weight groups are (galaxy, period bin): a group holds one galaxy only.
    for g in np.unique(data.wgroup):
        assert len(np.unique(data.sample[data.wgroup == g])) == 1


def test_peak_start_goes_through_the_density_peaks(script):
    rng = np.random.default_rng(0)
    slope, centers = -4.0, np.array([10.0, 11.0, 12.5])
    k = rng.integers(0, 3, 6000)
    x = rng.uniform(1.0, 2.5, k.size)
    sample = (np.arange(k.size) >= 5000).astype(int)  # peaks come from sample 0
    y = centers[k] + slope * x + rng.normal(0, 0.05, k.size) + 0.3 * sample
    start = script.peak_start(JointData(y, x, 0.0, 0.02, sample, K=3), slope)
    assert np.allclose(start["beta"][:, 1], slope)
    assert np.allclose(start["beta"][:, 0], centers, atol=0.03)
    # More lines than peaks: the peaks are kept and the rest come from quantiles.
    more = script.peak_start(JointData(y, x, 0.0, 0.02, sample, K=5), slope)
    a = more["beta"][:, 0]
    assert a.shape == (5,) and np.all(np.diff(a) >= 0)
    assert all(np.min(np.abs(a - c)) < 0.03 for c in centers)


def test_held_out_score_when_the_highest_weight_group_is_missing_from_one_side(script):
    """Train and held-out data may differ in their number of weight groups."""
    from multiline.joint_em import fit_joint_em, held_out_loglik, quantile_start

    rng = np.random.default_rng(5)
    n = 600
    x = rng.uniform(1.0, 2.0, n)
    s = np.repeat([0, 1], n // 2)
    y = 14.0 - 3.0 * x + 0.5 * s + 0.1 * rng.standard_normal(n)
    box = (6.0, 14.0)

    def make(sel, groups):
        return JointData(
            y[sel],
            x[sel],
            0.0,
            0.0,
            s[sel],
            K=2,
            background=box,
            bounds=np.broadcast_to(box, (int(np.sum(sel)), 2, 2)),
            weight_group=groups[sel],
        )

    # Groups 0 and 1 by sample, plus a group 3 holding the last star only
    # (group 2 is empty everywhere).
    groups = s.copy()
    groups[-1] = 3
    last = np.arange(n) == n - 1
    half = rng.random(n) < 0.5
    for train_sel, held_sel in [(half | last, ~half & ~last), (half & ~last, ~half | last)]:
        train, held = make(train_sel, groups), make(held_sel, groups)
        assert train.G != held.G
        # max_iter=0 returns the starting weights: unseen groups must not keep them.
        for max_iter in (0, 20):
            fit = fit_joint_em(train, quantile_start(train, -3.0), max_iter=max_iter)
            p, p_bg = script.weights_for(fit, train, held.G)
            assert p.shape == (held.G, 2) and p_bg.shape == (held.G,)
            np.testing.assert_allclose(p.sum(axis=1) + p_bg, 1.0)
            assert np.isfinite(held_out_loglik(held, {**fit, "p": p, "p_bg": p_bg}))
            # Groups without a training star get equal weights; the others the fit's.
            full, full_bg = script.weights_for(fit, train, 4)
            unseen = [2] if train.G == 4 else [2, 3]
            np.testing.assert_allclose(full[unseen], 1 / 3)
            np.testing.assert_allclose(full_bg[unseen], 1 / 3)
            np.testing.assert_array_equal(full[:2], fit["p"][:2])
            np.testing.assert_array_equal(full_bg[:2], fit["p_bg"][:2])
