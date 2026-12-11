"""experiments/fit_cepheid_joint.py: cache keys, data and starts of the Cepheid cross-check."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from multiline.cache_utils import compute_hash

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def script():
    path = ROOT / "experiments" / "fit_cepheid_joint.py"
    spec = importlib.util.spec_from_file_location("fit_cepheid_joint_under_test", path)
    module = importlib.util.module_from_spec(spec)
    saved = list(sys.path)
    try:
        spec.loader.exec_module(module)  # reads runs.toml; runs no fit
    finally:
        sys.path[:] = saved
    return module


def keys(script):
    primary_args, variant_args = script.fit_arguments()
    return compute_hash(primary_args), compute_hash(variant_args)


MODEL = {
    "K": 3,
    "w_coef": 1.6,
    "nu": 6.0,
    "sigma_mode": "shared",
    "thin": 2,
    "seed": 1,
    "box_w": [9.5, 17.5],
    "logp_min": 0.5,
    "em_start_slopes": [-3.2],
    "em_max_iter": 10,
    "em_tol": 1e-3,
    "logp_ref": 0.5,
}
PRIMARY_ONLY = {"chains": 3, "iters": 10, "burnin": 5}
VARIANT_ONLY = {
    "variant_chains": 3,
    "variant_iters": 10,
    "variant_burnin": 5,
    "nu_alt": [4.0, 9.0],
    "w_coef_delta": 0.2,
    "box_w_pad": 1.0,
}


@pytest.mark.parametrize("key", [*MODEL, *PRIMARY_ONLY, *VARIANT_ONLY, "variant_workers"])
def test_each_setting_changes_the_key_it_affects(script, monkeypatch, key):
    before = keys(script)
    value = {**MODEL, **PRIMARY_ONLY, **VARIANT_ONLY, "variant_workers": 3}[key]
    assert script.CFG[key] != value
    monkeypatch.setitem(script.CFG, key, value)
    after = keys(script)
    changed = (before[0] != after[0], before[1] != after[1])
    if key in MODEL:
        assert changed == (True, True)
    elif key in PRIMARY_ONLY:
        assert changed == (True, False)
    elif key in VARIANT_ONLY:
        assert changed == (False, True)
    else:  # the number of worker processes does not change the results
        assert changed == (False, False)


def test_every_configured_setting_is_keyed_or_known_not_to_matter(script):
    keyed = {*MODEL, *PRIMARY_ONLY, *VARIANT_ONLY}
    inputs = {"data_lmc", "data_smc"}  # in the key through their hashes
    not_results = {"variant_workers", "cache", "variants_cache"}
    assert set(script.CFG) == keyed | inputs | not_results


def test_variant_specs_are_json_with_unique_names(script):
    specs = script.variant_specs()
    assert json.loads(json.dumps(specs)) == specs
    names = [s[0] for s in specs]
    assert len(set(names)) == len(names)
    assert {"all_periods", "quadratic", "per_sequence", "shared_sigma"} <= set(names)


def test_data_box_period_cut_and_variants(script):
    fp, settings = script.fit_arguments()[0]
    data, mode = script.build_data(fp, settings)
    lo, hi = settings["box_w"]
    assert settings["K"] == data.K and data.has_bg and data.truncated
    assert np.all((data.y >= lo) & (data.y <= hi)) and np.all(data.x >= settings["logp_min"])
    assert np.all(data.sx2 == 0) and np.all(data.sy2 == 0)  # no per-star errors in the catalog
    assert len(mode) == data.n and {"F", "1O"} <= set(mode)
    np.testing.assert_array_equal(data.lo, lo)
    np.testing.assert_array_equal(data.hi, hi)
    # Without the period cut there are more stars; the cut removes short periods only.
    full, _ = script.build_data(fp, settings, logp_min=None)
    assert full.n > data.n and full.x.min() < settings["logp_min"]
    assert np.sum(full.x >= settings["logp_min"]) == data.n
    # A wider box and another Wesenheit coefficient change the selection or the magnitudes.
    wide, _ = script.build_data(fp, settings, box_w=[lo - 0.5, hi + 0.5])
    assert wide.n >= data.n
    np.testing.assert_array_equal(wide.lo, lo - 0.5)
    other, _ = script.build_data(fp, settings, w_coef=settings["w_coef"] + 0.1)
    assert not np.array_equal(other.y[:50], data.y[:50])
    quad, _ = script.build_data(fp, settings, quadratic=True)
    assert quad.quadratic and quad.P == 3


def test_em_starts_agree_and_start_a_quadratic_fit_from_straight_lines(script):
    """The region-free claim: every EM start reaches the same offset."""
    fp, settings = script.fit_arguments()[0]
    data, _ = script.build_data(fp, settings)
    init, d, ll = script.em_start(data, settings)
    assert len(d) == len(settings["em_start_slopes"]) == len(ll)
    assert np.ptp(d) < 1e-3
    assert init["beta"].shape == (settings["K"], 2)
    quad, _ = script.build_data(fp, settings, quadratic=True)
    init_q, d_q, _ = script.em_start(quad, settings)
    np.testing.assert_allclose(d_q, d)
    np.testing.assert_allclose(init_q["beta"], init["beta"])


def test_per_sequence_variant_stores_chain_offsets_and_their_paired_difference(script):
    """Chains are compared sequence by sequence; the difference uses paired draws."""
    fp, settings, specs = script.fit_arguments()[1]
    short = {**settings, "chains": 2, "iters": 40, "burnin": 20, "thin": 1}
    by_name = {s[0]: s for s in specs}
    out = script._run_variant(by_name["per_sequence"], short, fp)
    K = settings["K"]
    assert out["offsets_chain"].shape == (2, K)
    np.testing.assert_allclose(out["offsets_chain"].mean(axis=0), out["offsets"])
    np.testing.assert_allclose(out["offsets_diff"], out["offsets"][0] - out["offsets"][-1])
    assert out["offsets_diff_sd"] > 0
    assert set(out) >= {"offsets_sd", "d_chain_means", "em_d_range"}
    # Each chain's own spread is stored, so a frozen chain cannot hide.
    assert out["d_chain_sds"].shape == (2,) and np.all(out["d_chain_sds"] > 0)
    # A shared offset has no sequence offsets to compare.
    shared = script._run_variant(by_name["box_wide"], short, fp)
    assert np.all(np.isnan(shared["offsets_chain"])) and np.isnan(shared["offsets_diff"])


def test_sequence_difference_uses_paired_draws(script):
    """The uncertainty of the difference keeps the covariance of the two offsets."""
    rng = np.random.default_rng(0)
    d = rng.normal(0.5, 0.1, size=(2, 500))  # shared by both sequences
    delta = np.stack([np.full_like(d, 0.03), rng.normal(-0.02, 0.01, size=d.shape)], axis=-1)
    out = script.sequence_offset_summary(d, delta, order=np.array([1, 0]))
    offsets = d[..., None] + delta
    paired = offsets[..., 1] - offsets[..., 0]
    np.testing.assert_allclose(out["offsets_diff"], paired.mean())
    np.testing.assert_allclose(out["offsets_diff_sd"], paired.std(ddof=1))
    # d cancels in the difference: far below the quadrature of the marginal s.d.
    assert out["offsets_diff_sd"] < 0.1 * np.hypot(*out["offsets_sd"])
    # Ordered brightest first, per chain and pooled.
    np.testing.assert_allclose(out["offsets"], offsets.mean(axis=(0, 1))[[1, 0]])
    np.testing.assert_allclose(out["offsets_chain"], offsets.mean(axis=1)[:, [1, 0]])
