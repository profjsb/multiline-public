"""experiments/fit_ogle_joint.py: every setting a fit depends on is in its cache key."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from multiline.cache_utils import compute_hash

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def script():
    path = ROOT / "experiments" / "fit_ogle_joint.py"
    spec = importlib.util.spec_from_file_location("fit_ogle_joint_under_test", path)
    module = importlib.util.module_from_spec(spec)
    saved = list(sys.path)
    try:
        spec.loader.exec_module(module)  # reads runs.toml; runs no fit
    finally:
        sys.path[:] = saved
    return module


def keys(script):
    """Hashes of the arguments main() passes to the two cached fits."""
    primary_args, variant_args = script.fit_arguments()
    return compute_hash(primary_args), compute_hash(variant_args)


MODEL = {"K": 7, "w_coef": 0.7, "nu": 6.0, "sigma_mode": "shared", "thin": 2, "seed": 1}
PRIMARY_ONLY = {"chains": 3, "iters": 10, "burnin": 5, "offset_mode": "shared"}
VARIANT_ONLY = {
    "variant_chains": 3,
    "variant_iters": 10,
    "variant_burnin": 5,
    "variant_offset_mode": "per_component",
    "hier_variant_iters": 20,
    "hier_variant_burnin": 10,
    "tau_scale_factors": [0.25, 4.0],
    "polygon_scale": 0.2,
    "nu_alt": [3.0, 9.0],
    "logp_trim": [1.1, 2.7],
    "w_coef_delta": 0.03,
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


def test_variant_specs_are_json_and_name_every_budget_row(script):
    specs = script.variant_specs()
    assert json.loads(json.dumps(specs)) == specs
    names = [s[0] for s in specs]
    assert len(set(names)) == len(names) == 20
    # The generator's Table 3 rows are all fitted.
    from multiline.ogle import SKY_HALVES

    assert {"shared_offset", "orich", "quadratic", "hier_orich"} <= set(names)
    assert {f"sky_{half}" for half in SKY_HALVES} <= set(names)
    assert {"hier_tau_prior_low", "hier_tau_prior_high"} <= set(names)
    # Only the per-sequence variants override the offset model and run length.
    hier = {s[0] for s in specs if s[3].get("offset_mode") == "per_component"}
    assert hier == {n for n in names if n.startswith("hier_")}
    assert all(s[3]["iters"] == script.CFG["hier_variant_iters"] for s in specs if s[0] in hier)


def test_build_data_subsets_select_stars_before_the_regions(script):
    """orich drops the carbon-rich stars; sky halves partition each galaxy's stars."""
    inputs = script.input_fingerprint()
    w = script.CFG["w_coef"]
    full = script.build_data(inputs, w)
    n_full = np.bincount(full.sample, minlength=2)
    orich = script.build_data(inputs, w, subset="orich")
    assert np.all(np.bincount(orich.sample, minlength=2) < n_full)
    for pair in (("east", "west"), ("inner", "outer")):
        n = sum(
            np.bincount(script.build_data(inputs, w, subset=h).sample, minlength=2) for h in pair
        )
        assert np.array_equal(n, n_full)
    quad = script.build_data(inputs, w, quadratic=True)
    assert quad.P == 3 and quad.n == full.n and full.P == 2
    with pytest.raises(ValueError, match="subset must be one of"):
        script.build_data(inputs, w, subset="north")


def test_tau_scale_factor_sets_the_prior_of_the_fit(script, monkeypatch):
    """A variant's tau_scale_factor reaches fit_joint_offset as a scaled prior."""
    seen = {}

    def fake_fit(data, init, **kw):
        seen.update(kw)
        return "result"

    monkeypatch.setattr(script, "fit_joint_offset", fake_fit)
    monkeypatch.setattr(script, "tau_prior_scale", lambda data: 0.2)
    settings = {**script.variant_settings(), "iters": 4, "burnin": 2}
    fit_kw = {"offset_mode": "per_component", "tau_scale_factor": 0.5, "iters": 8}
    assert script._fit(None, None, settings, fit_kw, 1) == "result"
    assert seen["priors"] == {"tau_scale": 0.1}
    assert seen["offset_mode"] == "per_component" and seen["iters"] == 8
    assert "tau_scale_factor" not in seen
    seen.clear()
    script._fit(None, None, settings, {}, 1)
    assert "priors" not in seen and seen["offset_mode"] == script.CFG["variant_offset_mode"]


def test_swapping_the_roles_of_two_inputs_changes_both_keys(script, monkeypatch):
    """The same files in different roles (hand-drawn <-> agent regions) are a different fit."""
    before = keys(script)
    hand, agent = script.CFG["regions_lmc"], script.CFG["agent_regions_lmc"]
    assert hand != agent
    monkeypatch.setitem(script.CFG, "regions_lmc", agent)
    monkeypatch.setitem(script.CFG, "agent_regions_lmc", hand)
    after = keys(script)
    assert before[0] != after[0] and before[1] != after[1]
    inputs = script.input_fingerprint()
    assert script._input(inputs, "regions_lmc") == script.ROOT / agent
    # The stored "path:sha256" strings are what generate_paper_numbers.py parses.
    assert all(v.rsplit(":", 1)[0] == script.CFG[role] for role, v in inputs.items())


def test_main_passes_the_keyed_arguments_to_the_cached_fits(script, monkeypatch):
    """main() calls the cached fits with fit_arguments(), so a changed setting reaches the key."""
    calls = {}

    class StopAfterVariantsError(Exception):
        pass

    def primary(*args):
        calls["primary"] = args
        return "primary.nc"

    def variants(*args):
        calls["variants"] = args
        raise StopAfterVariantsError  # nothing after the second cached call matters here

    fake = xr.Dataset(
        {"d": (("chain", "draw", "offset_sample"), np.zeros((1, 2, 1)))},
        attrs={"n_lmc": 1, "n_smc": 1},
    )
    monkeypatch.setattr(script, "fit_primary", primary)
    monkeypatch.setattr(script, "fit_variants", variants)
    monkeypatch.setattr(script.xr, "open_dataset", lambda path: fake)
    monkeypatch.setitem(script.CFG, "polygon_scale", 0.25)
    with pytest.raises(StopAfterVariantsError):
        script.main()
    primary_args, variant_args = script.fit_arguments()
    assert calls["primary"] == primary_args and calls["variants"] == variant_args
    factors = {spec[0]: spec[2] for spec in calls["variants"][2]}
    assert factors["polygons_wide"] == {"factor": 1.25}
    assert factors["polygons_narrow"] == {"factor": 0.75}
