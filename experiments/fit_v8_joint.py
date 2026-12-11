#!/usr/bin/env python3
"""Joint fit of the simulated v8a/v8b pair (Sec. 6, Fig. 5).

Both datasets share four lines; v8b is offset by d (true value 2.0). The fit
uses ``multiline.joint.fit_joint_offset`` (shared lines, per-dataset scatter
and mixing, marginalized x- and y-errors, Student-t errors), initialized from
the EM fits of each dataset. The model has no background component: the 5%
spurious points are absorbed by the Student-t tails.

The data carry no region selection, so the fit is ungated and labels are
fixed after sampling by ordering the lines at the median x.

Settings: figures_and_tables/runs.toml [fig5]. Output: [fig5] cache.
Usage: python experiments/fit_v8_joint.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import xarray as xr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "figures_and_tables"))

from runconfig import (  # noqa: E402
    data_fingerprint,
    load_run,
    read_table,
    sha256_file,
    v8_em_cache_problems,
)

from multiline.cache_utils import cached_computation  # noqa: E402
from multiline.joint import (  # noqa: E402
    JointData,
    fit_joint_offset,
    relabel_by_prediction,
    results_to_dataset,
)

CFG = load_run("fig5")
CODE_DEPS = [
    Path("multiline/joint.py"),
    Path("multiline/mcmc.py"),
    Path("multiline/utils.py"),
    Path("experiments/fit_v8_joint.py"),
]


def load_pair():
    """Stacked v8a (sample 0) and v8b (sample 1) observations."""
    frames = [read_table(ROOT / CFG[f"data_{s}"]) for s in ("a", "b")]
    cols = ["abs_magnitude_obs", "log_period_obs", "sigma_x", "sigma_y"]
    y, x, sx, sy = (np.concatenate([f[c].to_numpy(float) for f in frames]) for c in cols)
    sample = np.concatenate([np.full(len(f), s) for s, f in enumerate(frames)])
    return y, x, sx, sy, sample, [len(f) for f in frames]


def em_init(x_ref):
    """Initial lines from EM on v8a; d from matching the EM lines of v8b."""
    ea = xr.open_dataset(ROOT / CFG["em_a_cache"])
    eb = xr.open_dataset(ROOT / CFG["em_b_cache"])
    ba, bb = ea["beta"].values, eb["beta"].values
    oa = np.argsort(ba[:, 0] + ba[:, 1] * x_ref)
    ob = np.argsort(bb[:, 0] + bb[:, 1] * x_ref)
    ba, bb = ba[oa], bb[ob]
    d0 = float(np.median((bb[:, 0] + bb[:, 1] * x_ref) - (ba[:, 0] + ba[:, 1] * x_ref)))
    sigma2 = np.vstack([ea["sigma2"].values[oa], eb["sigma2"].values[ob]])
    p = np.vstack([ea["p"].values[oa], eb["p"].values[ob]])
    return {"beta": ba, "d": d0, "sigma2": sigma2, "p": p}


@cached_computation(
    cache_dir=(ROOT / CFG["cache"]).parent,
    cache_name=Path(CFG["cache"]).stem,
    code_dependencies=CODE_DEPS,
)
def fit_v8(y, x, sx, sy, sample, init, settings, inputs):
    data = JointData(y, x, sx, sy, sample, K=settings["K"])
    r = fit_joint_offset(
        data,
        init,
        L=settings["n_temperatures"],
        iters=settings["iters"],
        burnin=settings["burnin"],
        thin=settings["thin"],
        nu=settings["nu"],
        sigma_mode=settings["sigma_mode"],
        chains=settings["chains"],
        seed=settings["seed"],
    )
    r = relabel_by_prediction(r, settings["x_ref"])
    attrs = {f"input_{k}": v for k, v in inputs.items()}
    attrs.update(
        {
            "true_d": settings["d_true"],
            "x_ref": settings["x_ref"],
            "n_dataset1": int(np.sum(sample == 0)),
            "n_dataset2": int(np.sum(sample == 1)),
            "intercepts_at": "x=0",
        }
    )
    return results_to_dataset(r, ["v8a", "v8b"], attrs)


def main():
    if problems := v8_em_cache_problems():
        raise SystemExit("v8 EM caches unusable: " + "; ".join(problems))
    y, x, sx, sy, sample, n = load_pair()
    x_ref = float(np.median(x))
    settings = {
        k: CFG[k]
        for k in (
            "K",
            "d_true",
            "chains",
            "iters",
            "burnin",
            "thin",
            "n_temperatures",
            "nu",
            "sigma_mode",
            "seed",
        )
    }
    settings["x_ref"] = x_ref
    inputs = {
        "data_fingerprint": data_fingerprint(x, y, sx, sy),
        "truth_a": sha256_file(ROOT / CFG["truth_a"]),
        "truth_b": sha256_file(ROOT / CFG["truth_b"]),
    }
    path = fit_v8(y, x, sx, sy, sample, em_init(x_ref), settings, inputs)
    with xr.open_dataset(path) as ds:
        d = ds["d"].values[..., 0]
        print(f"d = {d.mean():.4f} +- {d.std(ddof=1):.4f} (true {CFG['d_true']}; n = {n})")


if __name__ == "__main__":
    main()
