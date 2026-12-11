"""Shared helpers for reading run configs and writing LaTeX macros.

Run settings live in ``figures_and_tables/runs.toml``. Every number the paper
reports is written to ``writeup/generated/*.tex`` by the generator scripts.
"""

from __future__ import annotations

import contextlib
import functools
import os
import re
import tomllib
from pathlib import Path

# Byte-reproducible figures: matplotlib stamps each PDF with the time it was
# written unless SOURCE_DATE_EPOCH is set (read at save time). Every figure
# script imports this module, so a re-render from unchanged inputs gives the
# committed bytes, and `make all` on a fresh clone leaves the tree unchanged.
os.environ.setdefault("SOURCE_DATE_EPOCH", "0")

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNS_FILE = REPO_ROOT / "figures_and_tables" / "runs.toml"
GENERATED_DIR = REPO_ROOT / "writeup" / "generated"

_MACRO_NAME = re.compile(r"^[A-Za-z]+$")


def load_runs() -> dict:
    """Return the full run-config mapping from ``runs.toml``."""
    with RUNS_FILE.open("rb") as f:
        return tomllib.load(f)


def load_run(name: str) -> dict:
    """Return the config table for one analysis (e.g. ``"fig3_4"``)."""
    runs = load_runs()
    if name not in runs:
        raise KeyError(f"No run config named {name!r} in {RUNS_FILE}")
    return runs[name]


# First line of a Git LFS pointer file (what a checkout has before `git lfs pull`).
LFS_POINTER_HEADER = b"version https://git-lfs.github.com/spec/v1"


def is_lfs_pointer(path: Path) -> bool:
    """True if ``path`` is a Git LFS pointer rather than the real file."""
    try:
        with Path(path).open("rb") as f:
            return f.read(len(LFS_POINTER_HEADER)) == LFS_POINTER_HEADER
    except OSError:
        return False


def configured_caches(runs: dict | None = None) -> list[Path]:
    """Every result cache named in ``runs.toml`` (keys ending in ``cache``)."""
    runs = load_runs() if runs is None else runs
    paths = {
        REPO_ROOT / value
        for table in runs.values()
        if isinstance(table, dict)
        for key, value in table.items()
        if key.endswith("cache") and isinstance(value, str)
    }
    return sorted(paths)


# Tables whose ``cache`` is not a fit: ``generate_all.py --clear-cache``
# refits everything it deletes, and no refit rebuilds these. The judge's
# scores come from the committed records of API runs
# (``experiments/judge_score_sims.py`` rebuilds them offline).
KEPT_ON_CLEAR = ("judge",)


def refit_caches(runs: dict | None = None) -> list[Path]:
    """The caches ``--clear-cache`` deletes: every configured cache that a refit rebuilds."""
    runs = load_runs() if runs is None else runs
    return configured_caches({k: v for k, v in runs.items() if k not in KEPT_ON_CLEAR})


def require_real_caches(paths: list[Path] | None = None) -> None:
    """Exit with instructions if any cache is still a Git LFS pointer.

    Without ``git lfs pull`` the ``.nc`` caches are ~130-byte text pointers,
    and xarray fails on them with an opaque NetCDF/HDF5 error.
    """
    paths = configured_caches() if paths is None else paths
    pointers = [p for p in paths if is_lfs_pointer(p)]
    if pointers:
        listed = "\n".join(f"  {p.relative_to(REPO_ROOT)}" for p in pointers)
        raise SystemExit(
            "These result caches are Git LFS pointers, not data:\n"
            f"{listed}\n"
            "Fetch them with:  git lfs install && git lfs pull"
        )


def fmt_int(value: int) -> str:
    """Format an integer with LaTeX thousands separators (10{,}000)."""
    return f"{int(value):,}".replace(",", "{,}")


def fmt(value: float, ndp: int) -> str:
    """Format a float with a fixed number of decimal places, LaTeX minus."""
    s = f"{value:.{ndp}f}"
    if float(s) == 0:  # a value that rounds to zero has no sign ("-0.000")
        s = s.lstrip("-")
    # \ensuremath works in prose and inside math (a bare $-$ would toggle out).
    return s.replace("-", "\\ensuremath{-}", 1) if s.startswith("-") else s


def render_macros(macros: dict[str, str], header: str) -> str:
    """Render ``{name: value}`` as ``\\newcommand`` lines.

    Macro names must be letters only (a LaTeX requirement for ``\\newcommand``
    without ``\\csname``).
    """
    lines = [f"% {line}".rstrip() for line in header.strip().splitlines()]
    lines.append("% AUTO-GENERATED FILE -- DO NOT EDIT BY HAND.")
    for name in sorted(macros):
        if not _MACRO_NAME.match(name):
            raise ValueError(f"Invalid LaTeX macro name: {name!r}")
        lines.append(f"\\newcommand{{\\{name}}}{{{macros[name]}}}")
    return "\n".join(lines) + "\n"


def sha256_file(path: Path) -> str:
    """SHA-256 of a file's bytes."""
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_table(path):
    """Read a CSV with exact (round-trip) float parsing.

    pandas' default C parser is not correctly rounded and differs between
    platforms (macOS arm64 vs Linux x86-64) in the last bit, so data
    fingerprints of default-parsed tables do not reproduce across machines.
    """
    import pandas as pd

    return pd.read_csv(path, float_precision="round_trip")


def data_fingerprint(*arrays) -> str:
    """SHA-256 over the bytes of numeric arrays (order-sensitive)."""
    import hashlib

    import numpy as np

    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(np.asarray(a, dtype=float)).tobytes())
    return h.hexdigest()


# Inputs each paper figure is rendered from: {runs.toml table: keys} plus
# fixed repo-relative paths. Renderers record these hashes; the consistency
# check requires a figure's record to cover exactly the current inputs.
_FIGURE_INPUTS = {
    "fig2_mcmc_two_line": ({"fig2": ("cache",)}, ()),
    "fig3_em_mcmc_comparison": ({"fig3_4": ("data", "truth", "em_cache", "cache")}, ()),
    "fig4_corner_plot": ({"fig3_4": ("truth", "em_cache", "cache")}, ()),
    "fig5_distance_modulus": (
        {"fig5": ("cache", "data_a", "data_b", "truth_a", "truth_b")},
        (),
    ),
    "fig6_lmc_smc_distance": (
        # variants_cache: the systematic error bar.
        {
            "lmc_smc": (
                "cache",
                "variants_cache",
                "data_lmc",
                "data_smc",
                "regions_lmc",
                "regions_smc",
            )
        },
        (),
    ),
    "fig7_cepheid_distance": (
        {
            "cepheids": ("cache", "variants_cache", "data_lmc", "data_smc"),
            # The LPV result and its total uncertainty, drawn for comparison.
            "lmc_smc": ("cache", "variants_cache"),
        },
        (),
    ),
    "fig8_tracer_comparison": (
        # The two results of this paper, and the table of published values.
        {"cepheids": ("cache", "variants_cache"), "lmc_smc": ("cache", "variants_cache")},
        ("data/literature_delta_mu.toml",),
    ),
}


# runs.toml settings a figure draws directly, not through a cache:
# {table: keys}. The renderer records their values and the consistency check
# requires them to be the current ones (the eclipsing-binary value and its
# uncertainty are drawn as a line and a band; the Wesenheit coefficient builds
# the plotted magnitudes; the period cut and reference period place lines).
_FIGURE_SETTINGS = {
    "fig6_lmc_smc_distance": {"lmc_smc": ("lit_delta_mu", "lit_delta_mu_err", "w_coef")},
    "fig7_cepheid_distance": {
        "cepheids": ("logp_min", "logp_ref", "w_coef"),
        "lmc_smc": ("lit_delta_mu", "lit_delta_mu_err"),
    },
    # Figure 8 checks that its band is the benchmark value of runs.toml.
    "fig8_tracer_comparison": {"lmc_smc": ("lit_delta_mu",)},
}


def figure_settings(figure: str | Path, runs: dict | None = None) -> dict:
    """Values of the runs.toml settings a figure draws, as ``table.key``.

    ``runs`` maps table names to their settings; the current runs.toml by
    default. A renderer passes the tables it drew the figure with.
    """
    tables = _FIGURE_SETTINGS.get(Path(figure).stem, {})
    runs = load_runs() if runs is None else runs
    return {f"{t}.{k}": runs[t][k] for t, keys in tables.items() for k in keys}


def figure_inputs(figure: str | Path, runs: dict | None = None) -> list[Path]:
    """Input files of a paper figure (by file name or stem).

    The paths come from ``runs`` ({table: settings}); the current runs.toml by
    default.
    """
    tables, fixed = _FIGURE_INPUTS[Path(figure).stem]
    runs = load_runs() if runs is None else runs
    for table in tables:
        if table not in runs:
            raise KeyError(f"No run config named {table!r} in {RUNS_FILE}")
    from_tables = [REPO_ROOT / runs[t][k] for t, keys in tables.items() for k in keys]
    return from_tables + [REPO_ROOT / f for f in fixed]


# SHA-256 (data_fingerprint of x, y, sigma_x, sigma_y) of the v8 data that the
# committed EM caches were fitted to. Those caches predate the recorded
# fingerprint; the data files are unchanged since they were added (#48), before
# the caches (#52).
# The legacy fallback applies only to those exact cache files (by SHA-256).
LEGACY_V8_EM_CACHE_SHA256 = {
    "a": "da8c985df77b150e60decc3990ff36f2cfcb8d1818cd0b1a6b4e4e75c610cd38",
    "b": "7498f0747e72845eef00e8a2327c44b562dc665d77a86179d7e32b929a95db7f",
}
LEGACY_V8_EM_FINGERPRINTS = {
    "a": "ff49c12207bc3a7ba8d4fc62531c2c4f8dfbc294aea2692c2546088ae9f4d508",
    "b": "5455b2aea60cb79905bfe84e3d8eaf024c2a48747f72c37ef4a09878ace8669b",
}


def v8_em_cache_problems() -> list[str]:
    """Why the configured v8 EM caches cannot initialize the Fig. 5 joint fit.

    EM responsibilities are per observation in file order, so a cache is
    usable only if it was fitted to exactly the current rows. Returns [] when
    both caches are usable.
    """
    import xarray as xr

    cfg = load_run("fig5")
    out = []
    for name in ("a", "b"):
        cache = REPO_ROOT / cfg[f"em_{name}_cache"]
        if not cache.is_file():
            out.append(f"EM cache {name} ({cache.name}) is missing")
            continue
        df = read_table(REPO_ROOT / cfg[f"data_{name}"])
        fp = data_fingerprint(
            df["log_period_obs"], df["abs_magnitude_obs"], df["sigma_x"], df["sigma_y"]
        )
        try:
            with xr.open_dataset(cache) as ds:
                n_rows = ds["resp"].shape[0]
                expected = ds.attrs.get("meta_data_sha256")
                missing_vars = {"beta", "sigma2", "p", "resp", "log_likelihood"} - set(ds.data_vars)
        except (OSError, ValueError, KeyError) as exc:
            out.append(f"EM cache {name} ({cache.name}) is unreadable ({exc.__class__.__name__})")
            continue
        if missing_vars:
            out.append(f"EM cache {name} ({cache.name}) lacks {sorted(missing_vars)}")
            continue
        if expected is None:
            if sha256_file(cache) != LEGACY_V8_EM_CACHE_SHA256[name]:
                out.append(f"EM cache {name} ({cache.name}) records no data fingerprint")
                continue
            expected = LEGACY_V8_EM_FINGERPRINTS[name]
        if n_rows != len(df) or fp != expected:
            out.append(f"EM cache {name} ({cache.name}) was fitted to different data")
    return out


def provenance_path(figure: Path) -> Path:
    """Sidecar recording which inputs a figure was rendered from."""
    return figure.with_name(figure.stem + ".provenance.json")


def _hashes(paths) -> dict:
    return {str(Path(p).resolve().relative_to(REPO_ROOT)): sha256_file(Path(p)) for p in paths}


def render_lock_path(figure: str | Path) -> Path:
    """The lock file of a figure: a hidden file beside it.

    ``figure`` is a figure stem (in ``writeup/figures``) or a path. The lock
    sits in the output directory so that every process writing that figure
    takes the same lock.
    """
    figure = Path(figure)
    folder = figure.parent if figure.parent != Path(".") else REPO_ROOT / "writeup" / "figures"
    return folder / f".{figure.stem}.lock"


def _acquire(handle, blocking: bool) -> None:
    try:
        import fcntl
    except ImportError:  # Windows (not exercised by the test suite)
        import msvcrt
        import time

        while True:
            try:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                return
            except OSError:
                if not blocking:
                    raise BlockingIOError(f"{handle.name} is locked") from None
                time.sleep(0.2)
    fcntl.flock(handle, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))


def _release(handle) -> None:
    try:
        import fcntl
    except ImportError:
        import msvcrt

        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        return
    fcntl.flock(handle, fcntl.LOCK_UN)


@contextlib.contextmanager
def render_lock(figure: str | Path, blocking: bool = True):
    """Hold an exclusive lock on one figure while it is rendered and recorded.

    Without it, two overlapping renders of the same figure could leave one
    render's PDF beside the other's provenance record. With ``blocking=False``
    a held lock raises ``BlockingIOError`` instead of waiting.
    """
    path = render_lock_path(figure)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+") as handle:
        _acquire(handle, blocking)
        try:
            yield
        finally:
            _release(handle)


def render_locked(figure: str):
    """Decorator: run a renderer's ``main`` under :func:`render_lock`."""

    def decorate(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            with render_lock(figure):
                return func(*args, **kwargs)

        return wrapper

    return decorate


def provenance_snapshot(figure: str | Path, runs: dict) -> dict:
    """What a figure is about to be drawn from; take it before opening the inputs.

    ``runs`` maps runs.toml table names to the settings the renderer loaded.
    The snapshot holds the SHA-256 of each input those settings name and the
    values of the settings the figure draws (:func:`figure_settings`). Pass it
    to :func:`write_provenance`, which then records the figure's actual
    sources even if runs.toml is edited or an input replaced meanwhile.
    """
    return {
        "inputs": _hashes(figure_inputs(figure, runs)),
        "settings": figure_settings(figure, runs),
    }


def write_provenance(
    figure: Path, inputs: list[Path] | None = None, snapshot: dict | None = None
) -> Path:
    """Record SHA-256 of each input (repo-relative) next to ``figure``.

    ``inputs`` defaults to :func:`figure_inputs` for the figure. The figure
    file's own hash is recorded too, so a PDF swapped in after rendering fails
    the check. Call this after the figure is saved.

    With ``snapshot`` (:func:`provenance_snapshot`, taken before rendering)
    the record holds the snapshot's inputs and settings, and an input that
    changed while the figure was rendered is an error. A figure that draws
    runs.toml settings must pass one.

    ``scripts/check_paper_consistency.py`` recomputes the hashes and fails
    if a figure in the paper was rendered from different inputs.
    """
    import json

    figure = Path(figure)
    if snapshot is None and figure.stem in _FIGURE_SETTINGS:
        raise ValueError(
            f"{figure.name} draws runs.toml settings: pass a provenance_snapshot taken "
            "before rendering"
        )
    payload = {"output": sha256_file(figure)}
    if snapshot is None:
        payload["inputs"] = _hashes(figure_inputs(figure) if inputs is None else inputs)
    else:
        payload["inputs"] = dict(snapshot["inputs"])
        changed = sorted(
            rel
            for rel, digest in payload["inputs"].items()
            if not (REPO_ROOT / rel).is_file() or sha256_file(REPO_ROOT / rel) != digest
        )
        if changed:
            raise RuntimeError(
                f"{figure.name}: {', '.join(changed)} changed while the figure was rendered; "
                "render it again"
            )
        if snapshot["settings"]:
            payload["settings"] = dict(snapshot["settings"])
    out = provenance_path(figure)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return out


def write_generated(filename: str, text: str, outdir: Path | None = None) -> Path:
    """Write a generated LaTeX fragment and return its path."""
    outdir = GENERATED_DIR if outdir is None else outdir
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / filename
    path.write_text(text)
    return path
