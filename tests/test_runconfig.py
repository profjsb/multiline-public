"""Tests for the Git LFS pointer check in figures_and_tables/runconfig.py."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "figures_and_tables"))

import runconfig  # noqa: E402
from runconfig import (  # noqa: E402
    REPO_ROOT,
    configured_caches,
    is_lfs_pointer,
    require_real_caches,
)

POINTER = "version https://git-lfs.github.com/spec/v1\noid sha256:" + "0" * 64 + "\nsize 12345\n"


def test_detects_pointer(tmp_path):
    f = tmp_path / "cache.nc"
    f.write_text(POINTER)
    assert is_lfs_pointer(f)


def test_real_file_and_missing_file_are_not_pointers(tmp_path):
    f = tmp_path / "cache.nc"
    f.write_bytes(b"\x89HDF\r\n\x1a\n" + b"\0" * 64)
    assert not is_lfs_pointer(f)
    assert not is_lfs_pointer(tmp_path / "missing.nc")


def test_require_real_caches_names_pointers_and_fix(tmp_path, monkeypatch):
    # Messages are repo-relative; point the repo root at a private tmp dir.
    monkeypatch.setattr(runconfig, "REPO_ROOT", tmp_path)
    f = tmp_path / "results" / "cache.nc"
    f.parent.mkdir()
    f.write_text(POINTER)
    with pytest.raises(SystemExit) as exc:
        require_real_caches([f])
    msg = str(exc.value)
    assert "results/cache.nc" in msg
    assert "git lfs pull" in msg


def test_require_real_caches_passes_on_real_files(tmp_path):
    f = tmp_path / "cache.nc"
    f.write_bytes(b"\x89HDF")
    require_real_caches([f])  # no exception


def test_configured_caches_covers_every_cache_key():
    runs = {
        "a": {"cache": "results/a.nc", "em_cache": "results/em.nc", "iters": 10},
        "b": {"variants_cache": "results/v.nc", "cache": "results/a.nc"},
        "note": "not a table",
    }
    got = configured_caches(runs)
    assert got == sorted(
        {REPO_ROOT / "results/a.nc", REPO_ROOT / "results/em.nc", REPO_ROOT / "results/v.nc"}
    )
    # Clearing the caches (to refit) leaves the judge's scores: no refit rebuilds them.
    from runconfig import refit_caches

    with_judge = {**runs, "judge": {"cache": "results/judge.json"}}
    assert REPO_ROOT / "results/judge.json" in configured_caches(with_judge)
    assert refit_caches(with_judge) == got
    assert not any("judge" in p.name for p in refit_caches())
    # The real runs.toml includes the variants cache.
    assert REPO_ROOT / "results/joint_ogle_variants.nc" in configured_caches()
