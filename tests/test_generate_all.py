"""The regeneration driver: which cache-validating fits a run invokes."""

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "figures_and_tables"))

import generate_all  # noqa: E402


@pytest.fixture
def driver(monkeypatch, tmp_path):
    """generate_all.main with every subprocess and cache check replaced.

    Returns ``run(argv, failing=(), missing=(), answer="n", absent=())``: the
    exit code and the names of the scripts the run would have executed, in
    order. ``missing`` maps numbers-only scripts to missing cache paths;
    ``absent`` names missing prerequisite caches (keys of
    ``configured_caches``); ``answer`` is the reply to the confirmation prompt.
    """

    # The driver looks for a cache again after building it: point it at
    # files that exist here, so the tests do not depend on the checkout's
    # caches.
    caches = {name: tmp_path / f"{name}.nc" for name in generate_all.configured_caches()}
    for path in caches.values():
        path.touch()
    monkeypatch.setattr(generate_all, "configured_caches", lambda: caches)

    def run(argv, failing=(), missing=(), answer="n", absent=()):
        ran = []
        run.preflight = []  # the cache lists checked for Git LFS pointers

        def fake_run_script(script_path, description, cwd=None, args=()):
            ran.append(Path(script_path).name)
            return Path(script_path).name not in failing

        monkeypatch.setattr(generate_all, "run_script", fake_run_script)
        monkeypatch.setattr(
            generate_all, "require_real_caches", lambda paths=None: run.preflight.append(paths)
        )
        monkeypatch.setattr(
            generate_all,
            "check_prerequisites",
            lambda root: {name: Path(f"results/{name}.nc") for name in absent},
        )
        monkeypatch.setattr(generate_all, "ensure_v8_em", lambda root: True)
        monkeypatch.setattr(generate_all, "missing_numbers_only_caches", lambda: dict(missing))
        monkeypatch.setattr("builtins.input", lambda prompt="": answer)
        monkeypatch.setattr(sys, "argv", ["generate_all.py", *argv])
        return generate_all.main(), ran

    return run


def test_full_run_validates_the_numbers_only_caches(driver):
    code, ran = driver([])
    assert code == 0
    for script in generate_all.NUMBERS_ONLY_FITS:
        assert script in ran
        # After the figure fits, before any figure is drawn.
        assert ran.index(script) > ran.index("fit_ogle_joint.py")
        assert ran.index(script) < ran.index("generate_figure2.py")


def test_single_figure_run_leaves_the_numbers_only_caches_alone(driver):
    code, ran = driver(["--figure", "6"])
    assert code == 0
    assert "fit_ogle_joint.py" in ran
    assert not set(generate_all.NUMBERS_ONLY_FITS) & set(ran)


def test_figure_5_alone_does_not_start_the_coverage_studies(driver):
    code, ran = driver(["--figure", "5"])
    assert code == 0
    assert "fit_v8_joint.py" in ran and "generate_figure5.py" in ran
    assert "coverage_v8_joint.py" in generate_all.NUMBERS_ONLY_FITS
    assert "coverage_v8_joint.py" not in ran


def test_failed_numbers_only_fit_stops_the_run(driver):
    code, ran = driver([], failing=generate_all.NUMBERS_ONLY_FITS)
    assert code == 1
    assert not [name for name in ran if name.startswith("generate_figure")]


MISSING = {"coverage_v8_joint.py": [Path("results/joint_v8_coverage.nc")]}


def test_missing_numbers_only_cache_is_confirmed_before_it_is_built(driver):
    """A full run asks before building a missing numbers-only cache."""
    code, ran = driver([], missing=MISSING, answer="n")
    assert code == 1  # declined: the numbers cannot be generated
    assert not set(generate_all.NUMBERS_ONLY_FITS) & set(ran)
    assert "generate_figure2.py" in ran  # the figures are still drawn

    code, ran = driver([], missing=MISSING, answer="y")
    assert code == 0 and set(generate_all.NUMBERS_ONLY_FITS) <= set(ran)

    code, ran = driver(["--yes"], missing=MISSING, answer="n")
    assert code == 0 and set(generate_all.NUMBERS_ONLY_FITS) <= set(ran)


def test_single_figure_run_does_not_ask_about_numbers_only_caches(driver):
    code, ran = driver(["--figure", "2"], missing=MISSING, answer="n")
    assert code == 0 and ran == ["generate_figure2.py"]


def test_figure_7_validates_the_cepheid_fit_and_draws_it(driver):
    code, ran = driver(["--figure", "7"])
    # The LPV fit is validated too: Figure 7 draws its result.
    assert code == 0
    assert ran == ["fit_ogle_joint.py", "fit_cepheid_joint.py", "generate_figure7.py"]
    # Figure 7 also draws the LPV result: its cache preflight covers those caches.
    runs = generate_all.load_runs()
    wanted = {str(p) for p in generate_all.caches_for([7])}
    for table, key in (("cepheids", "cache"), ("lmc_smc", "cache"), ("lmc_smc", "variants_cache")):
        assert str(generate_all.REPO_ROOT / runs[table][key]) in wanted


def test_figure_7_needs_the_lpv_fit(driver):
    """A missing LPV cache is built before Figure 7, or Figure 7 is skipped."""
    code, ran = driver(["--figure", "7", "--yes"], absent=["fig6_variants"])
    assert code == 0
    # Built once, by the cache-aware fit script, before the Cepheid fit.
    assert ran == ["fit_ogle_joint.py", "fit_cepheid_joint.py", "generate_figure7.py"]

    code, ran = driver(["--figure", "7"], absent=["fig6_variants"], answer="n")
    assert code == 1 and ran == []  # declined: neither validated nor drawn

    # The Table 3 conditional fit is not a prerequisite of a single figure.
    code, ran = driver(["--figure", "7"], absent=["fig6_conditional"], answer="n")
    assert code == 0 and "fit_distance_modulus_mcmc_cached.py" not in ran


def test_declining_the_conditional_fit_stops_the_numbers_not_a_figure(driver):
    """The conditional-offset cache feeds Table 3 only: every figure is still drawn."""
    code, ran = driver([], absent=["fig6_conditional"], answer="n")
    assert code == 1  # the numbers cannot be generated
    assert "fit_distance_modulus_mcmc_cached.py" not in ran
    assert {"generate_figure6.py", "generate_figure7.py"} <= set(ran)
    assert not set(generate_all.NUMBERS_ONLY_FITS) & set(ran)

    code, ran = driver([], absent=["fig6_conditional"], answer="y")
    assert code == 0 and "fit_distance_modulus_mcmc_cached.py" in ran


def test_declining_a_missing_lpv_cache_skips_figures_6_and_7_only(driver):
    code, ran = driver([], absent=["fig6_mcmc"], answer="n")
    assert code == 1
    drawn = {name for name in ran if name.startswith("generate_figure")}
    assert drawn == {"generate_figure2.py", "generate_figure3_and_4.py", "generate_figure5.py"}


def test_declining_a_missing_cepheid_cache_skips_figures_7_and_8_only(driver):
    code, ran = driver([], absent=["fig7_cepheids"], answer="n")
    assert code == 1
    drawn = {name for name in ran if name.startswith("generate_figure")}
    assert "generate_figure6.py" in drawn
    assert not {"generate_figure7.py", "generate_figure8.py"} & drawn


def test_full_run_validates_the_lpv_fit_once(driver):
    code, ran = driver([])
    assert code == 0 and ran.count("fit_ogle_joint.py") == 1


def test_skip_prerequisites_preflights_only_what_the_renderer_opens(driver):
    """Without fits, Figure 7 needs its four result caches, not the LPV EM starts."""
    runs = generate_all.load_runs()

    def path(table, key):
        return generate_all.REPO_ROOT / runs[table][key]

    em = {path("lmc_smc", "em_lmc_cache"), path("lmc_smc", "em_smc_cache")}
    results = {
        path("cepheids", "cache"),
        path("cepheids", "variants_cache"),
        path("lmc_smc", "cache"),
        path("lmc_smc", "variants_cache"),
    }
    code, ran = driver(["--figure", "7", "--skip-prerequisites"])
    assert code == 0 and ran == ["generate_figure7.py"]
    assert set(driver.preflight[0]) == results
    # When the driver validates the LPV fit, its EM starts are needed too.
    code, ran = driver(["--figure", "7"])
    assert results | em <= set(driver.preflight[0])


def test_figure_8_validates_both_fits_and_draws_it(driver):
    """Figure 8 draws the LPV and the Cepheid results: both fits are validated."""
    code, ran = driver(["--figure", "8"])
    assert code == 0
    assert ran == ["fit_ogle_joint.py", "fit_cepheid_joint.py", "generate_figure8.py"]
    code, ran = driver(["--figure", "8"], absent=["fig7_variants"], answer="n")
    assert code == 1 and ran == []
