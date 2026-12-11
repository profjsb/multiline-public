"""Tests for the paper-number tooling (runs.toml, macro rendering, invariants)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "figures_and_tables"))

from runconfig import fmt, fmt_int, load_run, load_runs, render_macros  # noqa: E402


def _is_lfs_pointer(path: Path) -> bool:
    return path.exists() and path.read_bytes()[:40].startswith(b"version https://git-lfs")


def test_runs_toml_has_every_analysis():
    runs = load_runs()
    assert {"fig2", "fig3_4", "fig5", "lmc_smc"} <= set(runs)
    for name, cfg in runs.items():
        assert "cache" in cfg, f"{name} has no cache path"


def test_load_run_unknown_raises():
    with pytest.raises(KeyError):
        load_run("no_such_run")


def test_fmt_int_uses_latex_thousands_separator():
    assert fmt_int(10000) == "10{,}000"
    assert fmt_int(750) == "750"


def test_fmt_negative_uses_math_minus():
    assert fmt(-0.1234, 3) == "\\ensuremath{-}0.123"
    assert fmt(0.4747, 3) == "0.475"


def test_render_macros_sorted_and_valid():
    text = render_macros({"bMacro": "2", "aMacro": "1"}, "header line")
    lines = [line for line in text.splitlines() if line.startswith("\\newcommand")]
    assert lines == ["\\newcommand{\\aMacro}{1}", "\\newcommand{\\bMacro}{2}"]
    assert "DO NOT EDIT" in text


@pytest.mark.parametrize("bad", ["has1digit", "under_score", ""])
def test_render_macros_rejects_invalid_names(bad):
    with pytest.raises(ValueError):
        render_macros({bad: "x"}, "h")


def test_match_components_recovers_permutation():
    from generate_paper_numbers import match_components

    truth = np.array([[1.0, 0.5], [3.0, -1.0], [5.0, 2.0]])
    est = truth[[2, 0, 1]] + 0.01
    ei, ti = match_components(est, truth)
    assert np.allclose(est[ei] - 0.01, truth[ti])


def test_geweke_z_is_small_for_stationary_noise():
    from generate_paper_numbers import geweke_z

    rng = np.random.default_rng(0)
    assert abs(geweke_z(rng.normal(size=20000))) < 4


@pytest.mark.slow
def test_paper_consistency_against_caches():
    """End-to-end check; needs the Git LFS caches (skipped without them)."""
    _caches_or_skip()
    sys.path.insert(0, str(REPO / "scripts"))
    from check_paper_consistency import main

    assert main() == 0


def test_relabel_by_prediction_undoes_label_switching():
    from generate_paper_numbers import relabel_by_prediction

    a = np.array([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    b = np.array([[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]])
    ra, rb = relabel_by_prediction(a, b, x_ref=1.0)
    assert np.allclose(ra, [[0.0, 1.0]] * 3)
    assert np.allclose(rb, 0.5)


def test_check_trace_flags_constant_and_nonfinite():
    from generate_paper_numbers import Report, check_trace

    rep = Report()
    check_trace(rep, "const", np.full(500, 0.47))
    assert any("constant" in f for f in rep.failures)

    rep = Report()
    check_trace(rep, "nan", np.r_[np.random.default_rng(1).normal(size=499), np.nan])
    assert any("non-finite" in f for f in rep.failures)

    rep = Report()
    check_trace(rep, "ok", np.random.default_rng(2).normal(size=2000))
    assert rep.failures == []


def test_strip_comments_ignores_commented_input():
    sys.path.insert(0, str(REPO / "scripts"))
    from check_paper_consistency import strip_comments

    text = "% \\input{generated/numbers}\nkeep 50\\% here % drop\n"
    out = strip_comments(text)
    assert "\\input" not in out
    assert "keep 50\\% here" in out
    assert "drop" not in out


def test_geweke_z_undefined_for_constant_trace():
    from generate_paper_numbers import geweke_z

    assert np.isnan(geweke_z(np.full(1000, 3.0)))


def test_geweke_z_accounts_for_autocorrelation():
    """An AR(1) chain must not look non-stationary just because it is correlated."""
    from generate_paper_numbers import geweke_z

    rng = np.random.default_rng(3)
    x = np.zeros(20000)
    for i in range(1, len(x)):
        x[i] = 0.95 * x[i - 1] + rng.normal()
    assert abs(geweke_z(x)) < 4


def _caches_or_skip():
    from runconfig import configured_caches

    caches = configured_caches()  # every cache, EM caches included
    if any(not p.exists() or _is_lfs_pointer(p) for p in caches):
        pytest.skip("result caches not available (run `git lfs pull`)")


@pytest.mark.slow
def test_sample_size_mismatch_is_reported(monkeypatch):
    """A cache fitted to a different number of observations must fail."""
    _caches_or_skip()
    import generate_paper_numbers as gpn

    runs = load_runs()
    rep = gpn.Report()
    gpn.fig2_numbers({**runs["fig2"], "n": runs["fig2"]["n"] + 10}, rep)
    assert any("fig2: cache n_obs" in f for f in rep.failures)

    real_read_csv = gpn.pd.read_csv
    data_path = str(REPO / runs["fig3_4"]["data"])

    def short_read_csv(path, *args, **kwargs):
        df = real_read_csv(path, *args, **kwargs)
        return df.iloc[:-5] if str(path) == data_path else df

    monkeypatch.setattr(gpn.pd, "read_csv", short_read_csv)
    rep = gpn.Report()
    gpn.fig34_numbers(runs["fig3_4"], rep)
    assert any("fig3_4: MCMC cache n_obs" in f for f in rep.failures)
    assert any("fig3_4: EM cache n_obs" in f for f in rep.failures)


def test_provenance_detects_changed_input(tmp_path, monkeypatch):
    import runconfig

    sys.path.insert(0, str(REPO / "scripts"))
    import check_paper_consistency as cpc

    monkeypatch.setattr(runconfig, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(cpc, "REPO", tmp_path)
    data = tmp_path / "input.txt"
    data.write_text("one")
    fig = tmp_path / "fig.pdf"
    fig.write_text("pdf")
    monkeypatch.setattr(cpc, "figure_inputs", lambda f: [data])
    runconfig.write_provenance(fig, [data])
    assert cpc.check_provenance("fig.pdf", fig) == []
    fig.write_text("a different render")
    assert any("does not match" in p for p in cpc.check_provenance("fig.pdf", fig))
    runconfig.write_provenance(fig, [data])
    data.write_text("two")
    assert any("stale" in p for p in cpc.check_provenance("fig.pdf", fig))
    runconfig.provenance_path(fig).unlink()
    assert any("no provenance" in p for p in cpc.check_provenance("fig.pdf", fig))


def test_provenance_requires_configured_inputs(tmp_path, monkeypatch):
    """A record of superseded inputs fails even if those files are unchanged."""
    import runconfig

    sys.path.insert(0, str(REPO / "scripts"))
    import check_paper_consistency as cpc

    monkeypatch.setattr(runconfig, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(cpc, "REPO", tmp_path)
    old, new = tmp_path / "old.nc", tmp_path / "new.nc"
    old.write_text("old")
    new.write_text("new")
    fig = tmp_path / "fig2_mcmc_two_line.pdf"
    fig.write_text("pdf")
    monkeypatch.setattr(runconfig, "figure_inputs", lambda f: [new])
    monkeypatch.setattr(cpc, "figure_inputs", lambda f: [new])
    runconfig.write_provenance(fig, [old])
    assert any("configured inputs" in p for p in cpc.check_provenance("f", fig))
    runconfig.write_provenance(fig)
    assert cpc.check_provenance("f", fig) == []


def test_provenance_detects_changed_run_setting(tmp_path, monkeypatch):
    """A figure that draws a runs.toml value is stale when that value changes."""
    import runconfig

    sys.path.insert(0, str(REPO / "scripts"))
    import check_paper_consistency as cpc

    monkeypatch.setattr(runconfig, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(cpc, "REPO", tmp_path)
    data = tmp_path / "input.nc"
    data.write_text("cache")
    monkeypatch.setattr(runconfig, "figure_inputs", lambda f, runs=None: [data])
    monkeypatch.setattr(cpc, "figure_inputs", lambda f: [data])
    fig = tmp_path / "fig7_cepheid_distance.pdf"
    fig.write_text("pdf")
    runs = load_runs()
    runconfig.write_provenance(fig, snapshot=runconfig.provenance_snapshot(fig, runs))
    assert cpc.check_provenance(fig.name, fig) == []
    # The renderer must say what it drew.
    with pytest.raises(ValueError, match="provenance_snapshot"):
        runconfig.write_provenance(fig)

    # runs.toml edited while the figure was being rendered: the record holds
    # the values the renderer loaded, so the figure is stale.
    edited = {**runs, "lmc_smc": {**runs["lmc_smc"], "lit_delta_mu_err": 0.03}}
    snapshot = runconfig.provenance_snapshot(fig, runs)
    monkeypatch.setattr(runconfig, "load_runs", lambda: edited)
    runconfig.write_provenance(fig, snapshot=snapshot)
    problems = cpc.check_provenance(fig.name, fig)
    assert len(problems) == 1 and "lmc_smc.lit_delta_mu_err" in problems[0]
    # Rendered again with the edited settings, it is current.
    runconfig.write_provenance(fig, snapshot=runconfig.provenance_snapshot(fig, edited))
    assert cpc.check_provenance(fig.name, fig) == []

    # An input replaced while the figure was being rendered: no record is written.
    snapshot = runconfig.provenance_snapshot(fig, edited)
    before = runconfig.provenance_path(fig).read_text()
    data.write_text("a different cache")
    with pytest.raises(RuntimeError, match="input.nc changed while"):
        runconfig.write_provenance(fig, snapshot=snapshot)
    assert runconfig.provenance_path(fig).read_text() == before
    assert any("stale" in problem for problem in cpc.check_provenance(fig.name, fig))
    data.write_text("cache")

    # A record without the settings (rendered before they were recorded) fails.
    record = runconfig.provenance_path(fig)
    payload = json.loads(record.read_text())
    del payload["settings"]
    record.write_text(json.dumps(payload))
    assert any("settings" in problem for problem in cpc.check_provenance(fig.name, fig))


def test_snapshot_inputs_come_from_the_renderers_settings():
    """The snapshot hashes the files the renderer's settings name, not runs.toml's."""
    import runconfig

    runs = load_runs()
    moved = {**runs, "cepheids": {**runs["cepheids"], "cache": runs["lmc_smc"]["cache"]}}
    current = runconfig.figure_inputs("fig7_cepheid_distance")
    other = runconfig.figure_inputs("fig7_cepheid_distance", moved)
    assert REPO / runs["cepheids"]["cache"] in current
    assert REPO / runs["cepheids"]["cache"] not in other


@pytest.mark.parametrize(
    ("script", "figure", "tables"),
    [
        ("generate_figure6.py", "fig6_lmc_smc_distance", {"CFG": "lmc_smc"}),
        ("generate_figure7.py", "fig7_cepheid_distance", {"CFG": "cepheids", "LPV": "lmc_smc"}),
    ],
)
def test_figure_scripts_read_only_recorded_run_settings(script, figure, tables):
    """Every runs.toml key a figure script reads is a recorded input or setting."""
    import re

    import runconfig

    source = (REPO / "figures_and_tables" / script).read_text()
    inputs, _ = runconfig._FIGURE_INPUTS[figure]
    settings = runconfig._FIGURE_SETTINGS[figure]
    read = re.findall(r'\b(CFG|LPV)\[f?"([^"]+)"\]', source)
    assert read
    for name, key in read:
        table = tables[name]
        recorded = set(inputs.get(table, ())) | set(settings.get(table, ()))
        # f-string keys (data_{name}, regions_{gal}) are recorded per galaxy.
        prefix = key.split("{")[0]
        assert any(k == key or ("{" in key and k.startswith(prefix)) for k in recorded), (
            script,
            name,
            key,
        )


def test_every_paper_figure_has_configured_inputs():
    import runconfig

    # Result caches may be missing before `make figures` rebuilds them; the
    # consistency check after regeneration requires them. Everything else
    # (data, truth tables, region files) must exist now.
    caches = set(runconfig.configured_caches())
    for fig in (REPO / "writeup" / "figures").glob("fig*.pdf"):
        inputs = runconfig.figure_inputs(fig)
        assert inputs, fig.name
        assert all(p.is_file() for p in inputs if p not in caches), fig.name


def test_unmapped_figure_and_wrapped_include(tmp_path, monkeypatch):
    import runconfig

    sys.path.insert(0, str(REPO / "scripts"))
    import check_paper_consistency as cpc

    monkeypatch.setattr(runconfig, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(cpc, "REPO", tmp_path)
    fig = tmp_path / "renamed.pdf"
    fig.write_text("pdf")
    runconfig.write_provenance(fig, [])
    assert any("no entry" in p for p in cpc.check_provenance("renamed.pdf", fig))
    wrapped = "\\includegraphics[width=1in]\n  {\n ../elsewhere/x.pdf }"
    assert cpc.INCLUDE_RE.findall(wrapped) == ["../elsewhere/x.pdf"]
    assert cpc.INCLUDE_RE.findall("\\includegraphics*{a.pdf}") == ["a.pdf"]


def test_variant_rhat_flags_disagreeing_chains():
    from generate_paper_numbers import variant_rhat

    # Agreeing chains: R-hat ~ 1.
    r = variant_rhat(np.array([[0.4740, 0.4741]]), np.array([0.0023]), 1000)
    assert r[0] < 1.01
    # Two chains stuck at different values: within-chain variance ~ 0.
    r = variant_rhat(np.array([[0.40, 0.50]]), np.array([0.05]), 1000)
    assert not r[0] < 1.05


def test_variant_rhat_matches_classical_rhat():
    from generate_paper_numbers import variant_rhat

    rng = np.random.default_rng(0)
    n = 1000
    chains = np.stack([rng.normal(0.0, 1.0, n), rng.normal(0.5, 1.0, n)])
    W = chains.var(axis=1, ddof=1).mean()
    B = n * chains.mean(axis=1).var(ddof=1)
    classical = np.sqrt(((n - 1) / n * W + B / n) / W)
    got = variant_rhat(chains.mean(axis=1)[None], np.array([chains.std(ddof=1)]), n)
    assert got[0] == pytest.approx(classical, rel=1e-10)


def test_check_settings_compares_integers_exactly():
    from generate_paper_numbers import Report, check_settings

    rep = Report()
    check_settings(
        rep, "x", {"setting_seed": 20251203, "setting_nu": 5.0}, {"seed": 20251204, "nu": 5.0}
    )
    assert len(rep.failures) == 1 and "seed" in rep.failures[0]


def test_check_settings_gaussian_nu():
    from generate_paper_numbers import Report, check_settings

    rep = Report()
    check_settings(rep, "x", {"setting_nu": "none"}, {"nu": 0})
    check_settings(rep, "y", {"setting_nu": 5.0}, {"nu": 0})
    check_settings(rep, "z", {"setting_nu": 5.0}, {"nu": 5})
    check_settings(rep, "w", {"setting_nu": 0}, {"nu": 0})  # coverage cache
    check_settings(rep, "v", {}, {"nu": 0})  # missing attribute
    assert [f[:2] for f in rep.failures] == ["y:", "v:"]


def test_read_table_parses_floats_exactly(tmp_path):
    """Fingerprints must not depend on the platform's CSV float parser."""
    from runconfig import read_table

    vals = ["2.9202267893583613", "11.048276665964833", "0.09494509478774639", "0.1"]
    path = tmp_path / "t.csv"
    path.write_text("v\n" + "\n".join(vals) + "\n")
    assert read_table(path)["v"].tolist() == [float(v) for v in vals]


def test_judge_numbers_report_a_dataset_without_a_consensus(tmp_path):
    """Scores of a dataset whose runs all ended without a proposal are reported, not a crash."""
    import generate_paper_numbers as gen

    cfg = load_run("judge")
    scores = json.loads((REPO / cfg["cache"]).read_text())
    whole = gen.Report()
    gen.judge_numbers(cfg, whole)
    assert whole.failures == []
    one = scores["simulations"]["bulk_only_r3"]
    del one["consensus"]
    one["n_usable"], one["k_votes"] = 0, {}
    path = tmp_path / "scores.json"
    path.write_text(json.dumps(scores))
    rep = gen.Report()
    gen.judge_numbers({**cfg, "cache": str(path)}, rep)
    assert (
        "judge: bulk_only_r3 has no consensus (no run returned a usable proposal)" in rep.failures
    )
    assert "judge: the text says every run returned a proposal" in rep.failures

    # A comparison of EM on a dataset the text does not count (an inseparable
    # pair whose consensus happened to have both lines) is not counted either.
    scores = json.loads((REPO / cfg["cache"]).read_text())
    scores["simulations"]["parallel_2sigma_r0"]["consensus"]["em"] = {"log_lik_gap": 0.0}
    path.write_text(json.dumps(scores))
    rep = gen.Report()
    gen.judge_numbers({**cfg, "cache": str(path)}, rep)
    assert rep.failures == [] and rep.macros["judgeEmN"] == whole.macros["judgeEmN"]
    # One the text does count that was not made is named.
    del scores["simulations"]["one_line_r0"]["consensus"]["em"]
    path.write_text(json.dumps(scores))
    rep = gen.Report()
    gen.judge_numbers({**cfg, "cache": str(path)}, rep)
    assert "judge: EM comparison of one_line_r0 was not made: missing" in rep.failures

    # Scores made by scoring code that has changed since are named.
    scores = json.loads((REPO / cfg["cache"]).read_text())
    scores["code_sha256"]["multiline/judge/consensus.py"] = "of another version"
    path.write_text(json.dumps(scores))
    rep = gen.Report()
    gen.judge_numbers({**cfg, "cache": str(path)}, rep)
    (failure,) = rep.failures
    assert "scoring code changed since the scores were made (multiline/judge/consensus.py)" in (
        failure
    )

    # Scores of simulations that the code no longer makes are named.
    scores = json.loads((REPO / cfg["cache"]).read_text())
    scores["simulations"]["one_line_r2"]["inputs_sha256"] = "of other points"
    del scores["simulations"]["crossing_r0"]["inputs_sha256"]
    path.write_text(json.dumps(scores))
    rep = gen.Report()
    gen.judge_numbers({**cfg, "cache": str(path)}, rep)
    (failure,) = rep.failures
    assert "simulations changed since they were scored (one_line_r2, crossing_r0)" in failure


def test_main_writes_nothing_when_an_invariant_fails(tmp_path, monkeypatch):
    """A failed check leaves the generated files untouched unless --no-check."""
    import generate_paper_numbers as gen

    rep = gen.Report(macros={"someNumber": "1"}, failures=["a broken invariant"])
    monkeypatch.setattr(gen, "compute_all", lambda: rep)

    assert gen.main(["--outdir", str(tmp_path)]) == 1
    assert list(tmp_path.iterdir()) == []

    assert gen.main(["--outdir", str(tmp_path), "--no-check"]) == 0
    assert any(tmp_path.iterdir())

    rep.failures.clear()
    assert gen.main(["--outdir", str(tmp_path)]) == 0


def test_main_writes_nothing_after_a_fatal_failure_even_with_no_check(tmp_path, monkeypatch):
    """A failure that leaves macros undefined cannot be overridden."""
    import generate_paper_numbers as gen

    rep = gen.Report(macros={"someNumber": "1"}, fatal=["a cache lacks rows"])
    monkeypatch.setattr(gen, "compute_all", lambda: rep)
    assert gen.main(["--outdir", str(tmp_path), "--no-check"]) == 1
    assert list(tmp_path.iterdir()) == []


def test_incomplete_scan_cache_is_fatal(tmp_path, monkeypatch):
    """A K in runs.toml that the scan cache lacks stops the generator with instructions."""
    import generate_paper_numbers as gen

    _caches_or_skip()
    cfg = dict(load_run("lmc_smc_ungated"))
    cfg["K"] = [*cfg["K"], max(cfg["K"]) + 1]
    rep = gen.Report()
    gen.ungated_numbers(cfg, load_run("lmc_smc"), rep)
    assert any("rerun" in msg and "ungated_ogle_scan.py" in msg for msg in rep.fatal)
    assert not any(name.startswith("ung") for name in rep.macros)


@pytest.mark.parametrize(
    ("straight", "quadratic", "n_failures"),
    [
        ((0.18, 0.70), (0.74, 0.96), 0),  # the committed study
        ((0.18, 0.70), (1.00, 1.00), 1),  # quadratic over-covers at 68%
        ((0.18, 0.70), (0.40, 0.96), 1),  # quadratic under-covers at 68%
        ((0.18, 0.70), (0.74, 0.80), 1),  # quadratic under-covers at 95%
        ((0.60, 0.70), (0.74, 0.96), 1),  # straight is within range at 68%
        ((0.18, 0.92), (0.74, 0.96), 1),  # straight is within range at 95%
    ],
)
def test_curved_coverage_bounds(straight, quadratic, n_failures):
    import generate_paper_numbers as gen

    rep = gen.Report()
    gen.check_curved_coverage(rep, 50, {"straight": straight, "quadratic": quadratic})
    assert len(rep.failures) == n_failures


def test_figure_inputs_span_several_run_tables():
    """Figure 7 records the Cepheid caches and data and the LPV caches it compares with."""
    import runconfig

    runs = load_runs()
    inputs = {
        p.relative_to(REPO).as_posix() for p in runconfig.figure_inputs("fig7_cepheid_distance")
    }
    assert inputs == {
        runs["cepheids"]["cache"],
        runs["cepheids"]["variants_cache"],
        runs["cepheids"]["data_lmc"],
        runs["cepheids"]["data_smc"],
        runs["lmc_smc"]["cache"],
        runs["lmc_smc"]["variants_cache"],
    }


def test_figure_8_inputs_are_both_fits_and_the_literature_table():
    import runconfig

    runs = load_runs()
    inputs = {
        p.relative_to(REPO).as_posix() for p in runconfig.figure_inputs("fig8_tracer_comparison")
    }
    assert inputs == {
        runs["cepheids"]["cache"],
        runs["cepheids"]["variants_cache"],
        runs["lmc_smc"]["cache"],
        runs["lmc_smc"]["variants_cache"],
        "data/literature_delta_mu.toml",
    }


def test_literature_table_rows_are_complete_and_cited():
    """Every published offset has a value, the uncertainty its paper prints and a BibTeX entry."""
    import generate_paper_numbers as gen

    rows = gen.load_literature()
    rep = gen.Report()
    gen.check_literature(rep, rows)
    assert rep.failures == []
    assert rows[0]["tracer"] == "Eclipsing binaries"
    assert all(0.3 < r["value"] < 0.7 and 0 < r["err"] < 0.1 for r in rows)
    bad = gen.Report()
    gen.check_literature(bad, [{**rows[0], "key": "NoSuchPaper2099"}, {"tracer": "x"}])
    assert len(bad.failures) == 3  # missing entry; incomplete row and its missing entry


def test_figure_8_orders_rows_by_tracer_with_this_work_last():
    sys.path.insert(0, str(REPO / "figures_and_tables"))
    import generate_figure8 as fig8

    rows = [
        {"tracer": "A", "label": "a1", "value": 0.5, "err": 0.01},
        {"tracer": "B", "label": "b1", "value": 0.4, "err": 0.02},
        {"tracer": "A", "label": "a2", "value": 0.6, "err": 0.03},
    ]
    out = fig8.entries(rows, [("B", "ours", 0.45, 0.05)])
    assert [(t, label, mine) for t, label, _, _, mine in out] == [
        ("A", "a1", False),
        ("A", "a2", False),
        ("B", "b1", False),
        ("B", "ours", True),
    ]


def test_render_lock_excludes_a_second_render_of_the_same_figure(tmp_path):
    """Overlapping renders of one figure must not interleave their PDF and record."""
    import runconfig

    fig = tmp_path / "fig.pdf"
    # The lock sits beside the figure, whatever the temporary directory is.
    assert runconfig.render_lock_path(fig) == tmp_path / ".fig.lock"
    assert (
        runconfig.render_lock_path("fig7_cepheid_distance")
        == REPO / "writeup" / "figures" / ".fig7_cepheid_distance.lock"
    )
    with (
        runconfig.render_lock(fig),
        pytest.raises(BlockingIOError),
        runconfig.render_lock(fig, blocking=False),
    ):
        pass
    with runconfig.render_lock(tmp_path / "other.pdf"), runconfig.render_lock(fig, blocking=False):
        pass  # released afterwards; another figure's lock does not interfere

    calls = []

    @runconfig.render_locked(fig)
    def main():
        with pytest.raises(BlockingIOError), runconfig.render_lock(fig, blocking=False):
            pass
        calls.append(1)

    main()
    assert calls == [1]


def test_cited_keys_ignore_comments_and_split_key_lists():
    import generate_paper_numbers as gen

    tex = "\n".join(
        [
            r"See \citet{A2001} and \citep[e.g.][Sec. 2]{B2002, C2003}.",
            r"% \citep{Hidden2004}",
            r"Half a line \citealt{D2005} % and \cite{Hidden2006}",
            r"A literal 5\% then \cite*{E2007}; the text mentions F2008 only.",
        ]
    )
    assert gen.cited_keys(tex) == {"A2001", "B2002", "C2003", "D2005", "E2007"}


def test_cited_keys_accept_line_breaks_and_aastex_aliases():
    import generate_paper_numbers as gen

    tex = "\n".join(
        [
            r"\citep",
            r"  {A2001}, \citet [see][]",
            r"{B2002}, \textcite{C2003} and \onlinecite{D2004}.",
        ]
    )
    assert gen.cited_keys(tex) == {"A2001", "B2002", "C2003", "D2004"}


def test_figure_8_draws_total_uncertainties_and_the_benchmark_row(monkeypatch):
    sys.path.insert(0, str(REPO / "figures_and_tables"))
    import generate_figure8 as fig8
    import generate_paper_numbers as gen

    # Distinct statistical and total uncertainties: the totals are drawn.
    monkeypatch.setattr(fig8, "lpv_result", lambda cfg: (0.40, 0.01, 0.05))
    monkeypatch.setattr(fig8, "cepheid_result", lambda cfg: (0.50, 0.02, 0.07))
    ours = fig8.our_results({}, {})
    assert [(tracer, value, err) for tracer, _, value, err in ours] == [
        ("Classical Cepheids", 0.50, 0.07),
        ("Long-period variables", 0.40, 0.05),
    ]
    rows = gen.load_literature()
    fig, ax = fig8.draw(rows, ours, rows[0])
    items = fig8.entries(rows, ours)
    assert len(ax.containers) == len(items)
    for container, (_, _, value, err, _) in zip(ax.containers, items, strict=True):
        (low, _), (high, _) = container[2][0].get_segments()[0]
        assert low == pytest.approx(value - err) and high == pytest.approx(value + err)
    plt = sys.modules["matplotlib.pyplot"]
    plt.close(fig)

    # The band must be the benchmark of runs.toml: another first row is refused.
    lit = load_runs()["lmc_smc"]["lit_delta_mu"]
    assert gen.literature_benchmark(rows, lit) is rows[0]
    with pytest.raises(ValueError, match="first row"):
        gen.literature_benchmark([rows[1], rows[0], *rows[2:]], lit)
    with pytest.raises(ValueError, match="first row"):
        gen.literature_benchmark(rows, lit + 0.01)
    with pytest.raises(ValueError, match="first row"):
        gen.literature_benchmark([{k: v for k, v in rows[0].items() if k != "err"}], lit)


def test_tracer_numbers_stop_on_a_missing_or_incomplete_row(monkeypatch):
    """A row the text needs, or one that cannot be read, writes no file."""
    import generate_paper_numbers as gen

    runs = load_runs()
    rows = gen.load_literature()
    for bad in (
        [r for r in rows if r["key"] != "Tabur2010"],
        [{k: v for k, v in r.items() if k != "key"} if i == 5 else r for i, r in enumerate(rows)],
        [rows[1], rows[0], *rows[2:]],
    ):
        monkeypatch.setattr(gen, "load_literature", lambda bad=bad: bad)
        rep = gen.Report()
        gen.tracer_numbers(runs["lmc_smc"], runs["cepheids"], rep)
        assert len(rep.fatal) == 1 and not rep.macros


def test_cepheid_numbers_stop_without_the_quoted_cepheid_row(monkeypatch):
    """The text quotes the OGLE-II Cepheid value: without its row no file is written.

    Reads the Cepheid caches (skipped without them).
    """
    _caches_or_skip()
    import generate_paper_numbers as gen

    runs = load_runs()
    quoted = ("Classical Cepheids", "1999AcA....49..201U")
    rows = [r for r in gen.load_literature() if (r["tracer"], r["key"]) != quoted]
    monkeypatch.setattr(gen, "load_literature", lambda: rows)
    rep = gen.Report()
    gen.cepheid_numbers(runs["cepheids"], runs["lmc_smc"], rep)
    assert any(quoted[1] in msg for msg in rep.fatal)
    assert "cepPubWesenheit" not in rep.macros


def test_section_records_the_files_each_value_was_read_from(tmp_path):
    """provenance.csv: a section's macros and tables carry the files it read via _path."""
    import csv

    import generate_paper_numbers as gen

    def section(cfg, rep):
        gen._path(cfg["cache"])
        rep.macros["fooValue"] = "1.5"
        rep.tables["foo_rows.tex"] = "a & b \\\\\n"

    def other(cfg, rep):
        rep.macros["barValue"] = "2"

    rep = gen.Report()
    gen._section(rep, section, {"cache": "data/literature_delta_mu.toml"})
    gen._section(rep, other, {})
    assert gen._READ is None
    assert rep.sources[("macro", "fooValue")] == (
        "section",
        ("data/literature_delta_mu.toml", gen.RUNS_REL),
    )
    assert rep.sources[("table", "foo_rows.tex")][1] == rep.sources[("macro", "fooValue")][1]
    assert rep.sources[("macro", "barValue")] == ("other", (gen.RUNS_REL,))

    rows = list(csv.DictReader(gen.render_provenance(rep, tmp_path).splitlines()))
    assert tuple(rows[0]) == gen.PROVENANCE_COLUMNS
    foo = [r for r in rows if r["name"] == "fooValue"]
    assert {r["source"] for r in foo} == {"data/literature_delta_mu.toml", gen.RUNS_REL}
    assert all(r["value"] == "1.5" and r["code"].endswith("::section") for r in foo)
    toml = next(r for r in foo if r["source"] == "data/literature_delta_mu.toml")
    assert toml["source_sha256"] == gen.sha256_file(REPO / "data" / "literature_delta_mu.toml")


def test_provenance_skips_hidden_files_in_a_directory_source(tmp_path, monkeypatch):
    import generate_paper_numbers as gen

    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "run0.json").write_text("{}")
    monkeypatch.setattr(gen, "REPO_ROOT", tmp_path)
    before = gen.source_sha256("d")
    (tmp_path / "d" / ".DS_Store").write_text("junk")
    assert gen.source_sha256("d") == before
    (tmp_path / "d" / "run1.json").write_text("{}")
    assert gen.source_sha256("d") != before


def test_every_paper_figure_has_a_rendering_script():
    import generate_paper_numbers as gen
    from runconfig import _FIGURE_INPUTS

    assert set(gen.FIGURE_SCRIPTS) == set(_FIGURE_INPUTS)
    for script in gen.FIGURE_SCRIPTS.values():
        assert (REPO / script).is_file(), script
