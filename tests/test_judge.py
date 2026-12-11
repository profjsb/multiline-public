"""The visual judge: pictures, records, consensus, simulations and the API driver.

Nothing here touches the network: the driver's ``send`` is replaced by
scripted replies.
"""

import importlib.util
import json
import sys
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from multiline.judge.consensus import consensus, line_distance, match_lines, robust_sd
from multiline.judge.render import (
    BlindMap,
    data_box,
    panels_sha256,
    random_blind_map,
    render_panels,
)
from multiline.judge.schema import (
    PROPOSAL_SCHEMA,
    VERDICT_SCHEMA,
    Line,
    Proposal,
    RecordError,
    Trace,
    em_start,
    overlay_of,
    parse_proposal,
    parse_verdict,
    proposal_to_data,
    proposal_to_json,
    regions_document,
    trace_polygon,
)
from multiline.judge.sims import (
    MIN_SEPARATION,
    em_from_start,
    score_proposal,
    simulation_sha256,
    simulation_suite,
)

ROOT = Path(__file__).resolve().parent.parent


def load_script(name):
    path = ROOT / "experiments" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", path)
    module = importlib.util.module_from_spec(spec)
    saved = list(sys.path)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = saved
    return module


@pytest.fixture(scope="module")
def suite():
    """The first realization of each kind, by kind."""
    return {s.kind: s for s in simulation_suite(realizations=1)}


@pytest.fixture(scope="module")
def full_suite():
    return simulation_suite()


def shifted(proposal, dy=0.0, drop=None, extra=None):
    """A copy of a proposal moved up by dy, optionally without a line or with one more."""
    lines = []
    for ln in proposal.lines:
        if ln.label == drop:
            continue
        traces = tuple(
            Trace(t.panel, tuple((x, y + dy) for x, y in t.anchors), t.width_above, t.width_below)
            for t in ln.traces
        )
        lines.append(Line(ln.label, traces, ln.confidence))
    if extra is not None:
        lines.append(extra)
    return Proposal(tuple(lines), proposal.confidence)


# ---------------------------------------------------------------- blind map and pictures


def test_blind_map_round_trip_and_lines():
    bm = BlindMap(sx=3.0, tx=-7.0, sy=-0.5, ty=40.0)
    x, y = np.array([0.5, 1.5, 2.5]), np.array([10.0, 12.0, 15.0])
    u, v = bm.to_plot(x, y)
    xr, yr = bm.to_data(u, v)
    assert np.allclose(xr, x) and np.allclose(yr, y)
    # A line fitted in plot coordinates is the same line in data coordinates.
    a, b = 16.758, -4.197
    uu, vv = bm.to_plot(x, a + b * x)
    slope, intercept = np.polyfit(uu, vv, 1)
    assert np.allclose(bm.line_to_data(intercept, slope), (a, b))
    assert bm.flips_y and bm.height_to_data(1.0) == pytest.approx(2.0)
    assert BlindMap.from_dict(bm.to_dict()) == bm


def test_blind_map_rejects_degenerate_maps():
    with pytest.raises(ValueError):
        BlindMap(0.0, 0.0, 1.0, 0.0)
    with pytest.raises(ValueError):
        BlindMap(1.0, 0.0, 0.0, 0.0)


def test_random_blind_map_hides_scale_and_sometimes_flips():
    box = (0.4, 1.6, 9.0, 18.0)
    rng = np.random.default_rng(3)
    maps = [random_blind_map(rng, box) for _ in range(200)]
    flips = [m.flips_y for m in maps]
    assert 60 < sum(flips) < 140
    for m in maps:
        u_lo, u_hi, v_lo, v_hi = m.box_to_plot(box)
        assert 2.0 <= u_hi - u_lo <= 200.0 and 2.0 <= v_hi - v_lo <= 200.0
        assert -100.0 <= u_lo <= 100.0 and -100.0 <= v_lo <= 100.0


def test_render_is_a_png_and_repeatable(suite):
    sim = suite["four_lines_pair"]
    box = data_box(sim.panels)
    overlay = overlay_of(sim.truth_proposal())
    for kind in ("density", "scatter"):
        png = render_panels(sim.panels, box, kind=kind, bins=40, overlay=overlay, dpi=50)
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
        assert png == render_panels(sim.panels, box, kind=kind, bins=40, overlay=overlay, dpi=50)
    # A label is drawn as the text it is: "$" in it starts no formula.
    odd = [{**overlay[0], "label": r"$\frac{$"}, *overlay[1:]]
    assert render_panels(sim.panels, box, overlay=odd, dpi=50)[:4] == b"\x89PNG"
    with pytest.raises(ValueError):
        render_panels(sim.panels, box, kind="contour")
    with pytest.raises(ValueError):
        render_panels(sim.panels, (1.0, 0.0, 0.0, 1.0))


# ---------------------------------------------------------------- records


def walk(schema):
    yield schema
    for value in schema.values() if isinstance(schema, dict) else schema:
        if isinstance(value, (dict, list)):
            yield from walk(value)


@pytest.mark.parametrize("schema", [PROPOSAL_SCHEMA, VERDICT_SCHEMA])
def test_schemas_fit_structured_outputs(schema):
    """Every object closed with all properties required; no numeric ranges."""
    for node in walk(schema):
        if not isinstance(node, dict):
            continue
        assert not {"minimum", "maximum", "multipleOf", "minItems", "maxItems"} & set(node)
        if node.get("type") == "object":
            assert node["additionalProperties"] is False
            assert sorted(node["required"]) == sorted(node["properties"])


def test_trace_fit_stores_the_intercept_at_x_zero():
    tr = Trace(0, ((1.0, 12.561), (1.477, 10.559)))
    a, b = tr.fit()
    assert a == pytest.approx(16.758, abs=2e-3) and b == pytest.approx(-4.197, abs=2e-3)
    assert tr.at(1.0) == pytest.approx(12.561)


def test_proposal_json_round_trip(suite):
    p = suite["cepheid_like"].truth_proposal()
    assert parse_proposal(proposal_to_json(p), 2) == p
    json.dumps(proposal_to_json(p))


def test_parse_proposal_reports_every_problem():
    obj = proposal_to_json(
        Proposal((Line("L1", (Trace(0, ((0.0, 1.0), (1.0, 2.0)), 0.2, 0.2),)),), "high")
    )
    obj["n_lines"] = 2
    obj["lines"][0]["traces"][0]["width_above"] = -1.0
    obj["lines"][0]["traces"].append(
        {
            "panel": 3,
            "anchors": [{"x": 0, "y": 0}, {"x": 1, "y": 1}],
            "width_above": None,
            "width_below": None,
        }
    )
    obj["background"]["fraction"] = 1.5
    with pytest.raises(RecordError) as err:
        parse_proposal(obj, n_panels=1)
    text = " | ".join(err.value.problems)
    for needle in ("n_lines is 2", "width_above", "panel 3", "background.fraction"):
        assert needle in text


def test_parse_proposal_checks_anchors_against_the_axes():
    obj = proposal_to_json(Proposal((Line("L1", (Trace(0, ((0.0, 1.0), (1.0, 50.0))),)),)))
    parse_proposal(obj, 1)
    with pytest.raises(RecordError, match="outside the axes"):
        parse_proposal(obj, 1, box=(0.0, 1.0, 0.0, 10.0))
    obj["lines"][0]["traces"][0]["anchors"] = [{"x": 1.0, "y": 1.0}, {"x": 1.0, "y": 2.0}]
    with pytest.raises(RecordError, match="do not span"):
        parse_proposal(obj, 1)


def test_proposal_to_data_swaps_widths_when_y_is_flipped():
    plot = Proposal((Line("L1", (Trace(0, ((10.0, 30.0), (20.0, 10.0)), 4.0, 2.0),)),))
    bm = BlindMap(sx=10.0, tx=0.0, sy=-2.0, ty=50.0)
    tr = proposal_to_data(plot, bm).lines[0].traces[0]
    assert tr.anchors == ((1.0, 10.0), (2.0, 20.0))
    assert (tr.width_above, tr.width_below) == (1.0, 2.0)  # 2/|sy| above, 4/|sy| below


def test_verdict_passes_only_when_every_line_does():
    ok = {
        "label": "L1",
        "on_ridge": True,
        "crosses_empty_space": False,
        "widths_reach_valleys": True,
        "correction": "",
    }
    bad = {**ok, "label": "L2", "crosses_empty_space": True, "correction": "move it"}
    assert parse_verdict({"lines": [ok], "missing_ridges": [], "comment": ""}, ["L1"]).passed
    v = parse_verdict({"lines": [ok, bad], "missing_ridges": [], "comment": ""}, ["L1", "L2"])
    assert not v.passed and v.line_passes("L1") and not v.line_passes("L2")
    missing = [{"panel": 0, "x": 1.0, "y": 2.0, "note": "a ridge"}]
    assert not parse_verdict(
        {"lines": [ok], "missing_ridges": missing, "comment": ""}, ["L1"]
    ).passed
    assert not parse_verdict({"lines": [], "missing_ridges": missing, "comment": ""}, []).passed
    with pytest.raises(RecordError):
        parse_verdict({"lines": [ok], "missing_ridges": [], "comment": ""}, ["L1", "L2"])


def test_em_start_offsets_and_lines_seen_in_one_panel():
    both = Line(
        "A",
        (
            Trace(0, ((0.0, 10.0), (2.0, 4.0)), 0.4, 0.6),
            Trace(1, ((0.0, 10.5), (2.0, 4.5)), 0.4, 0.4),
        ),
    )
    only_second = Line("B", (Trace(1, ((0.0, 13.5), (1.0, 11.5))),))
    start = em_start(Proposal((both, only_second)), 2, default_sigma=0.3)
    assert start["d"] == pytest.approx([0.5])
    assert start["beta"] == pytest.approx(np.array([[10.0, -3.0], [13.0, -2.0]]))
    assert start["sigma2"] == pytest.approx([0.04, 0.09])
    with pytest.raises(ValueError, match="no default_sigma"):
        em_start(Proposal((both, only_second)), 2)
    with pytest.raises(ValueError, match="no line"):
        em_start(Proposal(()), 1)


def test_regions_document_is_what_the_ogle_loader_reads(tmp_path):
    from multiline.ogle import load_polygons, select_in_regions

    lines = (
        Line("A", (Trace(0, ((1.0, 13.0), (1.5, 11.0)), 0.3, 0.2),)),
        Line("B", (Trace(0, ((1.3, 13.0), (1.8, 11.0), (2.0, 10.6)), 0.25, None),)),
    )
    doc = regions_document(Proposal(lines), panel=0, default_width=0.25, galaxy="lmc")
    path = tmp_path / "regions.json"
    path.write_text(json.dumps(doc))
    polys = load_polygons(path)
    assert len(polys) == 2 and polys[1].shape == (6, 2)
    assert np.allclose(polys[0], trace_polygon(lines[0].traces[0]))
    # On A's crest, inside its band above and below, under the band, on B's crest.
    x = np.array([1.25, 1.25, 1.25, 1.25, 1.55])
    y = np.array([12.0, 12.25, 11.85, 11.7, 12.0])
    keep, _, gate = select_in_regions(x, y, polys)
    assert keep.tolist() == [True, True, True, False, True]
    assert gate[:, 0].tolist() == [True, True, True, False]
    assert gate[3].tolist() == [False, True]
    with pytest.raises(ValueError, match="no trace in panel 1"):
        regions_document(Proposal(lines), panel=1, default_width=0.25)


def test_data_hash_follows_the_points_not_their_last_bits(suite):
    panels = suite["cepheid_like"].panels
    h = panels_sha256(panels)
    assert h == panels_sha256([(x + 1e-10, y) for x, y in panels])
    assert h != panels_sha256([(x, y + 1e-3) for x, y in panels])
    assert h != panels_sha256(panels[::-1]) and h != panels_sha256(panels[:1])


# ---------------------------------------------------------------- consensus


def test_robust_sd():
    assert np.isnan(robust_sd([1.0]))
    assert robust_sd([0.0, 1.0, 2.0, 3.0, 100.0]) == pytest.approx(1.4826)


def test_matching_respects_the_tolerance(suite):
    truth = suite["four_lines"].truth_proposal()
    moved = shifted(truth, 0.05)
    assert match_lines(truth.lines, moved.lines[::-1], tol=0.1) == {0: 3, 1: 2, 2: 1, 3: 0}
    assert match_lines(truth.lines, moved.lines, tol=0.01) == {}
    assert line_distance(truth.lines[0], moved.lines[0]) == pytest.approx(0.05)
    other_panel = Line("X", (Trace(1, ((0.0, 0.0), (1.0, 1.0))),))
    assert line_distance(truth.lines[0], other_panel) == float("inf")
    assert (
        match_lines(truth.lines[:1], [other_panel]) == {}
    )  # never matched, whatever the tolerance


def test_matching_keeps_as_many_pairs_as_the_tolerance_allows():
    # The cheapest assignment (the diagonal) has a pair beyond the tolerance;
    # the other one matches both lines, and that is the one to take.
    table = {("a", "x"): 0.0, ("a", "y"): 0.9, ("b", "x"): 0.9, ("b", "y"): 1.7}
    got = match_lines(["a", "b"], ["x", "y"], tol=1.0, distance=lambda r, c: table[r, c])
    assert got == {0: 1, 1: 0}
    assert match_lines(["a", "b"], ["x", "y"], tol=0.5, distance=lambda r, c: table[r, c]) == {0: 0}


def test_consensus_recovers_the_lines_and_drops_a_stray_one(suite):
    sim = suite["cepheid_like"]
    truth = sim.truth_proposal()
    rng = np.random.default_rng(0)
    stray = Line("stray", (Trace(0, ((0.0, 11.0), (1.0, 10.5))),))
    runs = [shifted(truth, dy) for dy in rng.normal(0.0, 0.02, 7)]
    runs.append(shifted(truth, 0.0, extra=stray))
    cons = consensus(runs, y_scale=8.5)
    assert (cons.k, cons.k_modal, cons.n_extra, cons.k_tied) == (2, 2, 1, False)
    assert cons.k_votes == {2: 7, 3: 1}
    assert all(c.support == 1.0 for c in cons.lines)
    score = score_proposal(cons.proposal, sim)
    assert score["k_correct"] and score["max_error"] < 0.5
    assert abs(score["offset_error"]) < 1e-9
    spread = cons.lines[0].spread[0]
    assert spread["n"] == 8 and 0.0 < spread["sd_mid"] < 0.06


def test_consensus_drops_lines_with_thin_support(suite):
    truth = suite["four_lines"].truth_proposal()
    label = truth.lines[3].label
    runs = [truth] * 3 + [shifted(truth, drop=label)] * 5  # K votes: 3 for four lines, 5 for three
    cons = consensus(runs, y_scale=20.0)
    assert cons.k_modal == 3 and cons.k == 3
    assert cons.n_extra == 3  # the fourth line of the three minority runs
    runs = [truth] * 5 + [shifted(truth, drop=label)] * 3
    cons = consensus(runs, y_scale=20.0)
    assert cons.k == 4 and min(c.support for c in cons.lines) == pytest.approx(5 / 8)
    runs = [truth] * 4 + [shifted(truth, 5.0)] * 4  # same K, two incompatible sets of lines
    cons = consensus(runs, y_scale=20.0, min_support=0.6)
    assert cons.k == 0 and len(cons.dropped) == 4


def test_consensus_of_no_lines_and_ties(suite):
    truth = suite["one_line"].truth_proposal()
    empty = Proposal(())
    cons = consensus([empty, empty, truth], y_scale=10.0)
    assert (cons.k, cons.k_modal, cons.n_extra) == (0, 0, 1)
    tie = consensus([empty, truth], y_scale=10.0)
    assert tie.k_tied and tie.k_modal == 0
    with pytest.raises(ValueError):
        consensus([], y_scale=1.0)


def test_consensus_counts_support_over_all_runs(suite):
    """Runs that returned nothing lower a line's support and have no vote on K."""
    truth = suite["one_line"].truth_proposal()
    three = consensus([truth] * 3, y_scale=10.0)
    assert three.k == 1 and three.lines[0].support == 1.0 and three.n_runs == 3
    of_eight = consensus([truth] * 3, y_scale=10.0, n_runs=8)
    assert (of_eight.k, of_eight.k_modal, of_eight.n_runs) == (0, 1, 8)
    assert of_eight.dropped == (("T1", 3 / 8),)
    assert consensus([truth] * 4, y_scale=10.0, n_runs=8).k == 1
    with pytest.raises(ValueError, match="smaller"):
        consensus([truth] * 3, y_scale=10.0, n_runs=2)


def test_consensus_drops_a_line_no_panel_supports():
    """Seven runs agree on a line, but in each of three panels fewer than half trace it."""
    anchors = ((0.0, 0.0), (1.0, 1.0))

    def run(*panels):
        return Proposal((Line("A", tuple(Trace(p, anchors) for p in panels)),))

    runs = [run(0, 1, 2)] + [run(p) for p in (0, 0, 1, 1, 2, 2)]
    cons = consensus(runs, y_scale=10.0)
    assert cons.k_modal == 1 and cons.k == 0 and cons.lines == ()
    assert cons.dropped == (("A", 1.0),)
    # With two panels a supported line always keeps a panel.
    two = consensus([run(0, 1)] + [run(p) for p in (0, 0, 0, 1, 1, 1)], y_scale=10.0)
    assert two.k == 1 and [t.panel for t in two.lines[0].line.traces] == [0, 1]


# ---------------------------------------------------------------- simulations


def test_suite_is_repeatable_and_covers_the_cases(suite):
    again = {s.kind: s for s in simulation_suite(realizations=1)}
    assert list(suite) == list(again)
    for name, sim in suite.items():
        for (x, y), (x2, y2) in zip(sim.panels, again[name].panels, strict=True):
            assert np.array_equal(x, x2) and np.array_equal(y, y2)
        assert len(sim.offsets) == sim.n_panels and sim.offsets[0] == 0.0
    ks = {name: sim.k for name, sim in suite.items()}
    assert ks == {
        "four_lines": 4,
        "four_lines_pair": 4,
        "background_only": 0,
        "bulk_only": 0,
        "one_line": 1,
        "crossing": 2,
        "parallel_5sigma": 2,
        "parallel_2sigma": 2,
        "cepheid_like": 2,
        "lpv_like": 5,
    }
    assert [n for n, s in suite.items() if not s.separable] == ["parallel_2sigma"]
    assert suite["four_lines_pair"].offsets[1] == pytest.approx(2.0)


def test_suite_has_named_realizations_that_differ(full_suite):
    assert len(full_suite) == 50 and len({s.name for s in full_suite}) == 50
    assert [s.name for s in full_suite[:6]] == [f"four_lines_r{r}" for r in range(5)] + [
        "four_lines_pair_r0"
    ]
    one = [s for s in full_suite if s.kind == "one_line"]
    assert len({len(s.panels[0][0]) for s in one}) > 1  # counts vary
    assert len({s.lines[0].b for s in one}) == 5 and len({s.lines[0].sigma for s in one}) == 5
    for s in one:
        assert 0.9 * 3.0 <= -s.lines[0].b <= 1.1 * 3.0
        assert 0.7 * 0.25 <= s.lines[0].sigma[0] <= 1.3 * 0.25
    assert (
        simulation_suite(seed=1, realizations=1)[4].lines
        != simulation_suite(realizations=1)[4].lines
    )


def test_separable_kinds_keep_their_lines_apart(full_suite):
    """Neighbouring lines, at the middle of the range of x they share: at least MIN_SEPARATION
    scatters apart in the better panel when the kind counts as separable, and exactly two
    when it does not. (Lines of different slope may come closer at one end.)"""
    for sim in full_suite:
        if sim.k < 2 or sim.kind == "crossing":
            continue
        lines = sorted(sim.lines, key=lambda ln: ln.a + ln.b * 0.5 * sum(ln.x_range))
        seps = []
        for lo, hi in zip(lines, lines[1:], strict=False):
            mid = 0.5 * (max(lo.x_range[0], hi.x_range[0]) + min(lo.x_range[1], hi.x_range[1]))
            gap = abs((lo.a + lo.b * mid) - (hi.a + hi.b * mid))
            seps.append(gap / min(max(lo.sigma[s], hi.sigma[s]) for s in lo.panels))
        if sim.separable:
            assert min(seps) >= MIN_SEPARATION - 0.05, sim.name
        else:
            assert min(seps) == pytest.approx(2.0), sim.name


def test_bulk_and_lpv_like_have_no_pile_up_or_wall(full_suite):
    for sim in full_suite:
        if sim.kind == "bulk_only":
            y = sim.panels[0][1]
            top = y > np.quantile(y, 0.97)
            # The top 3% thin out upward; a pile-up would put them in a narrow band.
            assert np.ptp(y[top]) > 4 * 0.3
        if sim.kind == "lpv_like":
            line = sim.lines[0]
            x, y = sim.panels[0]
            resid = y - (line.a + line.b * x)
            on = np.abs(resid) < line.sigma[0]
            # The sequence ends at its tip over a range of x, not at one value of x.
            x_on = x[on & (y > 12.0)]
            assert np.quantile(x_on, 0.999) - np.quantile(x_on, 0.97) > 0.02, sim.name


def test_truth_lines_run_through_their_points(full_suite):
    """Each true line of every realization has points around it at about the stated scatter."""
    for sim in full_suite:
        for line in sim.lines:
            for s in line.panels:
                x, y = sim.panels[s]
                inside = (x >= line.x_range[0]) & (x <= line.x_range[1])
                resid = y[inside] - (line.a + sim.offsets[s] + line.b * x[inside])
                # Within one scatter, so that a neighbouring line does not pull the median.
                near = np.abs(resid) < line.sigma[s]
                assert near.sum() > 8, (sim.name, line.label)
                assert abs(np.median(resid[near])) < 0.35 * line.sigma[s], (sim.name, line.label)


def test_simulation_fingerprint_follows_points_and_truth(suite):
    sim = suite["cepheid_like"]
    first = simulation_sha256(sim)
    assert first == simulation_sha256(replace(sim, name="another name", description=""))
    x, y = sim.panels[0][:2]
    moved = ((x, y + 1e-3), *sim.panels[1:])
    line = sim.lines[0]
    others = [
        replace(sim, panels=moved),
        replace(sim, offsets=(sim.offsets[0], sim.offsets[1] + 0.01)),
        replace(sim, separable=not sim.separable),
        replace(sim, lines=sim.lines[1:]),
        replace(sim, lines=(replace(line, b=line.b + 0.01), *sim.lines[1:])),
        replace(sim, lines=(replace(line, sigma=tuple(2 * s for s in line.sigma)), *sim.lines[1:])),
    ]
    hashes = {simulation_sha256(s) for s in others}
    assert len(hashes) == len(others) and first not in hashes


def test_score_against_truth(suite):
    sim = suite["four_lines_pair"]
    truth = sim.truth_proposal()
    s = score_proposal(truth, sim)
    assert s["k_correct"] and s["n_found"] == 4 and s["max_error"] == pytest.approx(0.0)
    assert s["offset_error"] == pytest.approx(0.0)
    sigma = sim.lines[0].sigma[0]
    s = score_proposal(shifted(truth, sigma), sim)
    assert s["errors"]["T1"] == pytest.approx(np.mean([sigma / v for v in sim.lines[0].sigma]))
    fewer = score_proposal(shifted(truth, drop="T2"), sim)
    assert not fewer["k_correct"] and fewer["errors"]["T2"] is None and fewer["n_found"] == 3
    far = score_proposal(shifted(truth, 50.0), sim, match_sigma=3.0)
    assert far["n_found"] == 0
    none = score_proposal(Proposal(()), suite["background_only"])
    assert none["k_correct"] and none["max_error"] is None


def test_em_from_a_slightly_wrong_start_ends_where_truth_ends(suite):
    for name in ("one_line", "cepheid_like"):
        sim = suite[name]
        truth = sim.truth_proposal()
        fits = [
            em_from_start(sim, em_start(p, sim.n_panels))
            for p in (truth, shifted(truth, 0.5 * sim.lines[0].sigma[0]))
        ]
        assert fits[1]["log_lik"] == pytest.approx(fits[0]["log_lik"], abs=0.05)
        assert np.allclose(fits[1]["beta"], fits[0]["beta"], atol=0.02)
        if sim.n_panels == 2:
            assert fits[0]["d"][0] == pytest.approx(sim.offsets[1], abs=0.05)


def test_em_on_one_panel_starts_from_one_weight_per_line(suite, monkeypatch):
    import multiline.em_with_lane as em_module

    seen = []
    real = em_module.run_em

    def run_em(*args, **kwargs):
        seen.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(em_module, "run_em", run_em)
    for name in ("one_line", "four_lines"):
        sim = suite[name]
        assert sim.n_panels == 1
        fit = em_from_start(sim, em_start(sim.truth_proposal(), 1))
        start = seen.pop()
        # run_em puts the weight of the background in front of these itself.
        assert start["K"] == len(sim.lines) == len(start["init_params"]["p"])
        assert start["init_params"]["p"].sum() == pytest.approx(1.0)
        assert fit["beta"].shape == (len(sim.lines), 2)


# ---------------------------------------------------------------- the API driver, scripted


def text_reply(obj):
    return SimpleNamespace(
        stop_reason="end_turn",
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text=json.dumps(obj)),
        ],
        usage=SimpleNamespace(input_tokens=1000, output_tokens=200),
        _request_id="req_test",
    )


def zoom_reply(**box):
    return SimpleNamespace(
        stop_reason="tool_use",
        content=[SimpleNamespace(type="tool_use", id="toolu_1", name="zoom", input=box)],
        usage=SimpleNamespace(input_tokens=500, output_tokens=50),
        _request_id="req_zoom",
    )


def verdict_obj(labels, bad=(), missing=()):
    return {
        "lines": [
            {
                "label": lab,
                "on_ridge": lab not in bad,
                "crosses_empty_space": False,
                "widths_reach_valleys": True,
                "correction": "move it up by 5" if lab in bad else "",
            }
            for lab in labels
        ],
        "missing_ridges": list(missing),
        "comment": "",
    }


@pytest.fixture
def driver(monkeypatch):
    """The driver with scripted replies; ``driver.script`` is the queue, ``driver.requests`` the log."""
    mod = load_script("judge_propose")
    mod.script, mod.requests = [], []

    def send(client, **request):
        # A snapshot: the driver keeps appending to the same message list.
        mod.requests.append({**request, "messages": list(request["messages"])})
        reply = mod.script.pop(0)
        return reply(request) if callable(reply) else reply

    monkeypatch.setattr(mod, "send", send)
    mod.cfg = {
        "model": "claude-opus-5-5",
        "effort": "high",
        "max_tokens": 32000,
        "second_role": True,
        "rounds": 3,
        "repairs": 2,
        "max_zooms": 1,
        "bins": [20, 30],
        "picture_seed": 7,
        "sim_seed": 20261205,
        "realizations": 1,
    }
    return mod


def in_plot_coordinates(mod, sim, dataset, run, proposal, cfg):
    """The plot-coordinate JSON a model would return for a data-coordinate proposal."""
    import zlib

    rng = np.random.default_rng([cfg["picture_seed"], zlib.crc32(dataset.encode()), run])
    bm = random_blind_map(rng, data_box(sim.panels))
    inverse = BlindMap(1.0 / bm.sx, -bm.tx / bm.sx, 1.0 / bm.sy, -bm.ty / bm.sy)
    return proposal_to_json(proposal_to_data(proposal, inverse))


def test_driver_passes_a_good_proposal_and_maps_it_back(driver, suite):
    sim = suite["one_line"]
    truth = sim.truth_proposal()
    obj = in_plot_coordinates(driver, sim, "sim:one_line", 0, truth, driver.cfg)
    driver.script += [
        zoom_reply(x_lo=-1e9, x_hi=1e9, y_lo=-1e9, y_hi=1e9, kind="density"),
        text_reply(obj),
    ]
    driver.script.append(text_reply(verdict_obj(["T1"])))
    record = driver.run_once(None, driver.cfg, "sim:one_line", 0, sim.panels)
    assert record["status"] == "passed" and len(record["rounds"]) == 1
    assert record["rounds"][0]["proposals"][0]["zooms"] == 1
    got = parse_proposal(record["proposal_data"], 1)
    assert score_proposal(got, sim)["max_error"] < 1e-6
    assert got.lines[0].traces[0].width_above == pytest.approx(2 * sim.lines[0].sigma[0])
    assert record["usage"] == {"input_tokens": 2500, "output_tokens": 450, "requests": 3}
    assert len(record["picture_sha256"]) == 3 + 1 + 3  # overview, one zoom, overlaid overview
    # What the model asked to see closer is kept, with the picture it got.
    (call,) = record["zoom_calls"]
    assert call["input"]["kind"] == "density" and call["input"]["x_lo"] == -1e9
    assert call["picture_sha256"] in record["picture_sha256"] and "error" not in call
    assert record["max_tokens"] == driver.cfg["max_tokens"]
    # The proposer's request carries the schema, the tool and the pictures; nothing names the data.
    first = driver.requests[0]
    assert first["output_config"]["format"]["schema"] is driver.PROPOSAL_SCHEMA
    assert first["tools"][0]["name"] == "zoom" and "temperature" not in first
    kinds = [b["type"] for b in first["messages"][0]["content"]]
    assert kinds == ["image", "image", "image", "text"]
    told = json.dumps([first["system"], first["messages"][0]["content"][-1]])
    assert "one_line" not in told and "sim" not in told.lower().replace("similar", "")
    # The judge starts a fresh conversation and has no tool.
    judge = driver.requests[-1]
    assert len(judge["messages"]) == 1 and "tools" not in judge
    json.dumps(record)


def test_driver_refuses_more_zooms_than_allowed(driver, suite):
    sim = suite["one_line"]
    obj = in_plot_coordinates(driver, sim, "sim:one_line", 1, sim.truth_proposal(), driver.cfg)
    zoom = zoom_reply(x_lo=-1e9, x_hi=1e9, y_lo=-1e9, y_hi=1e9, kind="scatter")
    # Two zoom calls in one reply with one zoom left: the second is refused.
    both = zoom_reply(x_lo=-1e9, x_hi=1e9, y_lo=-1e9, y_hi=1e9, kind="scatter")
    both.content = both.content * 2
    driver.script += [both, text_reply(obj), text_reply(verdict_obj(["T1"]))]
    record = driver.run_once(None, driver.cfg, "sim:one_line", 1, sim.panels)
    assert record["status"] == "passed"
    first, second = driver.requests[1]["messages"][-1]["content"]
    assert "is_error" not in first
    assert second["is_error"] and "No zooms left" in second["content"]
    # Both calls are kept: the one that got a picture and the one that was refused.
    drawn, refused = record["zoom_calls"]
    assert drawn["picture_sha256"] in record["picture_sha256"] and "error" not in drawn
    assert refused == {"input": both.content[1].input, "error": "no zooms left"}
    # With none left the request forbids tool calls...
    assert "tool_choice" not in driver.requests[0]
    assert driver.requests[1]["tool_choice"] == {"type": "none"}
    # ...and a model that asks anyway ends the run instead of being asked again and again.
    driver.requests.clear()
    driver.script += [zoom, zoom]
    record = driver.run_once(None, driver.cfg, "sim:one_line", 1, sim.panels)
    assert record["status"] == "invalid" and "asked for a tool" in record["error"]
    assert len(driver.requests) == 2 and not driver.script
    # A rectangle that cannot be drawn is kept with the reason.
    driver.requests.clear()
    bad = zoom_reply(x_lo=1.0, x_hi=0.0, y_lo=0.0, y_hi=1.0, kind="scatter")
    driver.script += [bad, text_reply(obj), text_reply(verdict_obj(["T1"]))]
    record = driver.run_once(None, driver.cfg, "sim:one_line", 1, sim.panels)
    (call,) = record["zoom_calls"]
    assert "x_lo < x_hi" in call["error"] and "picture_sha256" not in call


def test_driver_zooms_are_counted_over_the_whole_run(driver, suite):
    sim = suite["crossing"]
    obj = in_plot_coordinates(driver, sim, "sim:crossing", 0, sim.truth_proposal(), driver.cfg)
    zoom = zoom_reply(x_lo=-1e9, x_hi=1e9, y_lo=-1e9, y_hi=1e9, kind="density")
    fail = text_reply(verdict_obj(["T1", "T2"], bad=["T2"]))
    driver.script += [zoom, text_reply(obj), fail, text_reply(obj)]
    driver.script.append(text_reply(verdict_obj(["T1", "T2"])))
    record = driver.run_once(None, driver.cfg, "sim:crossing", 0, sim.panels)
    assert record["status"] == "passed"
    # The one zoom went in the first round, so the revision may not call the tool.
    assert driver.requests[3]["tool_choice"] == {"type": "none"}


def test_driver_revises_after_a_failed_check_then_gives_up(driver, suite):
    sim = suite["crossing"]
    obj = in_plot_coordinates(driver, sim, "sim:crossing", 0, sim.truth_proposal(), driver.cfg)
    fail = text_reply(verdict_obj(["T1", "T2"], bad=["T2"]))
    driver.script += [text_reply(obj), fail, text_reply(obj), text_reply(verdict_obj(["T1", "T2"]))]
    record = driver.run_once(None, driver.cfg, "sim:crossing", 0, sim.panels)
    assert record["status"] == "passed" and [r["passed"] for r in record["rounds"]] == [False, True]
    revision = driver.requests[2]["messages"][-1]["content"]
    assert "Line T2: move it up by 5" in revision[-1]["text"] and revision[0]["type"] == "image"
    driver.script += [text_reply(obj), fail] * 3
    record = driver.run_once(None, driver.cfg, "sim:crossing", 0, sim.panels)
    assert record["status"] == "failed" and len(record["rounds"]) == 3
    assert "proposal_data" in record  # kept, marked failed; the scorer does not use it
    # Every picture that has a hash was sent: nothing is drawn after the last rejection.
    sent = sum(
        block["type"] == "image"
        for request in driver.requests[-6:]
        for block in request["messages"][-1]["content"]
        if isinstance(block, dict)
    )
    assert len(record["picture_sha256"]) == sent


def test_driver_lets_the_model_repair_a_broken_record(driver, suite):
    sim = suite["one_line"]
    good = in_plot_coordinates(driver, sim, "sim:one_line", 0, sim.truth_proposal(), driver.cfg)
    broken = json.loads(json.dumps(good))
    broken["n_lines"] = 3
    driver.script += [text_reply(broken), text_reply(good), text_reply(verdict_obj(["T1"]))]
    record = driver.run_once(None, driver.cfg, "sim:one_line", 0, sim.panels)
    assert record["status"] == "passed"
    assert "n_lines is 3" in record["rounds"][0]["proposals"][0]["problems"][0]
    assert "n_lines is 3" in driver.requests[1]["messages"][-1]["content"]
    driver.script += [text_reply(broken)] * 3
    record = driver.run_once(None, driver.cfg, "sim:one_line", 0, sim.panels)
    assert record["status"] == "invalid" and "still breaks the rules" in record["error"]
    assert "proposal_data" not in record


def test_driver_records_a_refusal_as_invalid(driver, suite):
    sim = suite["background_only"]
    refusal = text_reply({})
    refusal.stop_reason = "refusal"
    driver.script.append(refusal)
    record = driver.run_once(None, driver.cfg, "sim:background_only", 0, sim.panels)
    assert record["status"] == "invalid" and "refusal" in record["error"]


def test_driver_keeps_the_last_proposal_of_a_run_that_broke_off(driver, suite):
    sim = suite["one_line"]
    obj = in_plot_coordinates(driver, sim, "sim:one_line", 0, sim.truth_proposal(), driver.cfg)
    refusal = text_reply({})
    refusal.stop_reason = "refusal"
    driver.script += [text_reply(obj), refusal]
    record = driver.run_once(None, driver.cfg, "sim:one_line", 0, sim.panels)
    assert record["status"] == "invalid" and "proposal_data" not in record
    assert parse_proposal(record["last_proposal_data"], 1).n_lines == 1


def test_driver_tells_a_stale_record(driver, suite):
    sim = suite["background_only"]
    obj = proposal_to_json(Proposal((), "high"))
    driver.script += [text_reply(obj), text_reply(verdict_obj([]))]
    record = driver.run_once(None, driver.cfg, "sim:background_only", 0, sim.panels)
    assert record["data_sha256"] == panels_sha256(sim.panels)
    assert driver.stale_reason(record, driver.cfg, sim.panels) is None
    assert driver.stale_reason(record, driver.cfg, suite["one_line"].panels) == "data_sha256"
    other = {**driver.cfg, "model": "another-model"}
    assert driver.stale_reason(record, other, sim.panels) == "model"
    assert (
        driver.stale_reason({}, driver.cfg, sim.panels)
        == "data_sha256, prompt_sha256, model, effort, bins"
    )
    # The response budget counts. A record made before records stored it has the
    # budget of its batch: 32,000 with the second role, 125,000 without.
    bigger = {**driver.cfg, "max_tokens": driver.cfg["max_tokens"] + 1}
    assert driver.stale_reason(record, bigger, sim.panels) == "max_tokens"
    before = {k: v for k, v in record.items() if k != "max_tokens"}
    assert record["second_role"] and driver.cfg["max_tokens"] == 32000
    assert driver.stale_reason(before, driver.cfg, sim.panels) is None
    assert driver.stale_reason(before, bigger, sim.panels) == "max_tokens"
    alone_cfg = {**driver.cfg, "second_role": False, "max_tokens": 125000}
    alone_before = {k: v for k, v in before.items() if k not in ("max_rounds", "messages_sha256")}
    alone_before |= {"second_role": False, "prompt_sha256": driver.prompt_hash(alone_cfg)}
    assert driver.stale_reason(alone_before, alone_cfg, sim.panels) is None
    assert driver.stale_reason(alone_before, {**alone_cfg, "max_tokens": 32000}, sim.panels) == (
        "max_tokens"
    )
    # So does every message the driver sends besides the instructions, and the words
    # of the rules a record is checked against. Older records were made with the
    # messages as they are now.
    assert record["messages_sha256"] == driver.messages_hash(driver.cfg)
    assert driver.BEFORE_STORED["messages_sha256"] == {
        True: driver.messages_hash(driver.cfg),
        False: driver.messages_hash(alone_cfg),
    }
    no_hash = {k: v for k, v in before.items() if k != "messages_sha256"}
    assert driver.stale_reason(no_hash, driver.cfg, sim.panels) is None
    for messages, key in ((driver.MESSAGES, "repair"), (driver.REVIEW_MESSAGES, "revise")):
        with pytest.MonkeyPatch.context() as patch:
            patch.setitem(messages, key, "other words")
            for stored in (record, no_hash):
                assert driver.stale_reason(stored, driver.cfg, sim.panels) == "messages_sha256"
    with pytest.MonkeyPatch.context() as patch:
        # The review's messages are no part of a run without the second role.
        patch.setitem(driver.REVIEW_MESSAGES, "revise", "other words")
        assert driver.stale_reason(alone_before, alone_cfg, sim.panels) is None
    rules = driver.texts_of(driver.judge_schema._parse_proposal)
    assert ": two traces in panel " in rules and not any("Check a proposal" in r for r in rules)
    # So do the chances to repair a record; older records had two.
    assert record["repairs"] == driver.cfg["repairs"] == 2
    assert "repairs" in driver.stale_reason(record, {**driver.cfg, "repairs": 0}, sim.panels)
    assert driver.stale_reason(before | {"repairs": 1}, driver.cfg, sim.panels) == "repairs"
    no_repairs = {k: v for k, v in before.items() if k != "repairs"}
    assert driver.stale_reason(no_repairs, driver.cfg, sim.panels) is None
    # With the second role the limit on rounds counts too (three before it was stored).
    assert record["max_rounds"] == driver.cfg["rounds"] == 3
    assert driver.stale_reason(record, {**driver.cfg, "rounds": 1}, sim.panels) == "max_rounds"
    no_rounds = {k: v for k, v in before.items() if k != "max_rounds"}
    assert driver.stale_reason(no_rounds, driver.cfg, sim.panels) is None
    assert driver.stale_reason(no_rounds, {**driver.cfg, "rounds": 1}, sim.panels) == "max_rounds"
    assert driver.stale_reason(alone_before, {**alone_cfg, "rounds": 1}, sim.panels) is None
    # The bin sizes of the pictures count, the order they were shown in does not.
    assert sorted(record["bins"]) == sorted(driver.cfg["bins"])
    fewer = {**driver.cfg, "bins": driver.cfg["bins"][:1]}
    assert driver.stale_reason(record, fewer, sim.panels) == "bins"
    shuffled = {**record, "bins": record["bins"][::-1]}
    assert driver.stale_reason(shuffled, driver.cfg, sim.panels) is None
    # Bin sizes that are no list of whole numbers are other bin sizes, not a crash.
    for bins in ([20, None], "20, 30", None, [[20], [30]]):
        assert driver.stale_reason({**record, "bins": bins}, driver.cfg, sim.panels) == "bins"
    # Everything the scorer will refuse is stale here too: effort, zoom limit, procedure.
    assert driver.stale_reason(record, {**driver.cfg, "effort": "low"}, sim.panels) == "effort"
    more_zooms = {**driver.cfg, "max_zooms": driver.cfg["max_zooms"] + 1}
    assert driver.stale_reason(record, more_zooms, sim.panels) == "prompt_sha256"
    alone = {**driver.cfg, "second_role": False}
    assert driver.stale_reason(record, alone, sim.panels) == (
        "prompt_sha256, second_role, max_rounds, messages_sha256"
    )


def test_driver_asks_again_after_a_transient_failure(driver):
    anthropic = pytest.importorskip("anthropic")
    import httpx2

    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    timeout = anthropic.APITimeoutError(request=request)

    def status_error(code, body=None):
        response = httpx2.Response(code, request=request)
        return anthropic.APIStatusError("x", response=response, body=body)

    assert driver.is_transient(timeout)
    assert driver.is_transient(status_error(529)) and driver.is_transient(status_error(429))
    # In the middle of a stream the status is 200 and only the body names the error.
    assert driver.is_transient(status_error(200, {"error": {"type": "overloaded_error"}}))
    assert not driver.is_transient(status_error(400, {"error": {"type": "invalid_request_error"}}))
    assert not driver.is_transient(status_error(401)) and not driver.is_transient(ValueError("x"))

    waits, calls = [], []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise timeout
        return "reply"

    got = driver.with_retries(flaky, driver.is_transient, attempts=4, wait=1.0, sleep=waits.append)
    assert got == "reply" and waits == [1.0, 2.0]
    calls.clear()
    with pytest.raises(anthropic.APITimeoutError):  # gives up after the last attempt
        driver.with_retries(flaky, driver.is_transient, attempts=2, wait=0.0, sleep=waits.append)
    with pytest.raises(ZeroDivisionError):  # anything else is not retried
        driver.with_retries(lambda: 1 / 0, driver.is_transient, sleep=pytest.fail)


def test_a_stream_that_ends_early_is_asked_for_again(monkeypatch):
    mod = load_script("judge_propose")  # with its own ``send``

    class Client:
        def __init__(self, replies):
            self.replies, self.messages, self.closed = list(replies), self, []

        def stream(self, **request):
            events, reply = self.replies.pop(0)

            def read(stream):
                for e in events:
                    yield SimpleNamespace(type=e, message=reply if e == "message_stop" else None)
                    # The connection is not read once the reply is whole.
                    assert e != "message_stop", "read after the end of the message"

            methods = {
                "__enter__": lambda s: s,
                "__exit__": lambda s, *a: self.closed.append(True) and False,
                "__iter__": read,
                "request_id": "req_stream",
            }
            return type("Stream", (), methods)()

    waits = []
    retries = mod.with_retries
    monkeypatch.setattr(
        mod, "with_retries", lambda call, t: retries(call, t, wait=0.0, sleep=waits.append)
    )
    start = ["message_start", "content_block_start", "text", "content_block_stop"]
    whole = text_reply({})
    # Closed before any event, after the first ones, and after the stop reason
    # arrived (message_delta) but before the end of the message.
    cuts = [
        ([], None),
        (start, SimpleNamespace(stop_reason=None, content=[])),
        ([*start, "message_delta"], SimpleNamespace(stop_reason="end_turn", content=[])),
    ]
    client = Client([*cuts, ([*start, "message_delta", "message_stop"], whole)])
    assert mod.send(client, model="m") is whole and whole._request_id == "req_stream"
    assert waits == [0.0, 0.0, 0.0] and not client.replies and len(client.closed) == 4
    # Cut off every time: an error for the driver (no record), not a reply.
    for cut in cuts:
        with pytest.raises(mod.IncompleteReplyError):
            mod.send(Client([cut] * 4), model="m")
    # A reply that stopped at the token limit is complete: it is the model's.
    full = SimpleNamespace(stop_reason="max_tokens", content=[])
    events = [*start, "message_delta", "message_stop"]
    assert mod.send(Client([(events, full)]), model="m") is full
    # Sorting errors needs the SDK only for errors of the API.
    monkeypatch.setitem(sys.modules, "anthropic", None)
    assert mod.is_transient(mod.IncompleteReplyError("cut"))
    assert not mod.is_transient(OSError("disk full"))


def test_driver_handles_a_proposal_of_no_lines(driver, suite):
    sim = suite["background_only"]
    obj = proposal_to_json(Proposal((), "high", background_present=True, background_fraction=1.0))
    driver.script += [text_reply(obj), text_reply(verdict_obj([]))]
    record = driver.run_once(None, driver.cfg, "sim:background_only", 0, sim.panels)
    assert record["status"] == "passed" and record["proposal_data"]["n_lines"] == 0
    assert "Proposed lines: none." in driver.requests[1]["messages"][0]["content"][-1]["text"]


def test_driver_without_the_second_role_is_one_conversation(driver, suite):
    sim = suite["one_line"]
    cfg = {**driver.cfg, "second_role": False}
    obj = in_plot_coordinates(driver, sim, "sim:one_line_r0", 0, sim.truth_proposal(), cfg)
    driver.script += [
        zoom_reply(x_lo=-1e9, x_hi=1e9, y_lo=-1e9, y_hi=1e9, kind="density"),
        text_reply(obj),
    ]
    record = driver.run_once(None, cfg, "sim:one_line_r0", 0, sim.panels)
    assert record["status"] == "proposed" and record["second_role"] is False
    assert len(record["rounds"]) == 1 and "verdict_raw" not in record["rounds"][0]
    assert record["usage"]["requests"] == 2 and not driver.script
    assert score_proposal(parse_proposal(record["proposal_data"], 1), sim)["max_error"] < 1e-6
    # The hash covers only what the model was told: without the second role, not its prompt.
    assert record["prompt_sha256"] == driver.prompt_hash(cfg) != driver.prompt_hash(driver.cfg)
    # ... as it was sent: another zoom limit is another set of instructions.
    assert driver.prompt_hash({**cfg, "max_zooms": 2}) != driver.prompt_hash(cfg)
    assert "revisions" not in driver.PROPOSER_SYSTEM
    # A record that breaks the rules to the end is invalid, as before.
    driver.script += [text_reply({"n_lines": 1})] * 3
    record = driver.run_once(None, cfg, "sim:one_line_r0", 1, sim.panels)
    assert record["status"] == "invalid" and "proposal_data" not in record


def main_setup(driver, tmp_path, monkeypatch):
    cfg = {**driver.cfg, "second_role": False, "runs": 3, "records": str(tmp_path / "records")}
    monkeypatch.setattr(driver, "load_run", lambda name: cfg)
    monkeypatch.setattr(driver, "make_client", lambda: None)
    return cfg, proposal_to_json(Proposal((), "medium"))


def test_main_runs_in_parallel_and_resumes(driver, tmp_path, monkeypatch, capsys):
    cfg, nothing = main_setup(driver, tmp_path, monkeypatch)
    # Each reply waits until three requests are in flight: a driver that made its
    # runs one after another would wait in vain (and fail here).
    together = threading.Barrier(3)

    def reply(request):
        together.wait(timeout=30)
        return text_reply(nothing)

    driver.script += [reply] * 6
    driver.main(["--dataset", "sim:one_line_r0", "--dataset", "sim:crossing_r0", "--jobs", "3"])
    files = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("run*.json"))
    assert files == [
        f"records/sim_{d}_r0/run0{r}.json" for d in ("crossing", "one_line") for r in range(3)
    ]
    record = json.loads((tmp_path / "records/sim_one_line_r0/run02.json").read_text())
    assert record["status"] == "proposed" and record["run"] == 2
    assert capsys.readouterr().out.count("proposed, lines 0") == 6
    # Again: nothing is asked, every record is skipped.
    driver.main(["--dataset", "sim:one_line_r0", "--jobs", "3"])
    assert capsys.readouterr().out.count("record exists, skipped") == 3 and not driver.requests[6:]
    with pytest.raises(SystemExit):
        driver.main(["--dataset", "sim:one_line_r0", "--jobs", "0"])
    # No record beyond the configured runs (three here), and none for no run.
    for runs in ("4", "0"):
        with pytest.raises(SystemExit):
            driver.main(["--dataset", "sim:one_line_r0", "--runs", runs])
    assert len(list(tmp_path.rglob("run*.json"))) == 6
    driver.main(["--dataset", "sim:one_line_r0", "--runs", "2"])
    assert capsys.readouterr().out.count("record exists, skipped") == 2


def test_main_runs_stale_records_again_and_keeps_the_rest(driver, tmp_path, monkeypatch, capsys):
    cfg, nothing = main_setup(driver, tmp_path, monkeypatch)
    driver.script += [text_reply(nothing)] * 3
    driver.main(["--dataset", "sim:one_line_r0"])
    cfg["repairs"] = 0  # a setting changes after the batch
    capsys.readouterr()
    driver.main(["--dataset", "sim:one_line_r0"])
    out = capsys.readouterr().out
    assert out.count("changed), run again with --redo-stale") == 3 and "repairs" in out
    assert len(driver.requests) == 3
    # The batch under the new setting stops after one run...
    driver.script += [text_reply(nothing)]
    driver.main(["--dataset", "sim:one_line_r0", "--redo-stale", "--runs", "1"])
    assert "run 0: record is stale (" in capsys.readouterr().out
    # ...and the same command goes on from there: the run already made again is kept.
    driver.script += [text_reply(nothing)] * 2
    driver.main(["--dataset", "sim:one_line_r0", "--redo-stale"])
    out = capsys.readouterr().out
    assert out.count("record exists, skipped") == 1 and out.count("running again") == 2
    assert len(driver.requests) == 6 and not driver.script
    for run in range(3):
        record = driver.read_record(tmp_path / f"records/sim_one_line_r0/run0{run}.json")
        assert record["repairs"] == 0
    # --redo runs every record again, stale or not.
    driver.script += [text_reply(nothing)] * 3
    driver.main(["--dataset", "sim:one_line_r0", "--redo"])
    assert len(driver.requests) == 9 and not driver.script


def test_main_asks_for_each_record_once(driver, tmp_path, monkeypatch):
    cfg, nothing = main_setup(driver, tmp_path, monkeypatch)
    only = [s for s in driver.suite(cfg) if s.name == "one_line_r0"]
    monkeypatch.setattr(driver, "suite", lambda cfg: only)
    driver.script += [text_reply(nothing)] * 3
    # The same dataset three times over: named twice and again through --all-sims.
    driver.main(
        [
            "--dataset",
            "sim:one_line_r0",
            "--dataset",
            "sim:one_line_r0",
            "--all-sims",
            "--jobs",
            "4",
        ]
    )
    assert len(driver.requests) == 3 and not driver.script
    assert len(list(tmp_path.rglob("run*.json"))) == 3


def test_main_starts_nothing_after_an_interrupt(driver, tmp_path, monkeypatch):
    """Ctrl-C in the main thread: the run in flight finishes, the queued ones are not made."""
    import threading

    cfg, nothing = main_setup(driver, tmp_path, monkeypatch)
    started, release = threading.Event(), threading.Event()

    def slow(request):
        started.set()
        assert release.wait(10)
        return text_reply(nothing)

    def interrupted(futures):
        assert started.wait(10)
        threading.Timer(0.3, release.set).start()
        raise KeyboardInterrupt
        yield  # pragma: no cover

    monkeypatch.setattr(driver, "as_completed", interrupted)
    driver.script += [slow, slow, slow]
    with pytest.raises(KeyboardInterrupt):
        driver.main(["--dataset", "sim:one_line_r0"])
    assert [p.name for p in sorted(tmp_path.rglob("run*.json"))] == ["run00.json"]
    assert len(driver.script) == 2


def test_main_starts_nothing_after_an_interrupt_while_queueing(driver, tmp_path, monkeypatch):
    """Ctrl-C before every run is queued: the queued ones are not made either."""
    import threading

    cfg, nothing = main_setup(driver, tmp_path, monkeypatch)
    started, release = threading.Event(), threading.Event()

    def slow(request):
        started.set()
        assert release.wait(10)
        return text_reply(nothing)

    class Pool(driver.ThreadPoolExecutor):
        def submit(self, *args, **kw):
            if getattr(self, "queued", 0) == 2:  # the third job is never queued
                assert started.wait(10)
                threading.Timer(0.3, release.set).start()
                raise KeyboardInterrupt
            self.queued = getattr(self, "queued", 0) + 1
            return super().submit(*args, **kw)

    monkeypatch.setattr(driver, "ThreadPoolExecutor", Pool)
    driver.script += [slow, slow, slow]
    with pytest.raises(KeyboardInterrupt):
        driver.main(["--dataset", "sim:one_line_r0"])
    assert [p.name for p in sorted(tmp_path.rglob("run*.json"))] == ["run00.json"]
    assert len(driver.script) == 2


def test_main_starts_nothing_after_a_record_cannot_be_written(driver, tmp_path, monkeypatch):
    cfg, nothing = main_setup(driver, tmp_path, monkeypatch)
    (tmp_path / "records").write_text("a file where the folder should be")
    driver.script += [text_reply(nothing)] * 3
    with pytest.raises(OSError):
        driver.main(["--dataset", "sim:one_line_r0"])
    assert len(driver.script) == 3  # found out before anything was asked
    # A record that cannot be written once its run is made: the runs behind it are not made.
    (tmp_path / "records").unlink()

    def full_disk(path, record):
        raise OSError("no space left")

    monkeypatch.setattr(driver, "write_record", full_disk)
    with pytest.raises(OSError, match="no space left"):
        driver.main(["--dataset", "sim:one_line_r0"])
    assert len(driver.script) == 2 and not list(tmp_path.rglob("run*.json*"))


def test_a_run_is_made_by_one_command_at_a_time(driver, tmp_path, monkeypatch, capsys):
    cfg, nothing = main_setup(driver, tmp_path, monkeypatch)
    folder = tmp_path / "records/sim_one_line_r0"
    folder.mkdir(parents=True)

    def names():
        return sorted(p.name for p in folder.iterdir())

    def main(*more):
        capsys.readouterr()
        driver.main(["--dataset", "sim:one_line_r0", *more])
        return capsys.readouterr().out

    # Another command holds run 1: it is left alone, the others are made.
    held = driver.claim(folder / "run01.json")
    assert held is not None and driver.claim(folder / "run01.json") is None
    driver.script += [text_reply(nothing)] * 2
    assert "run 1: another command is making this run, skipped" in main()
    assert names() == ["run00.json", "run01.json.lock", "run02.json"] and not driver.script
    driver.release(held)
    assert names() == ["run00.json", "run02.json"]
    # The file of a command that was killed holds nothing: the run is made, the file removed.
    (folder / "run01.json.lock").touch()
    driver.script += [text_reply(nothing)]
    main()
    assert names() == ["run00.json", "run01.json", "run02.json"] and not driver.script

    # A run another command made between the listing and the claim is not made again.
    made = (folder / "run01.json").read_text()
    (folder / "run01.json").unlink()
    claim = driver.claim

    def meanwhile(write):
        def late_claim(path):
            write(path)  # the other command finishes just now
            return claim(path)

        monkeypatch.setattr(driver, "claim", late_claim)

    meanwhile(lambda path: path.write_text(made))
    n = len(driver.requests)
    assert "run 1: made meanwhile by another command, skipped" in main()
    assert len(driver.requests) == n and (folder / "run01.json").read_text() == made
    # Nor under --redo, where a whole record written meanwhile is the replacement asked for...
    meanwhile(lambda path: path.write_text(path.read_text() + "\n"))
    assert "run 0: made meanwhile by another command, skipped" in main("--redo", "--runs", "1")
    assert len(driver.requests) == n

    # ...but a file that is not a whole record of the run, or one of other settings, is not it.
    def other_settings(path):
        path.write_text(json.dumps({**json.loads(path.read_text()), "effort": "low"}))

    for n_made, write in enumerate((lambda path: path.write_text(made), other_settings), 1):
        meanwhile(write)
        driver.script += [text_reply(nothing)]
        assert "run 0: proposed" in main("--redo", "--runs", "1")
        record = driver.read_record(folder / "run00.json")
        assert (record["run"], record["effort"]) == (0, cfg["effort"])
        assert len(driver.requests) == n + n_made and not driver.script
    # Nor is a record of other settings the run that was missing.
    stale = json.dumps({**json.loads(made), "effort": "low"})
    (folder / "run01.json").unlink()
    meanwhile(lambda path: path.write_text(stale))
    driver.script += [text_reply(nothing)]
    assert "run 1: proposed" in main()
    assert driver.read_record(folder / "run01.json")["effort"] == cfg["effort"]
    n = len(driver.requests)
    # The same when the other command writes while this one is still listing the
    # runs: the hash of the file is taken before the run is judged to be needed.
    monkeypatch.setattr(driver, "claim", claim)
    needs_run = driver.needs_run

    def slow_listing(path, *rest):
        answer = needs_run(path, *rest)
        path.write_text(path.read_text() + "\n")  # replaced just after it was judged
        return answer

    with monkeypatch.context() as patch:
        patch.setattr(driver, "needs_run", slow_listing)
        assert "run 0: made meanwhile by another command, skipped" in main("--redo", "--runs", "1")
    assert len(driver.requests) == n
    # A run that breaks off gives its claim back.
    driver.script[:] = [lambda request: 1 / 0]
    with pytest.raises(ZeroDivisionError):
        driver.main(["--dataset", "sim:one_line_r0", "--redo", "--runs", "1"])
    assert names() == ["run00.json", "run01.json", "run02.json"]


def test_a_record_is_written_whole_or_not_at_all(driver, tmp_path, monkeypatch):
    path = tmp_path / "sim_x" / "run00.json"
    usage = {"input_tokens": 3, "output_tokens": 2, "requests": 1}
    first = {"run": 0, "status": "invalid", "usage": usage, "bins": [40, 80]}
    driver.write_record(path, first)
    assert driver.read_record(path) == first

    fdopen = driver.os.fdopen

    class BreaksOff:
        """A file that takes five characters and then has no room."""

        def __init__(self, handle, mode):
            self.file = fdopen(handle, mode)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.file.close()

        def write(self, text):
            self.file.write(text[:5])
            raise OSError(28, "No space left on device")

    second = {"run": 0, "status": "proposed", "usage": usage}
    with monkeypatch.context() as patch:
        patch.setattr(driver.os, "fdopen", BreaksOff)
        with pytest.raises(OSError):
            driver.write_record(path, second)
    # The record that was there is intact and no half file is left beside it.
    assert driver.read_record(path) == first
    assert [p.name for p in path.parent.iterdir()] == ["run00.json"]

    # Each write has a file of its own: one that fails does not take the other's with it.
    partials = []
    mkstemp = driver.tempfile.mkstemp

    def recorded(**kw):
        handle, name = mkstemp(**kw)
        partials.append(name)
        return handle, name

    monkeypatch.setattr(driver.tempfile, "mkstemp", recorded)
    driver.write_record(path, second)
    driver.write_record(path, first)
    assert len(set(partials)) == 2 and all(Path(p).parent == path.parent for p in partials)
    assert driver.read_record(path) == first
    assert [p.name for p in path.parent.iterdir()] == ["run00.json"]


def test_main_runs_again_where_the_file_is_not_a_record(driver, tmp_path, monkeypatch, capsys):
    cfg, nothing = main_setup(driver, tmp_path, monkeypatch)
    driver.script += [text_reply(nothing)] * 5
    driver.main(["--dataset", "sim:one_line_r0"])
    path = tmp_path / "records/sim_one_line_r0/run01.json"
    path.write_text(path.read_text()[:40])  # cut short
    assert driver.read_record(path) is None
    capsys.readouterr()
    driver.main(["--dataset", "sim:one_line_r0"])
    out = capsys.readouterr().out
    assert out.count("record exists, skipped") == 2
    assert "run 1: the file is not a whole record of this run, running again" in out
    whole = driver.read_record(path)
    assert whole["status"] == "proposed" and len(driver.script) == 1
    # A JSON object without the fields the scorer reads is not a record either.
    for missing in ("status", "usage", "run"):
        path.write_text(json.dumps({k: v for k, v in whole.items() if k != missing}))
        assert driver.read_record(path) is None
    path.write_text(json.dumps({**whole, "usage": {"input_tokens": 1}}))
    assert driver.read_record(path) is None
    # Nor one whose bin sizes are not a list of whole numbers.
    for bins in ([40, None, 160], "40", None, [40.5]):
        path.write_text(json.dumps({**whole, "bins": bins}))
        assert driver.read_record(path) is None
    # Nor is one whose status is none a run can end with.
    for status in (None, "done", 1, ["proposed"]):
        path.write_text(json.dumps({**whole, "status": status}))
        assert driver.read_record(path) is None
    # A run that says it has a proposal must store one; an invalid run need not.
    path.write_text(json.dumps({**whole, "proposal_data": ["not", "an", "object"]}))
    assert driver.read_record(path) is None
    no_proposal = {k: v for k, v in whole.items() if k != "proposal_data"}
    path.write_text(json.dumps({**no_proposal, "status": "invalid"}))
    assert driver.read_record(path)["status"] == "invalid"
    path.write_text(json.dumps(no_proposal))
    assert driver.read_record(path) is None
    # A proposal that is an object but malformed inside: caught when the panels are known.
    broken = {**whole, "proposal_data": {**whole["proposal_data"], "n_lines": 1, "lines": [None]}}
    path.write_text(json.dumps(broken))
    assert driver.read_record(path) is not None and driver.read_record(path, 1) is None
    with pytest.raises(RecordError, match="malformed"):
        parse_proposal(broken["proposal_data"], 1)
    with pytest.raises(RecordError, match="malformed"):
        parse_proposal(["not", "an", "object"], 1)
    driver.main(["--dataset", "sim:one_line_r0"])
    assert driver.read_record(path)["usage"]["requests"] >= 1 and not driver.script


def test_a_copy_of_another_run_is_not_that_run(driver, tmp_path, monkeypatch, capsys):
    cfg, nothing = main_setup(driver, tmp_path, monkeypatch)
    driver.script += [text_reply(nothing)] * 4
    driver.main(["--dataset", "sim:one_line_r0"])
    folder = tmp_path / "records/sim_one_line_r0"
    (folder / "run01.json").write_text((folder / "run00.json").read_text())
    assert driver.run_of_path(folder / "run01.json") == 1
    assert driver.run_of_path(folder / "runs.json") is None
    assert driver.read_record(folder / "run00.json")["run"] == 0
    assert driver.read_record(folder / "run01.json") is None
    # The scorer names the file; the driver makes the run again.
    scorer = load_script("judge_score_sims")
    assert scorer.broken_records(folder, driver) == ["sim_one_line_r0/run01.json"]
    capsys.readouterr()
    driver.main(["--dataset", "sim:one_line_r0"])
    assert "run 1: the file is not a whole record of this run" in capsys.readouterr().out
    assert driver.read_record(folder / "run01.json")["run"] == 1 and not driver.script
    assert scorer.broken_records(folder, driver) == []


def test_main_stops_cleanly_on_a_transient_failure(driver, tmp_path, monkeypatch):
    anthropic = pytest.importorskip("anthropic")
    import httpx2

    cfg, nothing = main_setup(driver, tmp_path, monkeypatch)

    def fail(request):
        raise anthropic.APITimeoutError(
            request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
        )

    driver.script += [text_reply(nothing), fail, text_reply(nothing)]
    with pytest.raises(SystemExit, match="written for it; run the same command again"):
        driver.main(["--dataset", "sim:one_line_r0"])
    # Serial: run 0 is kept, run 1 failed and wrote nothing, run 2 was not started.
    assert [p.name for p in sorted(tmp_path.rglob("run*.json"))] == ["run00.json"]
    assert len(driver.script) == 1
    # A stream cut short again and again stops the batch the same way.
    driver.script[:] = [lambda request: (_ for _ in ()).throw(driver.IncompleteReplyError("cut"))]
    with pytest.raises(SystemExit, match="stopped by IncompleteReplyError"):
        driver.main(["--dataset", "sim:one_line_r0"])
    # With --redo the same command would make the saved runs again: the message says so.
    driver.script[:] = [text_reply(nothing), fail]
    with pytest.raises(SystemExit) as stop:
        driver.main(["--dataset", "sim:one_line_r0", "--redo"])
    assert "--redo cannot go on from here" in str(stop.value) and not driver.script
    assert "Made again before the stop: sim:one_line_r0 run 0. Every other" in str(stop.value)
    # Anything else is a bug and is raised as it is.
    driver.script[:] = [lambda request: 1 / 0]
    with pytest.raises(ZeroDivisionError):
        driver.main(["--dataset", "sim:one_line_r0"])


def test_dataset_names(driver):
    assert len(driver.load_dataset("sim:four_lines_pair_r0", driver.cfg)) == 2
    with pytest.raises(ValueError, match="no simulation named"):
        driver.load_dataset("sim:nope", driver.cfg)
    with pytest.raises(ValueError, match="unknown dataset"):
        driver.load_dataset("cepheids", driver.cfg)
    path = driver.record_path(Path("somewhere"), "sim:four_lines_pair", 3)
    assert path == Path("somewhere/sim_four_lines_pair/run03.json")


# ---------------------------------------------------------------- scoring from records


def fake_record(
    proposal,
    status="proposed",
    run=0,
    sim=None,
    key="proposal_data",
    prompt="abc",
    second_role=False,
):
    record = {
        "run": run,
        "data_sha256": panels_sha256(sim.panels) if sim is not None else None,
        "status": status,
        "model": "claude-opus-5-5",
        "prompt_sha256": prompt,
        "effort": "high",
        "second_role": second_role,
        "bins": [160, 40, 80],
        "usage": {"input_tokens": 10, "output_tokens": 5, "requests": 2},
    }
    if proposal is not None:
        record[key] = proposal_to_json(proposal)
    return record


def numbered(records):
    return [{**r, "run": i} for i, r in enumerate(records)]


SCORE_CFG = {
    "match_sigma": 3.0,
    "match_tol": 0.03,
    "min_support": 0.5,
    "runs": 8,
    "consensus_line_sigma": 1.0,
    "suite_pass_rate": 0.9,
    "kind_pass_rate": 0.8,
    "alt_support": 0.5,
}


def test_the_bar_is_on_the_consensus(suite):
    scorer = load_script("judge_score_sims")
    sim = suite["cepheid_like"]
    truth = sim.truth_proposal()
    sigma = sim.lines[0].sigma[0]
    stray = Line("X", (Trace(0, ((0.0, 11.0), (1.0, 10.0))),), "low")
    rng = np.random.default_rng(5)
    good = [fake_record(shifted(truth, dy)) for dy in rng.normal(0, 0.1 * sigma, 5)]
    three = [fake_record(shifted(truth, extra=stray))] * 2
    lost = fake_record(None, "invalid")

    # Five runs of eight with the true K, two with a stray third line, one with no record.
    out = scorer.score_simulation(sim, numbered([*good, *three, lost]), SCORE_CFG)
    assert out["complete"] and out["n_runs_required"] == 8 and out["n_usable"] == 7
    assert out["status"] == {"proposed": 7, "passed": 0, "failed": 0, "invalid": 1}
    assert out["k_votes"] == {"2": 5, "3": 2} and out["k_true_votes"] == 5
    assert out["k_correct_rate"] == pytest.approx(5 / 8)  # single runs: reported, not the bar
    cons = out["consensus"]
    assert (cons["k"], cons["n_extra"], cons["n_found"]) == (2, 2, 2)
    assert cons["support"] == {"T1": 7 / 8, "T2": 7 / 8}
    assert cons["line_error_max"] < 0.2 and abs(cons["em"]["log_lik_gap"]) < 0.05
    assert out["consensus_right"] and out["meets_bar"]
    assert out["tokens"] == {"input_tokens": 80, "output_tokens": 40, "requests": 16}
    assert (
        "em" not in scorer.score_simulation(sim, numbered(good), SCORE_CFG, em=False)["consensus"]
    )

    # The true K from exactly half of all runs is not a majority, whatever the consensus keeps.
    half = scorer.score_simulation(
        sim, numbered([*good[:4], *three, lost, lost]), SCORE_CFG, em=False
    )
    assert half["consensus"]["k"] == 2 and half["k_true_votes"] == 4
    assert not half["consensus_right"] and not half["meets_bar"]
    # Runs that are missing count like runs without a record.
    assert not scorer.score_simulation(sim, numbered(good[:4]), SCORE_CFG, em=False)[
        "consensus_right"
    ]

    # The right K with a line too far from the truth is not right.
    off = [fake_record(shifted(truth, 1.5 * sigma))] * 8
    far = scorer.score_simulation(sim, numbered(off), SCORE_CFG, em=False)
    assert far["consensus"]["k"] == 2 and far["consensus"]["n_found"] == 2
    assert far["consensus"]["line_error_max"] > 1.0 and not far["consensus_right"]

    # A proposal the second role rejected is not used.
    rejected = [fake_record(truth, "passed")] * 4 + [fake_record(truth, "failed")] * 4
    out = scorer.score_simulation(sim, numbered(rejected), SCORE_CFG, em=False)
    assert out["n_usable"] == 4 and not out["consensus_right"]

    # Completeness is about the run numbers.
    assert not scorer.score_simulation(sim, numbered(good), SCORE_CFG, em=False)["complete"]
    twice = [*numbered([*good, *three]), {**lost, "run": 0}]
    assert not scorer.score_simulation(sim, twice, SCORE_CFG, em=False)["complete"]


def test_the_bar_where_there_is_no_line_and_where_lines_blend(suite):
    scorer = load_script("judge_score_sims")
    blank = suite["background_only"]
    empty, one = Proposal(()), suite["one_line"].truth_proposal()
    none = scorer.score_simulation(blank, [], SCORE_CFG)
    assert none["n_runs"] == 0 and "meets_bar" not in none
    out = scorer.score_simulation(
        blank, numbered([fake_record(empty)] * 5 + [fake_record(one)] * 3), SCORE_CFG
    )
    assert out["consensus"]["k"] == 0 and out["consensus_right"] and out["meets_bar"]
    tie = scorer.score_simulation(
        blank, numbered([fake_record(empty)] * 4 + [fake_record(one)] * 4), SCORE_CFG
    )
    assert tie["consensus"]["k_tied"] and not tie["consensus_right"]
    # Silence is not a vote for "no line".
    silent = scorer.score_simulation(
        blank, numbered([fake_record(empty)] * 4 + [fake_record(None, "invalid")] * 4), SCORE_CFG
    )
    assert silent["consensus"]["k"] == 0 and not silent["consensus_right"]
    nothing = scorer.score_simulation(
        suite["one_line"], numbered([fake_record(None, "invalid")] * 8), SCORE_CFG
    )
    assert nothing["n_usable"] == 0 and "consensus" not in nothing and not nothing["meets_bar"]

    # Two lines that make one ridge: the true K has to be on the table.
    blended = suite["parallel_2sigma"]
    lower = shifted(blended.truth_proposal(), drop="T2")
    sure = fake_record(Proposal(lower.lines, "high"))
    hedged = fake_record(Proposal(lower.lines, "high", alternatives=((2, "the crest is flat"),)))
    both = fake_record(blended.truth_proposal())
    out = scorer.score_simulation(blended, numbered([hedged] * 4 + [sure] * 4), SCORE_CFG, em=False)
    assert out["consensus"]["k"] == 1 and out["n_naming_true_k"] == 4
    assert out["names_true_k"] and out["meets_bar"] and not out["consensus_right"]
    out = scorer.score_simulation(blended, numbered([hedged] * 3 + [sure] * 5), SCORE_CFG, em=False)
    assert not out["names_true_k"] and not out["meets_bar"]
    # A run that gives the true K counts like one that names it.
    out = scorer.score_simulation(
        blended, numbered([hedged] * 2 + [both] * 2 + [sure] * 4), SCORE_CFG, em=False
    )
    assert out["n_naming_true_k"] == 4 and out["meets_bar"]
    silent = scorer.score_simulation(
        blended, numbered([fake_record(None, "invalid")] * 8), SCORE_CFG, em=False
    )
    assert not silent["meets_bar"]


def test_the_verdict_on_the_suite():
    scorer = load_script("judge_score_sims")

    def cases(right, blended=5, complete=True):
        """Five datasets of each of nine separable kinds (``right[i]`` of them right) and one that is not."""
        out = {}
        for i, n_right in enumerate(right):
            for r in range(5):
                out[f"kind{i}_r{r}"] = {
                    "kind": f"kind{i}",
                    "separable": True,
                    "complete": complete,
                    "meets_bar": r < n_right,
                }
        for r in range(5):
            out[f"blend_r{r}"] = {
                "kind": "blend",
                "separable": False,
                "complete": True,
                "meets_bar": r < blended,
            }
        return out

    all_right = scorer.score_suite(cases([5] * 9), SCORE_CFG)
    assert all_right["meets_bar"] is True and all_right["complete"]
    assert (all_right["n_separable"], all_right["n_separable_right"]) == (45, 45)
    assert all_right["kinds"]["kind0"] == {
        "separable": True,
        "n": 5,
        "n_right": 5,
        "meets_bar": True,
    }
    # 41 of 45 with no kind below 4 of 5: met. 40 of 45: not met.
    assert scorer.score_suite(cases([4, 4, 4, 4, 5, 5, 5, 5, 5]), SCORE_CFG)["meets_bar"] is True
    assert scorer.score_suite(cases([4, 4, 4, 4, 4, 5, 5, 5, 5]), SCORE_CFG)["meets_bar"] is False
    # 43 of 45, but one kind with 3 of 5: not met.
    lopsided = scorer.score_suite(cases([3, 5, 5, 5, 5, 5, 5, 5, 5]), SCORE_CFG)
    assert lopsided["n_separable_right"] == 43 and lopsided["meets_bar"] is False
    assert not lopsided["kinds"]["kind0"]["meets_bar"]
    # Every inseparable dataset has to have the true K on the table.
    assert scorer.score_suite(cases([5] * 9, blended=4), SCORE_CFG)["meets_bar"] is False
    # No verdict before every dataset has its runs; a dataset without records does not count as right.
    assert scorer.score_suite(cases([5] * 9, complete=False), SCORE_CFG)["meets_bar"] is None
    unscored = {
        **cases([5] * 9),
        "kind0_r0": {"kind": "kind0", "separable": True, "complete": False},
    }
    assert scorer.score_suite(unscored, SCORE_CFG)["kinds"]["kind0"]["n_right"] == 4


def test_scoring_survives_a_consensus_without_an_offset(suite):
    """Each line seen in one panel only: K and the lines are scored, the EM check is not run."""
    scorer = load_script("judge_score_sims")
    cfg = {**SCORE_CFG, "runs": 1}
    sim = suite["cepheid_like"]
    truth = sim.truth_proposal()
    split = Proposal(
        tuple(Line(ln.label, (ln.traces[i],), "high") for i, ln in enumerate(truth.lines)), "high"
    )
    out = scorer.score_simulation(sim, [fake_record(split)], cfg)
    assert out["k_correct_rate"] == 1.0 and out["complete"] and out["meets_bar"]
    assert "no line is traced in both" in out["consensus"]["em"]["unavailable"]
    # One run with both lines in both panels: one offset, so no spread, and still valid JSON.
    out = scorer.score_simulation(sim, [fake_record(truth)], cfg)
    assert out["offset_error_median"] == pytest.approx(0.0, abs=1e-9)
    assert out["offset_error_sd"] is None
    text = json.dumps(scorer.jsonable({**out, "x": float("nan"), "y": [np.float64("inf")]}))
    assert json.loads(text, parse_constant=pytest.fail)["x"] is None


def test_records_fingerprint_follows_names_and_contents(tmp_path):
    scorer = load_script("judge_score_sims")
    folder = tmp_path / "sim_a"
    folder.mkdir()
    (folder / "run00.json").write_text("{}")
    first = scorer.records_sha256(tmp_path)
    assert first == scorer.records_sha256(tmp_path)
    (tmp_path / "notes.txt").write_text("not a record")
    assert scorer.records_sha256(tmp_path) == first
    (folder / "run00.json").write_text('{"run": 0}')
    changed = scorer.records_sha256(tmp_path)
    assert changed != first
    (folder / "run00.json").rename(folder / "run01.json")
    assert scorer.records_sha256(tmp_path) not in (first, changed)


def test_score_script_writes_its_summary(suite, tmp_path, monkeypatch):
    scorer = load_script("judge_score_sims")
    cfg = scorer.load_run("judge")
    n_runs = cfg["runs"]
    sims = {s.name: s for s in simulation_suite(cfg["sim_seed"], cfg["realizations"])}

    prompt = load_script("judge_propose").prompt_hash(cfg)
    assert scorer.load_driver().procedure(cfg) == {
        "prompt_sha256": prompt,
        "model": "claude-opus-5-5",
        "effort": "high",
        "second_role": False,
        "bins": [40, 80, 160],
        "max_tokens": 125000,
        "repairs": 2,
        "max_rounds": None,
        "messages_sha256": scorer.load_driver().BEFORE_STORED["messages_sha256"][False],
    }

    def write(name, runs, sim=None, **kw):
        folder = tmp_path / "records" / f"sim_{name}"
        folder.mkdir(parents=True, exist_ok=True)
        for run in runs:
            record = fake_record(
                sims[name].truth_proposal(),
                run=run,
                sim=sim or sims[name],
                **{"prompt": prompt, **kw},
            )
            (folder / f"run{run:02d}.json").write_text(json.dumps(record))

    def score():
        out = tmp_path / "judge_sims.json"
        scorer.main(["--records", str(tmp_path / "records"), "--out", str(out)])
        return json.loads(out.read_text(), parse_constant=pytest.fail)

    # One dataset with all its runs and nothing wrong: scored, but no verdict on the suite.
    write("one_line_r0", range(n_runs))
    result = score()
    assert result["n_simulations_scored"] == 1 and result["n_simulations"] == 50
    one = result["simulations"]["one_line_r0"]
    assert one["complete"] and one["consensus_right"] and one["kind"] == "one_line"
    assert result["records_sha256"] == scorer.records_sha256(tmp_path / "records")
    # Written through a file of its own that is gone afterwards.
    assert [p.name for p in tmp_path.iterdir() if p.is_file()] == ["judge_sims.json"]
    assert one["consensus"]["em"]["log_lik_gap"] == pytest.approx(0.0, abs=0.05)
    assert scorer.missing_em(result["simulations"]) == []
    # Each dataset's scores say which points and truth they are of, scored or not.
    for name in ("one_line_r0", "four_lines_pair_r3"):
        assert result["simulations"][name]["inputs_sha256"] == simulation_sha256(sims[name])
    # The scores say which settings they were made with.
    assert result["bins"] == [40, 80, 160]
    assert result["bar"] == {k: cfg[k] for k in scorer.BAR_SETTINGS}
    assert result["scoring"] == {k: cfg[k] for k in scorer.SCORING_SETTINGS}
    assert {"match_tol", "min_support", "match_sigma"} <= set(result["scoring"])
    assert not result["complete"] and result["meets_bar"] is None
    assert result["kinds"]["one_line"] == {
        "separable": True,
        "n": 5,
        "n_right": 1,
        "meets_bar": False,
    }
    assert result["model"] == "claude-opus-5-5" and result["second_role"] is False
    assert result["prompt_sha256"] == prompt
    assert result["bar"]["suite_pass_rate"] == 0.9 and result["bar"]["kind_pass_rate"] == 0.8
    assert result["simulations"]["four_lines_pair_r3"]["n_runs"] == 0
    assert result["tokens"]["requests"] == 2 * n_runs

    # Only the full scores of the configured records go to the file the paper reads:
    # other records, or scores without the EM comparison, need a named file.
    for arguments in (["--records", str(tmp_path / "records")], ["--no-em"]):
        with pytest.raises(SystemExit):
            scorer.main(arguments)
    with pytest.raises(SystemExit):
        scorer.main(["--records", str(tmp_path / "no_such_folder"), "--out", str(tmp_path / "x")])
    assert not (tmp_path / "x").exists()
    assert scorer.record_proposal({"status": "proposed", "proposal_data": []}, 1) is None
    # The file the paper reads takes complete scores only (here the paper's file and
    # records are these, and 49 datasets have no run yet).
    mine = {**cfg, "records": str(tmp_path / "records"), "cache": str(tmp_path / "paper.json")}
    with monkeypatch.context() as patch:
        patch.setattr(scorer, "load_run", lambda name: mine)
        with pytest.raises(SystemExit, match="runs are missing"):
            scorer.main([])
        assert not (tmp_path / "paper.json").exists()
        with pytest.raises(SystemExit):
            scorer.main(["--no-em", "--out", str(tmp_path / "paper.json")])
        patch.setattr(scorer, "score_suite", lambda cases, c: {"complete": True, "meets_bar": None})
        # Complete, but a separable dataset with a line has no EM comparison: not the paper's.
        with patch.context() as inner:
            real_score = scorer.score_simulation
            inner.setattr(
                scorer,
                "score_simulation",
                lambda sim, records, c, em=True: real_score(sim, records, c, em=False),
            )
            with pytest.raises(SystemExit, match="no EM comparison for one_line_r0"):
                scorer.main([])
            assert not (tmp_path / "paper.json").exists()
        # A run replaced while the scores are made: nothing is written.
        real = scorer.records_sha256
        calls = []
        patch.setattr(
            scorer, "records_sha256", lambda d: calls.append(d) or f"{real(d)}{len(calls)}"
        )
        with pytest.raises(SystemExit, match="changed while"):
            scorer.main([])
        assert not (tmp_path / "paper.json").exists()
    # A file that is none of the configured runs is named, to be moved away: the
    # driver would not write over it.
    stray = tmp_path / "records/sim_one_line_r0/run09.json"
    first_run = tmp_path / "records/sim_one_line_r0/run00.json"
    stray.write_text(first_run.read_text())
    with pytest.raises(SystemExit, match=r"move them out of .*: sim_one_line_r0/run09\.json$"):
        score()
    stray.unlink()
    # A file of a configured run that is not a whole record of it is named, to be made again.
    second_run = tmp_path / "records/sim_one_line_r0/run01.json"
    kept = second_run.read_text()
    second_run.write_text(first_run.read_text())
    with pytest.raises(SystemExit, match=r"run the driver again.*: sim_one_line_r0/run01\.json$"):
        score()
    second_run.write_text(kept)

    # A suite of two datasets, both complete: now there is a verdict.
    two = [sims["one_line_r0"], sims["crossing_r0"]]
    monkeypatch.setattr(scorer, "simulation_suite", lambda seed, realizations: two)
    write("crossing_r0", range(n_runs - 1))
    assert score()["meets_bar"] is None
    write("crossing_r0", [n_runs - 1])
    result = score()
    assert result["complete"] and result["meets_bar"] is True
    assert (result["n_separable"], result["n_separable_right"]) == (2, 2)

    # A record that does not belong to what is being validated stops the script: other
    # data, other instructions, another model, or a run made with the second role.
    write("crossing_r0", [0], sim=sims["one_line_r0"])
    with pytest.raises(SystemExit, match=r"sim_crossing_r0 run 0 \(data_sha256\)"):
        score()
    write("crossing_r0", [0], prompt="other instructions")
    with pytest.raises(SystemExit, match=r"sim_crossing_r0 run 0 \(prompt_sha256\)"):
        score()
    write("crossing_r0", [0], second_role=True, status="passed")
    with pytest.raises(
        SystemExit,
        match=r"sim_crossing_r0 run 0 \(second_role, max_tokens, max_rounds, messages_sha256\)",
    ):
        score()
    write("crossing_r0", [0])
    old = json.loads((tmp_path / "records/sim_crossing_r0/run01.json").read_text())
    del old["second_role"]  # a record of the first attempt does not say; it had the second role
    old["model"], old["effort"] = "another-model", "low"
    (tmp_path / "records/sim_crossing_r0/run01.json").write_text(json.dumps(old))
    with pytest.raises(
        SystemExit,
        match=r"sim_crossing_r0 run 1 \(model, effort, second_role, max_tokens, max_rounds, messages_sha256\)",
    ):
        score()
    write("crossing_r0", [1])
    old = json.loads((tmp_path / "records/sim_crossing_r0/run01.json").read_text())
    old["bins"] = [40, 80]
    (tmp_path / "records/sim_crossing_r0/run01.json").write_text(json.dumps(old))
    with pytest.raises(SystemExit, match=r"sim_crossing_r0 run 1 \(bins\)"):
        score()
