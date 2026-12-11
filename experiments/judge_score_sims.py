#!/usr/bin/env python
"""Score the visual judge on the simulation suite, from the stored records.

Reads ``experiments/judge/records/sim_<name>/run*.json`` (written by
``judge_propose.py``), compares the runs of each simulated dataset with its
truth and writes ``results/judge_sims.json`` (the ``cache`` of ``[judge]`` in
``runs.toml``; only complete scores with the EM comparison go there, anything
else needs ``--out``). Calls no API and is deterministic, so it is safe in
``make all``.

The unit that is judged is the **consensus** of the runs of a dataset
(``multiline.judge.consensus``), because that is what a fit would be started
from. A run without a usable proposal counts as a run that found no line and
has no vote on K. The bar was fixed before the runs (``runs.toml``,
``docs/PLAN_visual_judge_attempt2.md``):

- On a *separable* dataset the consensus is right (``consensus_right``) when
  its K is the true K, more than half of all runs gave that K, every true
  line is matched by a consensus line (``match_sigma``), and the worst
  consensus line lies within ``consensus_line_sigma`` of the truth.
- On a dataset that *cannot be separated by eye* the true K has to be on the
  table (``names_true_k``): it is the consensus K, or at least
  ``alt_support`` of all runs give it or name it as an alternative.
- The suite meets the bar when the consensus is right on at least
  ``suite_pass_rate`` of the separable datasets and on at least
  ``kind_pass_rate`` of each kind, and every inseparable dataset has the
  true K on the table.

Also reported, and not part of the bar: how the single runs did (votes for
K, ``k_correct_rate``, the line and offset errors of the runs with the true
K) and whether EM started from the consensus ends where EM started from the
truth ends.

The verdict on the suite (``meets_bar`` at the top level) is given only when
every dataset has exactly the configured runs (0 .. runs - 1); until then it
is null. A record that does not belong to what is being validated stops the
script: other data than the current simulation (``data_sha256``), other
instructions (``prompt_sha256``, which covers the zoom limit), another model
or effort, or a run made with the second role when the configured procedure
has none (or the reverse).

Usage:
    uv run python experiments/judge_score_sims.py
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from figures_and_tables.runconfig import load_run  # noqa: E402
from multiline.judge.consensus import consensus, robust_sd  # noqa: E402
from multiline.judge.schema import RecordError, em_start, parse_proposal  # noqa: E402
from multiline.judge.sims import (  # noqa: E402
    em_from_start,
    score_proposal,
    simulation_sha256,
    simulation_suite,
)

STATUSES = ("proposed", "passed", "failed", "invalid")
USABLE = ("proposed", "passed")  # a proposal the second role rejected is not used


def load_driver():
    """The driver script as a module (it is not in a package).

    The scorer asks it what the configured procedure is (``procedure``) and
    whether a record belongs to it (``stale_reason``), so that the two
    scripts cannot disagree. Importing it calls no API.
    """
    path = Path(__file__).with_name("judge_propose.py")
    spec = importlib.util.spec_from_file_location("judge_propose_for_the_scorer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Settings the scores depend on beyond the records: the bar, and how the
# simulations are drawn, lines matched and runs combined. The scores file
# stores both, so a change of any of them shows as scores to be made again.
BAR_SETTINGS = ("consensus_line_sigma", "suite_pass_rate", "kind_pass_rate", "alt_support")
SCORING_SETTINGS = ("runs", "realizations", "sim_seed", "match_tol", "min_support", "match_sigma")


def load_records(directory: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(directory.glob("run*.json"))]


# The code the scores come from (matching, consensus, scoring, both EM
# models). The scores store a hash of each file; the paper's number generator
# asks for new scores when one has changed.
SCORING_CODE = (
    "experiments/judge_score_sims.py",
    "multiline/judge/consensus.py",
    "multiline/judge/schema.py",
    "multiline/judge/sims.py",
    "multiline/judge/render.py",
    "multiline/em_with_lane.py",
    "multiline/joint_em.py",
    "multiline/joint.py",
    "multiline/mcmc.py",
    "multiline/utils.py",
)


def code_sha256() -> dict[str, str]:
    """A hash of every file of ``SCORING_CODE`` as it is on disk."""
    return {name: hashlib.sha256((REPO / name).read_bytes()).hexdigest() for name in SCORING_CODE}


def broken_records(directory: Path, driver, n_panels=None) -> list[str]:
    """Files under ``directory`` that are not whole records of the run their name gives."""
    return [
        f"{directory.name}/{p.name}"
        for p in sorted(directory.glob("run*.json"))
        if driver.read_record(p, n_panels) is None
    ]


def records_sha256(directory: Path) -> str:
    """One fingerprint of every record under ``directory`` (names and contents).

    The scores file stores it, so that whoever reads the scores (the paper's
    number generator) can tell that they were made from the records on disk.
    """
    digest = hashlib.sha256()
    for path in sorted(directory.glob("sim_*/run*.json")):
        digest.update(path.relative_to(directory).as_posix().encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def record_proposal(record, n_panels):
    """The proposal of a usable record in data coordinates, or None."""
    obj = record.get("proposal_data") if record.get("status") in USABLE else None
    if not isinstance(obj, dict):
        return None
    try:
        return parse_proposal(obj, n_panels)
    except RecordError:
        return None


def em_check(sim, cons, default_sigma):
    """EM from the consensus start and from the truth: where each ends.

    ``{"unavailable": reason}`` when the consensus gives no start (no line
    traced in both panels, so no offset).
    """
    out = {}
    for name, proposal in (("truth", sim.truth_proposal()), ("judge", cons.proposal)):
        try:
            start = em_start(proposal, sim.n_panels, default_sigma)
        except ValueError as err:
            return {"unavailable": f"{name}: {err}"}
        fit = em_from_start(sim, start)
        out[name] = {"log_lik": fit["log_lik"], "d": [float(v) for v in fit["d"]]}
    out["log_lik_gap"] = out["judge"]["log_lik"] - out["truth"]["log_lik"]
    return out


def score_simulation(sim, records, cfg, em=True) -> dict:
    """Scores of one simulated dataset from its records (see the module docstring)."""
    y_scale = float(max(p[1].max() for p in sim.panels) - min(p[1].min() for p in sim.panels))
    n_required = cfg["runs"]
    out = {
        "kind": sim.kind or sim.name,
        "inputs_sha256": simulation_sha256(sim),  # the points and the truth these scores are of
        "k_true": sim.k,
        "separable": sim.separable,
        "n_panels": sim.n_panels,
        "n_points": [len(p[0]) for p in sim.panels],
        "n_runs": len(records),
        "n_runs_required": n_required,
        "complete": sorted(r.get("run", -1) for r in records) == list(range(n_required)),
        "status": {s: sum(r["status"] == s for r in records) for s in STATUSES},
        "tokens": {
            k: int(sum(r["usage"][k] for r in records))
            for k in ("input_tokens", "output_tokens", "requests")
        },
    }
    if not records:
        return out
    n_all = max(len(records), n_required)  # a missing run found nothing either
    usable = [p for r in records if (p := record_proposal(r, sim.n_panels)) is not None]
    votes = {}
    for p in usable:
        votes[p.n_lines] = votes.get(p.n_lines, 0) + 1
    out["n_usable"] = len(usable)
    out["k_votes"] = {str(k): v for k, v in sorted(votes.items())}
    out["k_true_votes"] = votes.get(sim.k, 0)
    out["k_correct_rate"] = votes.get(sim.k, 0) / len(records)
    out["confidence"] = {
        c: sum(p.confidence == c for p in usable) for c in ("low", "medium", "high")
    }
    out["n_naming_true_k"] = sum(
        p.n_lines == sim.k or sim.k in [k for k, _ in p.alternatives] for p in usable
    )
    scores = [score_proposal(p, sim, cfg["match_sigma"]) for p in usable if p.n_lines == sim.k]
    if scores and sim.k:
        errors = np.array([[s["errors"][ln.label] for ln in sim.lines] for s in scores], float)
        out["line_error_median"] = float(np.nanmedian(errors))
        out["line_error_max"] = float(np.nanmax(errors))
        out["lines_found_rate"] = float(np.mean([s["n_found"] == sim.k for s in scores]))
        offs = [s["offset_error"] for s in scores if s.get("offset_error") is not None]
        if offs:
            out["offset_error_median"] = float(np.median(offs))
            out["offset_error_sd"] = robust_sd(offs) if len(offs) > 1 else None
    right, k_consensus = False, None
    if usable:
        cons = consensus(usable, y_scale, cfg["match_tol"], cfg["min_support"], n_runs=n_all)
        k_consensus = cons.k
        out["consensus"] = {
            "k": cons.k,
            "k_modal": cons.k_modal,
            "k_tied": cons.k_tied,
            "n_extra": cons.n_extra,
            "support": {c.label: c.support for c in cons.lines},
            "dropped": [list(d) for d in cons.dropped],
        }
        majority = 2 * votes.get(sim.k, 0) > n_all
        right = cons.k == sim.k and majority
        if cons.k == sim.k and sim.k:
            s = score_proposal(cons.proposal, sim, cfg["match_sigma"])
            out["consensus"]["n_found"] = s["n_found"]
            out["consensus"]["line_error_max"] = s["max_error"]
            out["consensus"]["offset_error"] = s.get("offset_error")
            right = bool(
                right
                and s["n_found"] == sim.k
                and s["max_error"] is not None
                and s["max_error"] <= cfg["consensus_line_sigma"]
            )
            if em:
                sigma0 = float(np.median([v for ln in sim.lines for v in ln.sigma]))
                out["consensus"]["em"] = em_check(sim, cons, sigma0)
    out["consensus_right"] = bool(right)
    out["names_true_k"] = bool(
        k_consensus == sim.k or out["n_naming_true_k"] >= cfg["alt_support"] * n_all
    )
    out["meets_bar"] = out["consensus_right"] if sim.separable else out["names_true_k"]
    return out


def missing_em(cases) -> list[str]:
    """Separable datasets with a true line whose EM comparison was not made (the paper counts them)."""
    return [
        name
        for name, s in cases.items()
        if s["separable"]
        and s["k_true"] > 0
        and s["n_runs"]
        and not np.isfinite(s.get("consensus", {}).get("em", {}).get("log_lik_gap", np.nan))
    ]


def score_suite(cases, cfg) -> dict:
    """The verdict on the suite from the scores of its datasets ({name: scores})."""
    kinds = {}
    for s in cases.values():
        k = kinds.setdefault(s["kind"], {"separable": s["separable"], "n": 0, "n_right": 0})
        k["n"] += 1
        k["n_right"] += bool(s.get("meets_bar"))
    for k in kinds.values():
        rate = cfg["kind_pass_rate"] if k["separable"] else 1.0
        k["meets_bar"] = bool(k["n_right"] >= rate * k["n"])
    separable = [k for k in kinds.values() if k["separable"]]
    n_sep, n_right = sum(k["n"] for k in separable), sum(k["n_right"] for k in separable)
    complete = all(s["complete"] for s in cases.values())
    met = (
        n_sep > 0
        and n_right >= cfg["suite_pass_rate"] * n_sep
        and all(k["meets_bar"] for k in kinds.values())
    )
    return {
        "kinds": kinds,
        "n_separable": n_sep,
        "n_separable_right": n_right,
        "complete": complete,
        # No verdict on the suite before every dataset has all its runs.
        "meets_bar": bool(met) if complete else None,
    }


def jsonable(obj):
    """``obj`` with every float that is not finite replaced by None (JSON has no NaN)."""
    if isinstance(obj, dict):
        return {k: jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [jsonable(v) for v in obj]
    if isinstance(obj, float | np.floating):
        return float(obj) if np.isfinite(obj) else None
    return obj


def main(argv=None):
    cfg = load_run("judge")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--records", type=Path, default=None, help=f"default: {cfg['records']}")
    ap.add_argument("--out", type=Path, default=None, help=f"default: {cfg['cache']}")
    ap.add_argument(
        "--no-em",
        action="store_true",
        help="skip the EM comparison (it is slow); needs --out, since the paper reads the "
        "comparison from the default file",
    )
    args = ap.parse_args(argv)
    # The paper reads the configured file: only the complete scores of the
    # configured records, with the EM comparison, go there.
    paper_file, paper_records = REPO / cfg["cache"], REPO / cfg["records"]
    args.out = paper_file if args.out is None else args.out
    args.records = paper_records if args.records is None else args.records
    if not args.records.is_dir():
        ap.error(f"no such folder of records: {args.records}")
    for_paper = args.out.resolve() == paper_file.resolve()
    if for_paper and (args.no_em or args.records.resolve() != paper_records.resolve()):
        ap.error(
            f"--no-em and --records need another --out: {cfg['cache']} is the file the paper reads"
        )
    sims = simulation_suite(cfg["sim_seed"], cfg["realizations"])
    driver = load_driver()
    result = {
        **driver.procedure(cfg),
        "code_sha256": code_sha256(),
        "records_sha256": records_sha256(args.records),
        "simulations": {},
    }
    foreign = []
    # Files that are none of the configured runs: the driver never writes
    # over them, so making runs again would not help.
    expected = {driver.record_path(args.records, "x", run).name for run in range(cfg["runs"])}
    stray = [
        f"sim_{sim.name}/{p.name}"
        for sim in sims
        for p in sorted((args.records / f"sim_{sim.name}").glob("run*.json"))
        if p.name not in expected
    ]
    if stray:
        raise SystemExit(
            f"files that are none of the {cfg['runs']} runs of a dataset; move them out of "
            f"{args.records}: " + ", ".join(stray)
        )
    broken = [
        b
        for sim in sims
        for b in broken_records(args.records / f"sim_{sim.name}", driver, len(sim.panels))
    ]
    if broken:
        raise SystemExit(
            "files that are not whole records of the run their name gives; run the driver "
            "again (it makes these runs again): " + ", ".join(broken)
        )
    for sim in sims:
        records = load_records(args.records / f"sim_{sim.name}")
        foreign += [
            f"sim_{sim.name} run {r.get('run')} ({why})"
            for r in records
            if (why := driver.stale_reason(r, cfg, sim.panels))
        ]
        if foreign:
            continue
        result["simulations"][sim.name] = score_simulation(sim, records, cfg, em=not args.no_em)
    if foreign:
        raise SystemExit(
            "records that do not belong to the current simulations, instructions, model, effort "
            "or procedure; run them again with --redo-stale: " + ", ".join(foreign)
        )
    cases = result["simulations"]
    result["n_simulations"] = len(cases)
    result["n_simulations_scored"] = sum(bool(s["n_runs"]) for s in cases.values())
    result["bar"] = {k: cfg[k] for k in BAR_SETTINGS}
    result["scoring"] = {k: cfg[k] for k in SCORING_SETTINGS}
    result.update(score_suite(cases, cfg))
    result["tokens"] = {
        k: int(sum(s["tokens"][k] for s in cases.values()))
        for k in ("input_tokens", "output_tokens", "requests")
    }
    if for_paper and not result["complete"]:
        raise SystemExit(
            f"runs are missing, so {cfg['cache']} (the file the paper reads) is left as it is; "
            "give --out to write the scores of a part"
        )
    no_em = missing_em(cases)
    if for_paper and no_em:
        raise SystemExit(
            f"no EM comparison for {', '.join(no_em)}, so {cfg['cache']} (the file the paper "
            "reads) is left as it is; give --out to write these scores"
        )
    # 4. The records were fingerprinted before they were read: if a run was
    # replaced meanwhile, these scores are of no one set of records.
    if records_sha256(args.records) != result["records_sha256"]:
        raise SystemExit("the records changed while they were being scored; nothing written")
    driver.write_whole(args.out, json.dumps(jsonable(result), indent=1, allow_nan=False) + "\n")
    for name, s in cases.items():
        if not s["n_runs"]:
            print(f"{name}: no records")
            continue
        what = "consensus right" if s["separable"] else "true K on the table"
        print(
            f"{name}: K true {s['k_true']}, votes {s['k_votes']}, "
            f"consensus K {s.get('consensus', {}).get('k')}, "
            f"{what}: {'yes' if s['meets_bar'] else 'NO'}"
            + (
                ""
                if s["complete"]
                else f" (incomplete: {s['n_runs']} of {s['n_runs_required']} runs)"
            )
        )
    for kind, k in result["kinds"].items():
        print(f"kind {kind}: {k['n_right']} of {k['n']}, {'ok' if k['meets_bar'] else 'NOT ok'}")
    print(
        f"separable datasets with the consensus right: {result['n_separable_right']} of {result['n_separable']}"
    )
    verdict = {None: "no verdict yet (incomplete)", True: "bar met", False: "bar NOT met"}
    print(f"suite: {verdict[result['meets_bar']]}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
