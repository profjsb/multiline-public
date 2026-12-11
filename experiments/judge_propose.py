#!/usr/bin/env python
"""Run the visual judge: the only code in this repository that calls a language model.

One *run* on one dataset is a short exchange with the Claude API. The
**proposer** gets pictures of the data (binned at several cell sizes, and the
points themselves) through a fresh random blind map, and returns a record of
the lines it sees (``multiline.judge.schema.PROPOSAL_SCHEMA``). It may ask
for closer views with a zoom tool. That is the whole run (status
``proposed``); the runs of a dataset are checked against each other by
``multiline.judge.consensus``.

With ``second_role = true`` in ``runs.toml`` (the first attempt; off since,
see ``docs/decisions.md``) a **judge** in a separate conversation gets the
same data with the proposal drawn on top and answers a fixed checklist per
line (``VERDICT_SCHEMA``); on a fail the proposer is shown the corrections
and revises, at most ``rounds`` rounds (status ``passed`` or ``failed``).

Every run writes one JSON record (the request's picture and prompt hashes,
the model id, each raw reply, token counts and the final proposal in data
coordinates) under the ``records`` directory of ``[judge]`` in ``runs.toml``
(``experiments/judge/records/<dataset>/``). The records are
committed; everything downstream (``consensus``, the scores, the paper's
numbers) reads them and never calls the API.

The models take no temperature and no seed, so a run cannot be repeated
exactly. The seed here fixes only the pictures (blind map and order of cell
sizes).

Usage (needs the ``judge`` extra and Anthropic credentials):
    uv run --extra judge python experiments/judge_propose.py --dataset sim:one_line_r0 --runs 8
    uv run --extra judge python experiments/judge_propose.py --all-sims --jobs 4

A run that is interrupted writes no record; the same command goes on from
where it stopped.
"""

from __future__ import annotations

import argparse
import ast
import base64
import datetime
import fcntl
import hashlib
import inspect
import json
import os
import sys
import tempfile
import textwrap
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from figures_and_tables.runconfig import load_run  # noqa: E402
from multiline.judge import schema as judge_schema  # noqa: E402
from multiline.judge.render import (  # noqa: E402
    data_box,
    panels_sha256,
    random_blind_map,
    render_panels,
)
from multiline.judge.schema import (  # noqa: E402
    PROPOSAL_SCHEMA,
    VERDICT_SCHEMA,
    RecordError,
    overlay_of,
    parse_proposal,
    parse_verdict,
    proposal_to_data,
    proposal_to_json,
)
from multiline.judge.sims import simulation_suite  # noqa: E402

PROPOSER_SYSTEM = """\
You will be shown several pictures of one dataset: points in a plane. The same points are drawn \
as binned counts at different cell sizes (white is empty, darker is denser, each panel scaled to \
its own maximum) and as the individual points. There may be one panel or several. Panels are \
different samples of the same kind of object on identical axes, and one sample may be shifted \
up or down relative to another.

Some of the points may lie along narrow, roughly straight ridges, which we call lines. Other \
points may belong to no line: a diffuse background, or a broad cloud that is dense without being \
a ridge. Your report will be used to start a statistical fit, so it should say what the pictures \
show and how sure you are. "There is no line here" and "I cannot tell whether this is one line or \
two" are useful answers. A line you are unsure of should be reported with low confidence, not \
left out and not overstated.

The axes are unlabelled and the coordinates have been rescaled, shifted and possibly flipped, so \
knowledge of any particular dataset will not help. Describe only what is drawn.

What to report:
- n_lines: how many distinct lines the data show. A line that appears in several panels counts \
once and keeps one label.
- For each line, one trace per panel in which you can see it. A trace has anchor points along the \
crest of the ridge. The first and last anchors mark where the ridge is visible; give two to five, \
more only where the ridge bends. Read coordinates from the grid: major grid lines carry the tick \
labels and there is one minor grid line midway between each pair.
- width_above and width_below: positive vertical distances, in the units of the y axis, from the \
crest to where the line ends on that side. "Above" means larger plotted y. Where a neighbouring \
ridge lies on that side, this is the distance to the middle of the gap between the two. Where \
there is none, it is the distance at which the ridge has faded into the background. Use null only \
if you cannot judge it.
- confidence and one sentence of reasoning per line, and an overall confidence in n_lines.
- alternatives: other values of n_lines you find plausible, each with what would tell them apart.
- background: whether points that belong to no line are visible, and roughly what fraction.
- flags: ranges of x where a ridge changes slope ("break"), where ridges merge or the picture \
should not be trusted ("exclude"), or anything else worth knowing ("other").

Three things are not lines: a dense cloud about as wide as it is long; a density that falls off \
smoothly to one side without a crest; and a sharp edge where the data are cut off.

You can ask for a closer view of any rectangle with the zoom tool, up to {max_zooms} times in \
all. Reply with the record only."""

JUDGE_SYSTEM = """\
You will be shown pictures of one dataset (points in a plane, as binned counts and as individual \
points; one or several panels on identical axes) with a set of proposed lines drawn on top in \
colour. Each proposed line has a label, a solid polyline with dots (the proposed crest of a \
ridge) and dashed curves above and below it (how far the line is proposed to extend: to the \
middle of the gap to a neighbouring ridge, or to where the ridge fades into the background).

The proposal came from someone else. Check it against the data, strictly and fairly. Your answers \
decide whether the proposal is used to start a statistical fit, so an error you let through \
costs more than a correction you ask for. For each proposed line:
- on_ridge: does the solid line follow the crest of a real concentration of points over its \
whole length, in every panel where it is drawn?
- crosses_empty_space: does a substantial part of it run where there are few or no points, or \
along the gap between two ridges?
- widths_reach_valleys: do the dashed curves sit about where the ridge ends on each side, neither \
inside its dense core nor beyond the neighbouring ridge?
- correction: if any of these is unfavourable, say what to change, with coordinates read from the \
grid. Otherwise leave it empty.

Then list every ridge you can see in the data that has no proposed line (missing_ridges, each \
with a representative point). A dense cloud about as wide as it is long, a smooth one-sided \
fall-off and a sharp cut-off edge are not ridges. If no lines are proposed, your only task is to \
say whether a ridge has been missed.

The axes are unlabelled and the coordinates rescaled; judge only what is drawn. Reply with the \
record only."""

ZOOM_TOOL = {
    "name": "zoom",
    "description": (
        "Redraw a rectangle of the data at higher magnification, all panels, with a labelled "
        "grid. Use it to check whether a ridge is one line or two, where a ridge ends, or to "
        "read a coordinate more precisely. Coordinates are those of the plotted axes."
    ),
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "x_lo": {"type": "number"},
            "x_hi": {"type": "number"},
            "y_lo": {"type": "number"},
            "y_hi": {"type": "number"},
            "kind": {"type": "string", "enum": ["density", "scatter"]},
        },
        "required": ["x_lo", "x_hi", "y_lo", "y_hi", "kind"],
        "additionalProperties": False,
    },
}


# What the model is told in words besides the instructions: the text that
# goes with the pictures, the answers to a zoom that is not served, and the
# request to repair a record that breaks the rules.
MESSAGES = {
    "pictures": (
        "Pictures of the same data, in this order: binned counts with {sizes} cells per "
        "side, then the individual points. Number of panels: {n_panels}."
    ),
    "rectangle": "the rectangle needs x_lo < x_hi and y_lo < y_hi",
    "no_zooms": "No zooms left. Answer with the record now.",
    "not_drawn": "Could not draw that rectangle: {err}",
    "repair": "The record has these problems. Send a corrected record.\n- {problems}",
}
# With the second role: what goes with the pictures the reviewer sees, and
# what the proposer is told about the review.
REVIEW_MESSAGES = {
    "proposed": "{pictures} Proposed lines: {labels}.",
    "no_lines": "none",  # the labels of a proposal without lines
    "reviewed": (
        "A reviewer checked your proposal against the data (it is drawn on the pictures below)."
    ),
    "line": "- Line {label}: {correction}",
    "no_correction": "not accepted, no correction given",
    "ridge": "- A ridge with no line, near x={x:g}, y={y:g} in panel {panel}: {note}",
    "revise": (
        "Look again and send a revised record. Keep what you still believe is right; the reviewer "
        "can be wrong, and a line you remove or keep against the review should be one you can see."
    ),
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def texts_of(*functions) -> list[str]:
    """The words in the code of functions (string constants, sorted; no docstrings).

    For the functions that check a record these are the rules as the model is
    told them when a record breaks one. A change of layout or of a comment
    does not change them.
    """
    out = []
    for function in functions:
        tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
        docs = {ast.get_docstring(n, clean=False) for n in ast.walk(tree) if _has_docstring(n)}
        out += [
            n.value
            for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value not in docs
        ]
    return sorted(out)


def _has_docstring(node) -> bool:
    return isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.Module))


def messages_hash(cfg) -> str:
    """One hash over what the model is told in words after the instructions.

    The driver's own messages and the rules a record is checked against
    (their words are sent to the model with the request to repair a record);
    with the second role, also the messages about the review and the rules
    of a verdict.
    """
    parts = [MESSAGES, texts_of(judge_schema.parse_proposal, judge_schema._parse_proposal)]
    if cfg.get("second_role", False):
        parts += [REVIEW_MESSAGES, texts_of(judge_schema.parse_verdict)]
    return sha256(json.dumps(parts, sort_keys=True).encode())


def proposer_system(cfg) -> str:
    return PROPOSER_SYSTEM.format(max_zooms=cfg["max_zooms"])


def prompt_hash(cfg) -> str:
    """One hash over everything the model is told apart from the pictures.

    The instructions as they are sent (with the zoom limit filled in), the
    tool and the record's schema; with the second role, its instructions and
    schema too.
    """
    parts = [proposer_system(cfg), ZOOM_TOOL, PROPOSAL_SCHEMA]
    if cfg.get("second_role", False):
        parts += [JUDGE_SYSTEM, VERDICT_SCHEMA]
    return sha256(json.dumps(parts, sort_keys=True).encode())


def suite(cfg):
    return simulation_suite(cfg["sim_seed"], cfg["realizations"])


def load_dataset(name, cfg):
    """Panels (data coordinates) of a dataset: ``sim:<name>`` from the simulation suite,
    e.g. ``sim:one_line_r0`` (realization 0 of the kind ``one_line``)."""
    kind, _, key = name.partition(":")
    if kind != "sim":
        raise ValueError(f"unknown dataset {name!r} (this version knows only sim:<name>)")
    sims = {s.name: s for s in suite(cfg)}
    if key not in sims:
        raise ValueError(f"no simulation named {key!r}; have {sorted(sims)}")
    return sims[key].panels


def image_block(png: bytes) -> dict:
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/png",
            "data": base64.standard_b64encode(png).decode(),
        },
    }


RENDER_LOCK = threading.Lock()


class Pictures:
    """The pictures of one run: the data through one blind map."""

    def __init__(self, panels, blind_map, bins, max_zooms=0):
        self.blind_map = blind_map
        self.zooms_left = int(max_zooms)  # for the whole run
        self.box_data = data_box(panels)
        self.box = blind_map.box_to_plot(self.box_data)
        self.panels = [blind_map.to_plot(*p) for p in panels]
        self.bins = list(bins)
        self.hashes = []
        self.zoom_calls = []  # what the model asked to see closer, and what it got

    def _png(self, **kw):
        with RENDER_LOCK:  # pyplot is not safe to use from several threads at once
            png = render_panels(self.panels, kw.pop("box", self.box), **kw)
        self.hashes.append(sha256(png))
        return png

    def overview(self, overlay=None):
        """Content blocks: one density picture per cell size, then the points."""
        blocks = [image_block(self._png(bins=b, overlay=overlay)) for b in self.bins]
        blocks.append(image_block(self._png(kind="scatter", overlay=overlay)))
        return blocks

    def describe(self) -> str:
        sizes = ", ".join(str(b) for b in self.bins)
        return MESSAGES["pictures"].format(sizes=sizes, n_panels=len(self.panels))

    def zoom(self, x_lo, x_hi, y_lo, y_hi, kind):
        if not (x_hi > x_lo and y_hi > y_lo):
            raise ValueError(MESSAGES["rectangle"])
        return self._png(
            box=(x_lo, x_hi, y_lo, y_hi), kind=kind, bins=self.bins[len(self.bins) // 2]
        )


def make_client():
    import anthropic

    return anthropic.Anthropic()


TRANSIENT_ERROR_TYPES = ("overloaded_error", "api_error", "rate_limit_error", "timeout_error")


class IncompleteReplyError(RuntimeError):
    """The stream ended before the reply did (no ``message_stop``): not an answer of the model."""


def is_transient(err) -> bool:
    """Whether an API error says nothing about the request: a lost connection,
    a timeout, a rate limit or a failure of the server, also when it arrives
    in the middle of a stream (then the HTTP status is still 200 and only the
    body names the error), or a stream that ends early without an error."""
    if isinstance(err, IncompleteReplyError):
        return True
    try:
        import anthropic
    except ImportError:
        # Without the SDK (the ``judge`` extra) no error can be one of the API.
        return False

    if isinstance(err, anthropic.APIConnectionError):  # includes timeouts
        return True
    if isinstance(err, anthropic.APIStatusError):
        if err.status_code in (408, 409, 429) or err.status_code >= 500:
            return True
        body = err.body if isinstance(err.body, dict) else {}
        return (body.get("error") or {}).get("type") in TRANSIENT_ERROR_TYPES
    return False


def with_retries(call, transient, attempts=4, wait=15.0, sleep=time.sleep):
    """``call()``, tried again (after ``wait``, doubling) while it fails with a transient error."""
    for attempt in range(attempts):
        try:
            return call()
        except Exception as err:
            if attempt == attempts - 1 or not transient(err):
                raise
            print(f"  transient error ({type(err).__name__}); trying again in {wait:.0f} s")
            sleep(wait)
            wait *= 2
    raise AssertionError("unreachable")


def send(client, **request):
    """One Messages request, streamed so that long replies do not time out.

    A reply cut off by the network or the server is asked for again: such a
    failure is not an answer of the model and must not end up in a record.
    """

    def once():
        with client.messages.stream(**request) as stream:
            # ``message_stop`` is the last event of a whole reply and carries
            # the whole message. Nothing is read after it: a connection that
            # breaks then has still delivered the reply.
            for event in stream:
                if event.type == "message_stop":
                    message = event.message
                    # A streamed message does not carry its request id; the stream does.
                    message._request_id = stream.request_id
                    return message
        # The connection closed without an error before that event: no reply or
        # a part of one, wherever it closed (the stop reason arrives one event earlier).
        raise IncompleteReplyError("the stream ended before the reply was complete")

    return with_retries(once, is_transient)


class Exchange:
    """One conversation with the model, with token accounting."""

    def __init__(self, client, cfg, system, schema, tools=None):
        self.client, self.cfg = client, cfg
        self.request = {
            "model": cfg["model"],
            "max_tokens": cfg["max_tokens"],
            "system": system,
            "output_config": {
                "effort": cfg["effort"],
                "format": {"type": "json_schema", "schema": schema},
            },
        }
        if tools:
            self.request["tools"] = tools
        self.messages = []
        self.usage = {"input_tokens": 0, "output_tokens": 0, "requests": 0}
        self.request_ids = []

    def ask(self, content, tools_allowed=True):
        """Append a user turn and return the model's reply (appended unchanged).

        With ``tools_allowed=False`` the request forbids tool calls, so the
        model has to answer with the record.
        """
        self.messages.append({"role": "user", "content": content})
        request = dict(self.request)
        if "tools" in request and not tools_allowed:
            request["tool_choice"] = {"type": "none"}
        reply = send(self.client, messages=self.messages, **request)
        self.messages.append({"role": "assistant", "content": reply.content})
        self.usage["input_tokens"] += reply.usage.input_tokens
        self.usage["output_tokens"] += reply.usage.output_tokens
        self.usage["requests"] += 1
        self.request_ids.append(getattr(reply, "_request_id", None))
        return reply


class RunStoppedError(RuntimeError):
    """The model did not return a usable record (refusal, cut-off, bad JSON)."""


def record_json(reply):
    """The decoded JSON of a finished reply; RunStoppedError for anything else."""
    if reply.stop_reason != "end_turn":
        raise RunStoppedError(f"stop_reason {reply.stop_reason!r}")
    text = next((b.text for b in reply.content if b.type == "text"), None)
    if text is None:
        raise RunStoppedError("no text in the reply")
    try:
        return json.loads(text)
    except json.JSONDecodeError as err:
        raise RunStoppedError(f"the reply is not JSON: {err}") from err


def ask_for_record(exchange, content, pictures, zoom=True):
    """Ask, serving zoom requests until the model answers with a record.

    A run has ``pictures.zooms_left`` zooms in all. While some are left (and
    ``zoom`` is true) the model may call the tool; after that the request
    forbids tool calls. So this sends at most one request per zoom left plus
    one, and a reply that still asks for a tool ends the run.
    """
    zooms = 0
    while True:
        allowed = zoom and pictures.zooms_left > 0
        reply = exchange.ask(content, tools_allowed=allowed)
        if reply.stop_reason != "tool_use":
            return record_json(reply), zooms
        calls = [b for b in reply.content if b.type == "tool_use"]
        if not allowed or not calls:
            raise RunStoppedError("the model asked for a tool when it had to answer")
        content = []
        for block in calls:
            result = {"type": "tool_result", "tool_use_id": block.id}
            call = {"input": block.input}
            pictures.zoom_calls.append(call)
            if pictures.zooms_left <= 0:
                result.update(content=MESSAGES["no_zooms"], is_error=True)
                call["error"] = "no zooms left"
            else:
                pictures.zooms_left -= 1
                zooms += 1
                try:
                    result["content"] = [image_block(pictures.zoom(**block.input))]
                    call["picture_sha256"] = pictures.hashes[-1]
                except (TypeError, ValueError) as err:
                    result.update(content=MESSAGES["not_drawn"].format(err=err), is_error=True)
                    call["error"] = str(err)
            content.append(result)


def ask_for_proposal(exchange, content, pictures, cfg, log):
    """A checked proposal; the model gets ``repairs`` chances to fix a record that breaks the rules."""
    obj, zooms = ask_for_record(exchange, content, pictures)
    for attempt in range(cfg["repairs"] + 1):
        entry = {"proposal_raw": obj, "zooms": zooms}
        log.append(entry)
        try:
            return parse_proposal(obj, len(pictures.panels), pictures.box)
        except RecordError as err:
            entry["problems"] = err.problems
            if attempt == cfg["repairs"]:
                raise RunStoppedError(
                    "the proposal still breaks the rules: " + "; ".join(err.problems)
                ) from err
            fix = MESSAGES["repair"].format(problems="\n- ".join(err.problems))
            obj, zooms = ask_for_record(exchange, fix, pictures, zoom=False)
    raise AssertionError("unreachable")


def corrections_text(verdict) -> str:
    say = REVIEW_MESSAGES
    lines = [say["reviewed"]]
    for v in verdict.lines:
        if not verdict.line_passes(v["label"]):
            correction = v["correction"] or say["no_correction"]
            lines.append(say["line"].format(label=v["label"], correction=correction))
    for m in verdict.missing_ridges:
        lines.append(say["ridge"].format(x=m["x"], y=m["y"], panel=m["panel"], note=m["note"]))
    lines.append(say["revise"])
    return "\n".join(lines)


def run_once(client, cfg, dataset, run, panels):
    """One run. Returns the record (a dict ready for JSON).

    Status: ``proposed`` (a usable proposal, no second role), ``passed`` or
    ``failed`` (the second role's verdict), ``invalid`` (no usable record).
    """
    second_role = bool(cfg.get("second_role", False))
    rng = np.random.default_rng([cfg["picture_seed"], zlib.crc32(dataset.encode()), run])
    blind_map = random_blind_map(rng, data_box(panels))
    bins = list(rng.permutation(cfg["bins"]))
    pictures = Pictures(panels, blind_map, [int(b) for b in bins], cfg["max_zooms"])
    record = {
        "dataset": dataset,
        "run": run,
        "model": cfg["model"],
        "effort": cfg["effort"],
        "prompt_sha256": prompt_hash(cfg),
        "messages_sha256": messages_hash(cfg),
        "second_role": second_role,
        "max_tokens": cfg["max_tokens"],
        "repairs": cfg["repairs"],
        "max_rounds": max_rounds(cfg),
        "data_sha256": panels_sha256(panels),
        "blind_map": blind_map.to_dict(),
        "box_data": list(pictures.box_data),
        "box_plot": list(pictures.box),
        "bins": pictures.bins,
        "rounds": [],
        "started": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
    }
    proposer = Exchange(
        client,
        cfg,
        proposer_system(cfg),
        PROPOSAL_SCHEMA,
        [ZOOM_TOOL],
    )
    exchanges = [proposer]
    proposal, status = None, "invalid"
    try:
        content = [*pictures.overview(), {"type": "text", "text": pictures.describe()}]
        for round_no in range(cfg["rounds"] if second_role else 1):
            log = []
            record["rounds"].append({"round": round_no, "proposals": log})
            proposal = ask_for_proposal(proposer, content, pictures, cfg, log)
            if not second_role:
                status = "proposed"
                break
            judge = Exchange(client, cfg, JUDGE_SYSTEM, VERDICT_SCHEMA)
            exchanges.append(judge)
            overlay = overlay_of(proposal)
            labels = ", ".join(ln.label for ln in proposal.lines) or REVIEW_MESSAGES["no_lines"]
            verdict_obj = record_json(
                judge.ask(
                    [
                        *pictures.overview(overlay),
                        {
                            "type": "text",
                            "text": REVIEW_MESSAGES["proposed"].format(
                                pictures=pictures.describe(), labels=labels
                            ),
                        },
                    ]
                )
            )
            record["rounds"][-1]["verdict_raw"] = verdict_obj
            verdict = parse_verdict(verdict_obj, [ln.label for ln in proposal.lines])
            record["rounds"][-1]["passed"] = verdict.passed
            status = "passed" if verdict.passed else "failed"
            if verdict.passed or round_no + 1 == cfg["rounds"]:
                # Accepted, or rejected in the last round: nothing more is sent.
                break
            content = [
                *pictures.overview(overlay),
                {"type": "text", "text": corrections_text(verdict)},
            ]
    except (RunStoppedError, RecordError) as err:
        status = "invalid"
        record["error"] = str(err)
    record["status"] = status
    if proposal is not None:
        # A run that broke off after a usable proposal keeps it under another
        # name: it is not a result, but it shows what the model claimed.
        key = "proposal_data" if status != "invalid" else "last_proposal_data"
        record[key] = proposal_to_json(proposal_to_data(proposal, blind_map))
    record["picture_sha256"] = pictures.hashes
    record["zoom_calls"] = pictures.zoom_calls
    record["usage"] = {k: sum(e.usage[k] for e in exchanges) for k in exchanges[0].usage}
    record["request_ids"] = [i for e in exchanges for i in e.request_ids]
    return record


# How a run can end: with a proposal (``proposed``; with the second role
# ``passed`` or ``failed``) or without a usable one (``invalid``).
STATUSES = ("proposed", "passed", "failed", "invalid")
# Settings of the records made before records stored them, by whether the
# run had the second role: the first attempt (with it) and the second attempt
# (without). From runs.toml as committed for each batch.
BEFORE_STORED = {
    "max_tokens": {True: 32000, False: 125000},
    "repairs": {True: 2, False: 2},
    "max_rounds": {True: 3, False: None},
    # ``messages_hash`` of the code both batches were run with. The messages
    # and the rules have had the same words since before the first attempt
    # (checked against the commits of the runs); the one message added since,
    # for a record that is malformed inside, is for a case that used to stop
    # the batch, so no archived run was told anything else.
    "messages_sha256": {
        True: "f74adeb981320b2d54a8fe264a0966e2a32a7d9d04f5e9a1811c4470e47bffb7",
        False: "2e243a67952c8dd5acfd9bed9c4e53ddb1cf50a7d4564927392256379a34034f",
    },
}


def record_path(root, dataset, run) -> Path:
    return Path(root) / dataset.replace(":", "_") / f"run{run:02d}.json"


def procedure(cfg) -> dict:
    """What a record has to say to belong to the configured procedure."""
    return {
        "prompt_sha256": prompt_hash(cfg),
        "model": cfg["model"],
        "effort": cfg["effort"],
        "second_role": bool(cfg.get("second_role", False)),
        "bins": sorted(cfg["bins"]),
        # What decides whether a run ends with a usable answer.
        "max_tokens": cfg["max_tokens"],
        "repairs": cfg["repairs"],
        "max_rounds": max_rounds(cfg),
        "messages_sha256": messages_hash(cfg),
    }


def max_rounds(cfg) -> int | None:
    """The limit on proposer-judge rounds; None without the second role, which has no rounds."""
    return cfg["rounds"] if cfg.get("second_role", False) else None


def whole_bins(bins) -> bool:
    return isinstance(bins, list) and all(type(b) is int for b in bins)


def stale_reason(record, cfg, panels):
    """Why a stored record does not belong to the current data and procedure (None if it does).

    The driver (which records to make again) and the scorer (which records it
    refuses) both ask here. A record that does not say whether it had the
    second role is one of the first attempt, which had it. A record lists its
    bin sizes in the order its pictures were shown; the order is not compared.
    The response budget (``max_tokens``), the chances to repair a record
    (``repairs``) and the limit on rounds (``max_rounds``) of a record made
    before records stored them are those its batch was run with
    (``BEFORE_STORED``), and so is the hash of the messages
    (``messages_sha256``). ``picture_seed`` is not compared:
    every run has a map of its own whatever the seed, and a record stores its
    map.
    """
    expected = {"data_sha256": panels_sha256(panels), **procedure(cfg)}
    second_role = bool(record.get("second_role", True))
    got = {
        **record,
        "second_role": second_role,
        "bins": sorted(bins) if whole_bins(bins := record.get("bins")) else bins,
        **{k: record.get(k, old[second_role]) for k, old in BEFORE_STORED.items()},
    }
    return ", ".join(k for k, v in expected.items() if got.get(k) != v) or None


def write_whole(path, text) -> None:
    """Write a file whole or not at all.

    The text goes to a file beside ``path`` that then takes its place, so a
    write that breaks off (a full disk) leaves no half file and does not
    damage a file that was there.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # A file of this write alone: two commands writing the same path do not share it.
    handle, name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".partial")
    partial = Path(name)
    try:
        with os.fdopen(handle, "w") as f:
            f.write(text)
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)


def write_record(path, record) -> None:
    """Write a record whole or not at all (``write_whole``)."""
    write_whole(path, json.dumps(record, indent=1) + "\n")


def run_of_path(path) -> int | None:
    """The run number in a record's file name (``run03.json`` is run 3), or None."""
    digits = Path(path).stem.removeprefix("run")
    return int(digits) if digits.isdecimal() else None


def read_record(path, n_panels=None):
    """The record at ``path``, or None if the file is not a whole record of that run.

    A whole record is a JSON object with the fields every run writes and the
    scorer reads: the run number, the status, the token counts, the bin sizes
    of its pictures and, when the status says there is one, the proposal. The run number has to be the one
    in the file name, so a copy of another run's file is not taken for the run.
    With ``n_panels`` (the panels of the dataset) the stored proposal also has
    to pass the checks of ``parse_proposal``.
    """
    try:
        record = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict) or not {"run", "status", "usage"} <= set(record):
        return None
    if record["status"] not in STATUSES or not whole_bins(record.get("bins")):
        return None
    run = record["run"]
    if isinstance(run, bool) or not isinstance(run, int) or run != run_of_path(path):
        return None
    usage = record["usage"]
    counts = ("input_tokens", "output_tokens", "requests")
    if not isinstance(usage, dict) or not all(isinstance(usage.get(k), int) for k in counts):
        return None
    # A run that ended with a proposal stores it as an object; an invalid run may store none.
    if record["status"] in ("proposed", "passed"):
        if not isinstance(record.get("proposal_data"), dict):
            return None
        if n_panels is not None:
            try:
                parse_proposal(record["proposal_data"], n_panels)
            except RecordError:
                return None
    return record


def needs_run(path, cfg, panels, mode) -> tuple[bool, str | None]:
    """Whether the run stored at ``path`` is to be made, and what to say about it.

    ``mode`` is "missing" (make the runs that have no whole record), "stale"
    (also those whose record is of other data or settings; ``--redo-stale``)
    or "all" (``--redo``).
    """
    if mode == "all" or not path.exists():
        return True, None
    record = read_record(path, len(panels))
    if record is None:
        # Not a record (a file cut short by hand or by an old crash): make the run.
        return True, "the file is not a whole record of this run, running again"
    stale = stale_reason(record, cfg, panels)
    if stale and mode == "stale":
        return True, f"record is stale ({stale} changed), running again"
    note = f"STALE ({stale} changed), run again with --redo-stale" if stale else "skipped"
    return False, f"record exists, {note}"


def claim(path):
    """Take the run stored at ``path`` for this command; None if another command has it.

    The claim is a lock (``flock``) on a file beside the record, so two
    commands that were asked for the same run do not both pay for it. The
    system gives the lock back when the command ends, however it ends: a
    file left behind by a command that was killed holds nothing. Returns what
    ``release`` takes.
    """
    lock = path.with_name(path.name + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    while True:
        fd = os.open(lock, os.O_CREAT | os.O_WRONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            return None
        # The command that held the lock removes the file when it is done. If
        # that happened between the open and the lock, this is a lock on a file
        # no one else will open: take the file that is there now.
        try:
            current = os.stat(lock).st_ino == os.fstat(fd).st_ino
        except FileNotFoundError:
            current = False
        if current:
            return fd, lock
        os.close(fd)


def release(claimed) -> None:
    """Give a claim back: remove its file, then drop the lock."""
    fd, lock = claimed
    try:
        lock.unlink(missing_ok=True)
    finally:
        os.close(fd)


def file_sha256(path) -> str | None:
    """A hash of the file at ``path``; None if there is none."""
    try:
        return sha256(Path(path).read_bytes())
    except FileNotFoundError:
        return None


def run_and_save(client, cfg, stop, mode, path, seen, dataset, run, panels):
    """Make one run and write its record. Returns (made, the line to print).

    ``stop`` is set when a run breaks off; runs that have not started by then
    are not made (None is returned for them). A run another command is making,
    or has made since this command listed it, is left alone (``made`` False);
    ``seen`` is the hash of the record's file when the run was listed.
    """
    if stop.is_set():
        return None
    try:
        claimed = claim(path)
        if claimed is None:
            return False, f"{dataset} run {run}: another command is making this run, skipped"
        try:
            # Another command may have written the record since it was listed
            # here. A whole record of the current data and settings is the
            # run asked for, also under --redo (it is the replacement); any
            # other file is not, whatever the mode, and the run is made.
            replaced = file_sha256(path) != seen
            if replaced and not needs_run(path, cfg, panels, "stale")[0]:
                return False, f"{dataset} run {run}: made meanwhile by another command, skipped"
            record = run_once(client, cfg, dataset, run, panels)
            write_record(path, record)
        finally:
            release(claimed)
    except BaseException:
        stop.set()
        raise
    k = (record.get("proposal_data") or {}).get("n_lines")
    use = record["usage"]
    return True, (
        f"{dataset} run {run}: {record['status']}, lines {k}, rounds {len(record['rounds'])}, "
        f"tokens in {use['input_tokens']} out {use['output_tokens']}"
    )


def main(argv=None):
    cfg = load_run("judge")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--dataset", action="append", default=[], help="e.g. sim:one_line_r0 (repeatable)"
    )
    ap.add_argument("--all-sims", action="store_true", help="every simulation of the suite")
    ap.add_argument(
        "--runs",
        type=int,
        default=cfg["runs"],
        help=f"runs per dataset: the first so many of the {cfg['runs']} of runs.toml",
    )
    ap.add_argument(
        "--redo", action="store_true", help="run again every record asked for, whatever it holds"
    )
    ap.add_argument(
        "--redo-stale",
        action="store_true",
        help="run again the records that are not of the current data and settings; "
        "the others are kept, so the command can be repeated after it stops",
    )
    ap.add_argument("--jobs", type=int, default=1, help="runs in flight at the same time")
    args = ap.parse_args(argv)
    datasets = list(args.dataset)
    if args.all_sims:
        datasets += [f"sim:{s.name}" for s in suite(cfg)]
    datasets = list(dict.fromkeys(datasets))  # each record is asked for once
    if not datasets:
        ap.error("give --dataset or --all-sims")
    if args.jobs < 1:
        ap.error("--jobs must be at least 1")
    if not 1 <= args.runs <= cfg["runs"]:
        # A record beyond the configured runs would leave the dataset with too many.
        ap.error(f"--runs must be between 1 and {cfg['runs']} (runs in runs.toml)")
    root = REPO / cfg["records"]
    mode = "all" if args.redo else "stale" if args.redo_stale else "missing"
    todo = []
    for dataset in datasets:
        panels = load_dataset(dataset, cfg)
        for run in range(args.runs):
            path = record_path(root, dataset, run)
            # The file's hash first: a record another command writes after this
            # point is then seen as a replacement when the run is claimed.
            seen = file_sha256(path)
            go, note = needs_run(path, cfg, panels, mode)
            if note:
                print(f"{dataset} run {run}: {note}")
            if go:
                todo.append((path, seen, dataset, run, panels))
    if not todo:
        return
    client = make_client()
    stopped, stop, made = None, threading.Event(), []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {}
        try:
            for job in todo:
                futures[pool.submit(run_and_save, client, cfg, stop, mode, *job)] = job
            for future in as_completed(futures):
                try:
                    result = future.result()
                except Exception as err:
                    # Nothing new starts (``stop``); the runs in flight finish and keep their records.
                    if not is_transient(err):
                        raise
                    stopped = stopped or (futures[future], err)
                else:
                    if result:
                        if result[0]:
                            made.append("{2} run {3}".format(*futures[future]))
                        print(result[1], flush=True)
        except BaseException:
            # Ctrl-C or a bug: no run that has not started is made while the pool winds down.
            stop.set()
            for future in futures:
                future.cancel()
            raise
    if stopped:
        (_, _, dataset, run, _), err = stopped
        # Not an answer of the model, so no record; the run is made next time.
        how = "run the same command again to go on from here."
        if args.redo:
            # A forced batch cannot go on: nothing tells a record it has yet to
            # replace from one it has replaced.
            how = (
                "--redo cannot go on from here, the same command makes every run again. "
                f"Made again before the stop: {', '.join(sorted(made)) or 'no run'}. Every "
                "other run asked for has the record it had before (or none)."
            )
        raise SystemExit(
            f"{dataset} run {run}: stopped by {type(err).__name__} ({err}). No record was "
            f"written for it; {how}"
        )


if __name__ == "__main__":
    main()
