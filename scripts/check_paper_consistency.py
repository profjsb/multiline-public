#!/usr/bin/env python
"""Check that the paper's generated numbers match the committed caches.

The check fails (exit 1) if any of the following holds:

1. Regenerating ``writeup/generated/*`` from the caches would change a
   committed file. That means the paper is stale: rerun
   ``figures_and_tables/generate_paper_numbers.py`` and commit the output.
   This covers ``provenance.csv``, so a changed source file (its SHA-256),
   or a figure re-rendered since the table was written, also fails here.
2. An invariant fails and is not listed in
   ``figures_and_tables/known_issues.toml``.
3. An entry in ``known_issues.toml`` no longer fails (the entry is stale and
   should be deleted).
4. ``Distance.tex`` uses a generated macro that is not defined, or does not
   ``\\input`` a generated file (comments are ignored). Misspelled macros
   outside the generated prefixes are caught by the CI paper build, which
   fails on undefined control sequences.
5. A figure is included from outside ``writeup/figures/``, is missing, or
   was rendered from inputs (caches, data) or with run settings it draws
   directly (for example the eclipsing-binary band) that have since changed.
   Each renderer records SHA-256 hashes of its inputs and the values of those
   settings in ``writeup/figures/<name>.provenance.json``.

Usage::

    uv run python scripts/check_paper_consistency.py
"""

from __future__ import annotations

import re
import sys
import tempfile
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "figures_and_tables"))
sys.path.insert(0, str(REPO))

from generate_paper_numbers import compute_all, write_all  # noqa: E402
from runconfig import (  # noqa: E402
    figure_inputs,
    figure_settings,
    provenance_path,
    sha256_file,
)

GENERATED = REPO / "writeup" / "generated"
FIGURES = REPO / "writeup" / "figures"
TEX = REPO / "writeup" / "Distance.tex"
KNOWN = REPO / "figures_and_tables" / "known_issues.toml"
# \includegraphics[opts]{path}, allowing whitespace and line breaks between parts.
INCLUDE_RE = re.compile(r"\\includegraphics\*?\s*(?:\[[^\]]*\])?\s*\{\s*([^}]*?)\s*\}")


def strip_comments(tex: str) -> str:
    """Drop LaTeX comments (unescaped ``%`` to end of line)."""
    return "\n".join(re.sub(r"(?<!\\)%.*", "", line) for line in tex.splitlines())


def check_provenance(fig: str, path: Path) -> list[str]:
    """A figure must have been rendered from the current versions of its inputs."""
    import json

    prov = provenance_path(path)
    if not prov.is_file():
        return [f"figure {fig} has no provenance record ({prov.name}); re-render it"]
    record = json.loads(prov.read_text())
    recorded = record["inputs"]
    out = []
    if record.get("output") != sha256_file(path):
        out.append(f"figure {fig} does not match its provenance record; re-render it")
    try:
        expected = {str(p.resolve().relative_to(REPO)) for p in figure_inputs(path)}
    except KeyError:
        return out + [f"figure {fig} has no entry in runconfig._FIGURE_INPUTS"]
    if set(recorded) != expected:
        out.append(
            f"figure {fig} was rendered from {sorted(recorded)}, "
            f"but its configured inputs are {sorted(expected)}; re-render it"
        )
    drawn, current = record.get("settings", {}), figure_settings(path)
    if drawn != current:
        changed = sorted(k for k in drawn.keys() | current.keys() if drawn.get(k) != current.get(k))
        out.append(
            f"figure {fig} is stale: it was drawn with other values of the runs.toml "
            f"settings {changed}; re-render it"
        )
    for rel, digest in recorded.items():
        src = REPO / rel
        if not src.is_file():
            out.append(f"figure {fig}: input {rel} is missing")
        elif sha256_file(src) != digest:
            out.append(f"figure {fig} is stale: {rel} changed since it was rendered")
    return out


def main() -> int:
    problems: list[str] = []
    rep = compute_all()

    # 1. Regenerated files must match the committed ones.
    with tempfile.TemporaryDirectory() as tmp:
        for path in write_all(rep, Path(tmp)):
            committed = GENERATED / path.name
            if not committed.exists():
                problems.append(f"missing committed file writeup/generated/{path.name}")
            elif committed.read_text() != path.read_text():
                problems.append(
                    f"writeup/generated/{path.name} is stale; rerun generate_paper_numbers.py"
                )

    # 2-3. Invariants vs the known-issues allowlist.
    known = tomllib.loads(KNOWN.read_text()).get("issue", []) if KNOWN.exists() else []
    matched = set()
    for failure in rep.failures:
        hits = [i for i, k in enumerate(known) if failure.startswith(k["match"])]
        if hits:
            matched.update(hits)
            print(f"known issue (tracked): {failure}")
        else:
            problems.append(f"invariant failed: {failure}")
    for i, k in enumerate(known):
        if i not in matched:
            problems.append(f"stale known_issues.toml entry (no longer fails): {k['match']!r}")

    # 4. Macro usage in the paper.
    # Only active source counts: a commented-out \input does not define anything.
    tex = strip_comments(TEX.read_text())
    defined = set(rep.macros)
    # Table rows use the expandable primitive (\@@input) because \input
    # inside a tabular breaks the following \bottomrule.
    if "\\input{generated/numbers}" not in tex:
        problems.append("Distance.tex does not \\input generated/numbers")
    for name in ("table1_rows", "table2_rows"):
        if f"\\csname @@input\\endcsname generated/{name}.tex" not in tex:
            problems.append(f"Distance.tex does not include generated/{name}.tex")
    used = set(re.findall(r"\\([A-Za-z]+)", tex))
    generated_like = {
        u for u in used if re.match(r"^(fig|four|five|lmc|smc|dLMC|dMAP|dComp|judge)", u)
    }
    for name in sorted(generated_like - defined):
        problems.append(f"Distance.tex uses undefined generated macro \\{name}")
    # 5. Figures must come from writeup/figures/ (written by the generators).
    for fig in INCLUDE_RE.findall(tex):
        path = (TEX.parent / fig).resolve()
        if not path.is_relative_to(FIGURES.resolve()):
            problems.append(f"figure {fig} is not in writeup/figures/")
        elif not path.is_file():
            problems.append(f"figure {fig} does not exist")
        else:
            problems.extend(check_provenance(fig, path))
    for name in sorted(defined - used):
        print(f"note: generated macro \\{name} is not used in Distance.tex")

    if problems:
        print("\nPAPER CONSISTENCY CHECK FAILED:", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 1
    print("\npaper consistency check passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
