# Plan: a visual judge that sets K, the starting lines and the regions
Status: reviewed by J. S. Bloom on 2026-12-04. Decided: one model family (decision 2); the paper gets a methods subsection with the simulation validation (decision 4). Decisions 1, 3 and 5 drew no comment, so the recommendations written there stand until changed. Implemented so far (PR A, in part): pictures, record schema, consensus, the simulation suite, the API driver and the offline scorer, with tests. The simulations were run through the API on 2026-12-04 (80 runs, records in `experiments/judge/attempt1/records/`, scores in `results/judge_sims_attempt1.json`): **the bar is not met** (`bulk_only` and `lpv_like` each have K right in 3 of 8 runs; the other eight cases meet it). By the decision point of PR A the work stops here, so there is no methods subsection and no step of `make all` that reads the records. Details: `docs/decisions.md`. A second attempt, designed after these results, is in `docs/PLAN_visual_judge_attempt2.md`.
## The idea in one paragraph
Four inputs to the fits are chosen by a person today: the number of sequences K, the starting slopes of the EM (`em_start_slopes`), the period cut of the Cepheid fit (`logp_min`), and, for the LPVs, the region polygons. The proposal is to have a language model look at pictures of the period–Wesenheit plane and return those inputs as a structured record. The model never sees a fit, a residual or a likelihood. The sampler still does all the inference. What changes is that "drawn by the author" becomes a written procedure that anyone can rerun and whose run-to-run variance we measure.

There is a precedent in the repository: the agent-drawn LPV regions (`experiments/make_agent_regions.py`) were made this way once, by hand-prompting, with one run and no validation. This plan turns that one-off into a tested step.
## What the judge sees
- **Renderings made by code from the catalog arrays.** A log-density 2-D histogram of each galaxy, the two galaxies side by side on the same axes, with a labelled grid so that coordinates can be read off. Three bin sizes of each, because a ridge that shows at only one bin size is suspect.

- **Blind by default.** Axes are called "x" and "y". There is no title, no galaxy name and no object type. The coordinates go through a random linear map (shift, scale, and a coin flip on the direction of y) that the code undoes afterwards. The reason is the main scientific worry: a language model has read the literature and knows that Cepheids have two sequences with slope near −3.3 and that LPVs have sequences A′, A, B, C′, C, D. Blind plots test whether it reads the picture or recites.

- **A zoom tool.** The judge may ask for a re-rendering of a sub-rectangle, a fixed number of times. It can look closer. It cannot compute.

## What the judge returns
One record per run, validated against a schema:

| Field | Content |
| --- | --- |
| `n_lines` | K, a confidence, and up to two other values of K with what would tell them apart |
| per line: `anchors` | two or more points along the ridge, in plot coordinates |
| per line: `x_range` | where along x the ridge is visible |
| per line: `upper`, `lower` | where the valleys to the neighbouring ridges are |
| per line: `panels` | which galaxy panel(s) show it |
| per line: `confidence`, `reasoning` | one sentence each |
| `background` | whether a diffuse population is visible, and roughly what fraction |
| `flags` | breaks in slope, ranges of x that should be left out |

The code, not the model, turns anchors into a slope and an intercept at x = 0 (the convention in `multiline/conventions.py`) and into polygons in the format `load_polygons` reads. The model does no arithmetic that the fit depends on.
## Two roles
1. **Proposer.** Looks at the plain renderings and returns the record above.

2. **Judge.** A fresh call with no memory of the proposer's reasoning. It sees the same rendering with the proposal drawn on top and answers a fixed checklist: Is each line on a ridge? Is there a ridge with no line? Does any line cross empty space? Does each boundary sit in a valley? It returns pass or fail per line, with corrections.


The proposer revises on a fail. Three rounds at most; a proposal that still fails is recorded as failed, not forced through.
## Repeatability
Current Claude models do not accept a temperature or a seed, so a single run cannot be pinned. The design assumes that:

- **Many runs.** Eight independent proposer–judge runs per dataset, each on a different random linear map and bin size.

- **Everything stored.** Each request (image hash, prompt hash, model id) and each raw response is committed. `make all` reads the committed records and never calls an API, so the paper stays reproducible offline.

- **Consensus by code.** K is the most common value. Lines are matched across runs by their height at a reference period, and the anchors are medians. A line found in fewer than half the runs is dropped and listed in the report.

- **The spread is a result.** Run-to-run scatter of the anchors is the width of any prior built on them, and the fits under each run's proposal give an "identification" term for the error budget. That term would replace the single "independent region set" row of Table 3.

## How the outputs enter the fits
| Output | Cepheids (region-free) | LPVs |
| --- | --- | --- |
| K   | `K` in `runs.toml` | number of sequences |
| slope, intercept | EM start, in place of `em_start_slopes` | EM start |
| period cut | `logp_min` | period range of each sequence |
| regions | not needed | see below |

For the Cepheids the judge only chooses K, the start and the period cut. The posterior does not depend on the start once the sampler is in the right mode, so the check is simple: fits from judge starts must reach the same likelihood and the same d as today.

For the LPVs there are three ways to use the judge's lines, from least to most constraining:

- **(a) Starts only.** Region-free model with a background, started from the judge's lines. The region-free scan failed from generic starts (parallel lines through quantiles); it has not been tried from starts that sit on the ridges.

- **(b) Priors.** Region-free model with a background and informative priors on each slope and intercept, centred on the judge's lines, with widths from the run-to-run spread. This is new. It may supply what the region-free fit lacked: a reason to put lines along ridges instead of across the red-giant-branch bulk.

- **(c) Hard regions.** Gate and truncate as today, with regions bounded by the valleys the judge marks. The regions should be wide. The earlier narrow agent bands left the scatter unidentified (σ ran off to 0.5–5 mag).


Options (a) and (b) can be tested with EM in minutes before any 2.5-hour sampler run.
## Validation before any claim on real data
1. **Simulations with known truth.** The existing sets (v7: four lines with 3% background; v8: pairs with a known offset) plus new ones: background only (the judge must be able to say K = 0), one line, crossing lines, lines closer than their scatter, a Cepheid-like pair, and an LPV-like set with a luminosity-function bulk. Scores: how often K is right, anchor error in units of the line scatter, and whether a fit from the judge's start reaches the likelihood of a fit from the true start. The pass bar is fixed before the runs: K right in at least 90% of runs on the separable cases, and low confidence reported on the inseparable ones.

2. **Cepheids, where the answer is known.** OGLE's own mode labels exist. Blind, the judge should find two lines above log P = 0.4 and, at all periods, should notice the SMC break and the extra overtone sequence. The fit from its start must reproduce d = 0.487 ± 0.006. Running the same plots with labels on measures how much the judge leans on what it has read.

3. **LPVs.** Compare the judge's regions with the hand-drawn set and the earlier agent set, then run (a), (b) and (c).

## What this does and does not buy
- It replaces a hand choice with a documented one of measured variance. Sequence identification is still an input, and the paper has to keep saying so.

- The data are still used twice, once to set the inputs and once to fit. A split is possible: the judge sees a random half and the fit uses the other half. That costs a factor √2 in the statistical error, which is not the dominant term for either tracer.

- It does not make the LPV fit region-free by itself. Only (a) or (b) working would.

## Implementation
- `multiline/judge/render.py`: renderings and the blind linear map.

- `multiline/judge/schema.py`: the record, its validation, and the conversions to lines and polygons.

- `multiline/judge/consensus.py`: matching lines across runs, medians, spread.

- `experiments/judge_propose.py`: the only file that calls an API (Anthropic Python SDK, the image as a PNG, the reply constrained to the schema). Writes `experiments/judge/records/<dataset>/<run>.json`.

- `experiments/judge_score_sims.py`: the simulation scores, from the records (`uv run python experiments/judge_score_sims.py`; calls no API).

- `figures_and_tables/runs.toml`: a `[judge]` section (model id, number of runs, bin sizes, rounds).

- Tests, none of which touch the network: schema conversions (including the intercept convention), the blind map and its inverse, polygon round trip, consensus on synthetic records.

- Model: `claude-opus-5-5` for both roles (one model family, as decided).

- Cost: a few hundred image calls in total. I expect well under $50 but have not measured it; the first batch of simulations will give the real figure. Fits: about 2 minutes per Cepheid fit, about 2.5 hours per gated LPV fit.

## Order of work
1. **PR A.** Rendering, schema, consensus, simulation validation, and the methods subsection that reports the validation. Decision point: does the judge pass the bar on simulations? If not, stop here.

2. **PR B.** Cepheids: the judge sets K, the start and the period cut. One paragraph in Sec. 6.3.

3. **PR C.** LPVs: experiments (a), (b), (c), then a decision on the headline fit.

## Decisions for you
1. **Blind plots as the primary result?** I recommend yes, with labelled plots as a comparison.

2. **One** **model family or two?** A second, non-Anthropic model as an independent judge would strengthen the claim that the result is not one model's habit. It adds a provider and a key.

3. **Split the sample between judge and fit?** I recommend no for the first pass and yes as a reported variant.

4. **Scope in the paper.** A methods subsection with the simulation validation, or tooling that the paper mentions in a sentence?

5. **Which LPV options to run.** I recommend (a) and (b) first, since both are cheap to test with EM, and (c) only if both fail.
