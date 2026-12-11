# Plan: second attempt at validating the visual judge
Status: reviewed by J. S. Bloom on 2026-12-05. Decided: no second role (decision 1); five realizations per kind, 400 runs (decision 2); `max_tokens` up to 125,000. Decisions 3 and 4 drew no comment, so the recommendations written there stand. Implemented (simulations, driver, scorer, tests). **Result (2026-12-05, 400 runs): the bar is met** — the consensus is right on 44 of 45 separable datasets, on at least 4 of 5 of every kind, and all five inseparable datasets name the true K; details in `docs/decisions.md`. One change from the draft, made before any run: a kind that counts as separable keeps neighbouring lines at least 3.5 scatters apart, so the scatter of `lpv_like` is varied only as far as that allows (`docs/decisions.md`).
## Where the first attempt left us
The first attempt (80 runs, 2026-12-04) failed the bar fixed before the runs: `bulk_only` and `lpv_like` each had K right in 3 of 8 runs. Details are in `docs/decisions.md`.

This design was written after seeing those results. That makes it a second attempt, not a rescue of the first: its rules are fixed below, before any new run, and it is tested only on simulations that have not been drawn yet. The paper, if it reports the judge at all, reports both attempts.
## What the first attempt's records show
Each record stores every round, so the 80 runs can be re-read under other rules without calling the API. Three findings shape the design. All three are post hoc.

**1. The second role did not earn its place.**

| What the second role did | Runs | Outcome |
| --- | --- | --- |
| Reported a ridge with no line | 5   | Wrong all 5 times (3 on `bulk_only`, 2 on `lpv_like`) |
| Asked for a line to be moved, K right before and after | 10  | Worst line closer to the truth in 1, unchanged in 7, further in 2 |

It also roughly doubled the cost of a run.

**2. The proposer's first answer is better than the final one, and the consensus of first answers is right everywhere it can be.**

| Simulation | True K | K right, final answer | K right, first answer | Consensus of first answers |
| --- | --- | --- | --- | --- |
| `bulk_only` | 0   | 3 of 8 | 6 of 8 (one run returned no record) | K = 0 |
| `lpv_like` | 5   | 3 of 8 | 6 of 8 | K = 5, 7 faint lines dropped |
| the other seven separable cases |     | 8 of 8 | 8 of 8 | true K |
| `parallel_2sigma` (inseparable) | 2   | 0 of 8 | 0 of 8 | K = 1 |

On the nine separable cases the consensus of first answers has the true K, its worst line is 0.53 of the line's scatter from the truth, and the offset between panels is off by at most 0.043.

Single runs still miss: 6 of 8 is below 90%. No simple rule fixes that. The obvious one, counting only lines reported with medium or high confidence, repairs `bulk_only` and `lpv_like` but breaks `v7_four_lines` (5 of 8) and `v8_pair` (2 of 8), because real faint lines are also reported with low confidence.

**3. The first bar judged the wrong unit.** The plan always had the fits use the consensus of eight runs, with K the most common value and a line dropped if fewer than half the runs found it. The bar was put on single runs. A single run is not what any fit would be started from.
## The design
### Changes to the procedure
1. **No second role.** A run is one proposer conversation: pictures, up to four zooms, one record. Checking is done by replication, eight independent runs on different blind maps, and by the consensus rule. The second role's code stays in the driver, switched off by a setting, until this attempt is judged.

2. **The unit is the consensus of eight runs.** Consensus rules are unchanged from the first attempt (`min_support = 0.5`, `match_tol = 0.03`). A run that returns no usable record counts as a run that found nothing.

3. `max_tokens` **goes from 32,000 to** **64,000.** One run of the first attempt was lost to the limit. (After review: 125,000.)

4. **The proposer's instructions are unchanged**, apart from deleting the two words "revisions included" from the sentence on zooms. There is therefore nothing to tune and no development runs.

### New simulations
- **Five realizations of each of the ten kinds**, 50 datasets, 400 runs (three in the draft; five after review). A rate over consensuses needs more than one dataset per kind.

- **New seeds and varied parameters.** Each realization draws its number of points, scatter, slopes and background fraction from a range around the first attempt's values (roughly a factor of two in counts and background, ±30% in scatter, ±10% in slope). The separations of the two parallel kinds stay fixed in units of the scatter (5 and 2), since that is what defines them.

- **Two defects of the first suite are fixed.** `bulk_only` piled about 70 points at the top of the cloud. The sequences of `lpv_like` ended at a sharp vertical edge, which every judge remarked on. Neither caused the failures, as far as the judges' comments show.

- The first attempt's records and scores move to `experiments/judge/attempt1/` and `results/judge_sims_attempt1.json` and are not touched again.

### The bar, fixed before any run
On a **separable** dataset the consensus is right when all of these hold:

- its K is the true K, and that K was given by more than half of the eight runs;

- every true line is matched by a consensus line (within `match_sigma = 3`, as before);

- the worst consensus line is within 1.0 of its scatter of the truth.


The suite passes when:

- the consensus is right on at least 41 of the 45 separable datasets (the same 90% as the draft's 25 of 27), and on at least 4 of 5 of each kind;

- on each **inseparable** dataset, the true K is either the consensus K or named as an alternative by at least half of the runs.


The second condition is the first attempt's rule for `parallel_2sigma` in plainer form. It does not ask for low confidence: two lines two scatters apart make one ridge, and "one line, clearly" is an accurate description of the picture. What the judge must do is name the other possibility, so that the fit can test it. The original plan's wording ("low confidence reported on the inseparable ones") is dropped, and this document says so.

Reported but not part of the bar: the K of single runs, the offset errors, and whether EM from the consensus ends where EM from the truth ends.
### If it fails
Stop. No third attempt on this design.
### Cost and time
About $40 and 2–2.5 hours for the 400 runs, estimated from the first attempt ($15.40 for 80 runs with the second role, about half of that without). You would run it from your terminal as before; the driver resumes after an interruption.
## Order of work
1. Implement: the realizations, the switch for the second role, the consensus bar in the scorer, tests. Commit, with the bar in `runs.toml`.

2. You run the 400 runs. I score, commit records and scores, and report.

3. If the bar is met: the methods subsection, reporting both attempts. Then PR B (Cepheids) as planned.

## What this would and would not show
- It would show that eight blind runs, combined by a fixed rule, give the right number of lines and usable starting lines on simulated planes like ours, including a no-line cloud and a crowded LPV-like plane.

- It would not show anything about region boundaries. The widths the judge reports are not scored by this suite, and the second role, which was meant to check them, is gone. If the LPV fits later use hard regions (option c of the first plan), the widths need their own test.

- It would not show that a single run can be trusted. The first attempt says it cannot.

## Decisions for you
1. **Drop the second role, or keep it as a veto?** I recommend dropping it. A veto-only reviewer (may reject a line, may not add one) is the alternative; the first attempt gives no evidence that it would help, and it doubles the cost.

2. **Three realizations per kind, or five?** I recommend three (240 runs). Five is 400 runs, about $40, and a tighter statement.

3. **The inseparable case.** I recommend the rule above (the true K must be named). The alternative is to require low or medium confidence, which needs a change to the proposer's instructions and development runs to check it.

4. **Vary the parameters between realizations, or only the seed?** I recommend varying them, so that the result is not about one picture per kind.
