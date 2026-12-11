# Visual judge, first attempt (2026-12-04): frozen

The 80 records of the first validation of the visual judge, and their scores
in `results/judge_sims_attempt1.json`. The bar fixed before those runs was not
met (`docs/decisions.md`). Nothing here is read by current code.

The simulations, the second role and the scorer have changed since. To
reproduce the scores from the records, use the code of commit `1d28254` of the
development repository (the public snapshot, github.com/profjsb/multiline-public,
carries only the current code, so there the scores are a committed output):

```bash
git worktree add ../judge-attempt1 1d28254
```

and there run `uv run python experiments/judge_score_sims.py`.
