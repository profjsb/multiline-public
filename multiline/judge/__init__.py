"""A visual judge for sequence identification (see ``docs/PLAN_visual_judge.md``).

A language model looks at pictures of a period-luminosity plane and returns
the number of sequences, anchor points along each ridge and the widths to the
neighbouring valleys. The code here makes the pictures, checks and converts
the model's record, and combines several runs. None of it calls a model and
none of it fits anything: the only file that talks to an API is
``experiments/judge_propose.py``.

- ``render``: the pictures and the blind linear map of the coordinates.
- ``schema``: the record a run returns, its validation, and the conversions
  to lines (intercepts at x = 0) and region polygons.
- ``consensus``: matching lines across runs, medians and run-to-run spread.
- ``sims``: simulated planes with known truth, and the scores against it.
"""
