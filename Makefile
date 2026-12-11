# Reproduce the paper: make all  (tests -> fits -> figures -> numbers -> PDF -> check)
#
# Fits are cached (results/*.nc, committed). A fit reruns only when its data,
# settings (figures_and_tables/runs.toml) or code change, so `make all` on a
# fresh clone takes minutes; a full refit takes several hours.

UV     ?= uv
PY     := $(UV) run python
export MPLBACKEND := Agg

# Steps share generated files (figures, numbers, PDF); never run them in parallel.
.NOTPARALLEL:

# The paper-consistency test compares the committed caches with the paper, so
# in `make all` it would fail before the pipeline refreshes them; `make all`
# runs the same check (make check) at the end instead.
CONSISTENCY_TEST := tests/test_paper_numbers.py::test_paper_consistency_against_caches

.PHONY: help all install test test-fast lint fits figures numbers paper check clean-latex

help:  ## List targets
	@awk 'BEGIN {FS = ":.*## "} /^[a-z-]+:.*## / {printf "  %-12s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

all:  ## Tests, cached fits, figures, numbers, PDF, consistency check (in that order)
	$(UV) run pytest tests/ -q --deselect $(CONSISTENCY_TEST)
	$(MAKE) figures
	$(MAKE) paper
	$(MAKE) check

install:  ## Install the package and dev tools (uv)
	$(UV) sync --dev

test:  ## Full test suite
	$(UV) run pytest tests/ -q

test-fast:  ## Tests without the slow ones
	$(UV) run pytest tests/ -q -m "not slow"

lint:  ## ruff lint + format check
	$(UV) run ruff check .
	$(UV) run ruff format --check .

# generate_all.py refreshes stale fits, then renders the figures. Figure 6
# computes its stat+sys error bar from the variants cache with the same code as
# generate_paper_numbers.py, so it does not depend on numbers.tex; `make numbers`
# (run by `make paper`) writes the paper's numbers separately.
figures:  ## Validate/refresh cached fits, then render Figures 2-8
	$(PY) figures_and_tables/generate_all.py --yes

fits: figures  ## Alias: fits are run (if stale) by the figure step

numbers:  ## Regenerate writeup/generated/*.tex from the caches
	$(PY) figures_and_tables/generate_paper_numbers.py

# The paper's "Draft version <date>" and its PDF metadata use this date, so the
# same sources always build the same bytes. Set it to the version's date
# (seconds since 1970, UTC): 1796990400 = 2026-12-11 12:00 UTC.
PAPER_DATE_EPOCH ?= 1796990400

paper: numbers  ## Build writeup/Distance.pdf (tectonic)
	cd writeup && SOURCE_DATE_EPOCH=$(PAPER_DATE_EPOCH) tectonic Distance.tex

check:  ## Paper numbers and figures match the caches
	$(PY) scripts/check_paper_consistency.py

clean-latex:  ## Remove LaTeX build byproducts
	rm -f writeup/*.aux writeup/*.log writeup/*.out writeup/*.bbl writeup/*.blg
