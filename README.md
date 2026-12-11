# multiline: robust multi-line fitting

Code, data, committed analysis outputs and LaTeX source for

> J. S. Bloom, P. D. Baines & N. Ulle, *Robust Multi-line Fitting with
> Application to the Cosmic Distance Ladder* (`writeup/Distance.pdf`).

`multiline` is a Bayesian mixture model for data that follow several linear
relations at once, where the relation each point belongs to is unknown: a
Student-*t* mixture of lines with heteroscedastic errors in both coordinates
marginalized analytically, optional background and gating components, a
truncated likelihood for region-selected samples, EM initialization, and an
exact parallel-tempering MCMC sampler. A joint model for several samples with
shared slopes and per-sample offsets estimates a relative distance modulus; the
paper applies it to OGLE-III long-period variables and classical Cepheids in the
Magellanic Clouds.

This repository is a snapshot of the development repository holding what the
paper needs. Exploratory experiments that the paper does not report are not
included.

## Reproducing the paper

Requirements: [uv](https://docs.astral.sh/uv/) (it installs Python 3.13 and
the locked dependencies) and [tectonic](https://tectonic-typesetting.github.io/)
for the PDF.

```bash
make install   # uv sync --dev
make all       # tests -> cached fits -> figures -> numbers -> PDF -> check
```

`make all` takes a few minutes: every fit is cached in `results/` and reruns
only if its data, settings or code have changed. The steps are also available
on their own:

| Target          | What it does |
|-----------------|--------------|
| `make test`     | the test suite (about 430 tests, under a minute on a laptop) |
| `make figures`  | checks every cached fit against its inputs and code, refits stale ones, renders Figures 2–8 |
| `make numbers`  | writes `writeup/generated/` (every number, table row and the provenance table) |
| `make paper`    | `make numbers`, then builds `writeup/Distance.pdf` |
| `make check`    | fails if any committed number, table, figure or provenance entry is stale |

The build is byte-reproducible: after `make all` on a fresh clone, `git status`
shows no changes. The figures, the numbers, the provenance table and the PDF
are rebuilt identical to the committed files (figure PDFs are stamped with a
fixed date, and the paper with `PAPER_DATE_EPOCH` in the `Makefile`).

`make check` is what CI runs on every push (`.github/workflows/ci.yml`).

To refit everything from scratch, delete the caches (`results/*.nc`,
`results/cache/`, `writeup/results/`) and run `make all`; the full set of fits
takes several hours on a laptop. The one exception is the visual judge
(Sec. 3.2 of the paper): its proposals came from a language-model API and are
committed as records in `experiments/judge/records/`;
`experiments/judge_score_sims.py` scores them offline.
`experiments/judge_propose.py` makes new records and needs the `judge` extra
and Anthropic API credentials.

## Provenance

No number in the paper is typed by hand.

- `figures_and_tables/runs.toml` holds every run setting (iterations, burn-in,
  temperature ladder, seeds, priors, input and cache paths). Fit, figure and
  number scripts read it, and the paper prints its values through macros.
- `figures_and_tables/generate_paper_numbers.py` reads the cached posteriors
  and writes `writeup/generated/numbers.tex` (311 macros), the bodies of
  Tables 1–3, and `writeup/generated/provenance.csv`. It also checks invariants
  (for example, that ESS does not exceed the number of draws and that every
  cache was made with the current settings) and writes nothing if one fails.
- `writeup/generated/provenance.csv` has one row per value and source file:

  | column          | meaning |
  |-----------------|---------|
  | `kind`          | `macro`, `table` or `figure` |
  | `name`          | macro name, table file, or figure PDF |
  | `value`         | text the paper prints (for a table, SHA-256 of its rows; for a figure, SHA-256 of the PDF) |
  | `code`          | function or script that computed it |
  | `source`        | a file it was computed from (repo-relative) |
  | `source_sha256` | SHA-256 of that file (for a directory, of its files) |

  `writeup/Distance.tex` and `references.bib` appear as sources of the
  literature comparison (Sec. 6.4), which uses only the papers the text cites.
  They are listed without a checksum, so that editing the prose does not
  invalidate the table.
- Each figure has a `writeup/figures/<name>.provenance.json` with the SHA-256
  of the inputs it was rendered from and of the PDF itself.
- Each cached fit stores the arguments it was run with and is keyed on its
  inputs and on hashes of the code that produced it (`multiline/cache_utils.py`).
- `scripts/check_paper_consistency.py` regenerates all of the above into a
  temporary directory and fails if any committed file differs, if an invariant
  fails, if the paper uses an undefined generated macro, or if a figure's
  inputs have changed since it was rendered.

Run settings and analysis decisions, with the reasons for them, are logged in
`docs/decisions.md`.

## Layout

```
multiline/              the package (models, EM, samplers, I/O, caching, visual judge)
tests/                  pytest suite
figures_and_tables/     runs.toml, figure renderers, number generator
scripts/                check_paper_consistency.py
experiments/            scripts that made the datasets, regions and cached fits;
                        hand-drawn and agent regions; visual-judge records
data/                   simulated datasets, OGLE-III catalogs, published offsets
results/                cached fits (NetCDF) and visual-judge scores
writeup/                Distance.tex, references.bib, figures/, generated/, Distance.pdf
docs/                   decision log and the visual-judge plans
```

## Data

- **Simulations** (`data/sim_4line_*`): made by
  `experiments/generate_v7_realistic_errors.py` (Figs. 3–4) and
  `experiments/generate_v8_datasets.py` (Fig. 5), with the true parameters in
  the `*_pars.txt` files and true memberships in `*_ind.txt`.
- **OGLE-III long-period variables** (`data/ogle_cepheids/ogle_{lmc,smc}_lpvs.*`):
  the OGLE-III LPV catalogs (Soszyński et al. 2009, 2011) cross-matched with
  AllWISE and 2MASS photometry (the `.csv` files, as retrieved), converted by
  `convert_lpvs_to_parquet.py`, which adds the Wesenheit magnitude
  W<sub>JK</sub> = K<sub>s</sub> − 0.686 (J − K<sub>s</sub>).
- **OGLE-III classical Cepheids** (`data/ogle_cepheids/ogle_{lmc,smc}_cepheids.parquet`):
  built by `process_ogle_data.py` from the OGLE-III catalog files in
  `data/ogle_cepheids/{lmc,smc}/` (Soszyński et al. 2008, 2010), downloaded from
  <https://ftp.astrouw.edu.pl/ogle/ogle3/OIII-CVS/>.
- **Published LMC–SMC offsets** (`data/literature_delta_mu.toml`): the values
  in Fig. 8, each with its reference.
- **Regions** (`experiments/em_initial_regions_{lmc,smc}.json`): the
  hand-drawn polygons (drawn with `interactive_region_drawer.py` and
  `interactive_region_adjuster_smc.py`); `experiments/regions/*_agent.json`:
  the independent selection written by `make_agent_regions.py`.

Please cite the OGLE and 2MASS papers listed in the manuscript if you use these
catalogs.

## Using the package

```python
import numpy as np
from multiline.em_with_lane import run_em_robust
from multiline.em_to_mcmc import em_to_mcmc_init
from multiline.mcmc import parallel_tempering_with_errors

# y, x: observations; sigma_x, sigma_y: their 1-sigma errors (arrays)
em = run_em_robust(y, x, sigma_x, sigma_y, K=2, n_starts=5)   # point estimate
init = em_to_mcmc_init(em, x)                                   # sampler start
fit = parallel_tempering_with_errors(
    y, x, sigma_x, sigma_y, K=2, init_params=init, iters=4000, burnin=1000, nu=5.0
)
fit["samples"]   # cold-chain draws: mixing weights, intercepts, slopes, scatters
```

Intercepts are stored at x = 0 (`multiline/conventions.py`). The joint
multi-sample model is `multiline.joint.fit_joint_offset`; see
`experiments/fit_ogle_joint.py` for its use on the OGLE data.

## Use of AI tools

The analysis code and manuscript were prepared with the assistance of
generative AI tools (OpenAI Codex; Claude Code, with the Claude Opus 5.5 and
Claude Fable 5.2 models; GitHub Copilot; and Gemini 5 Neon). The authors
reviewed and take full responsibility for all content.

## License

Code: MIT (`LICENSE`). Manuscript text and figures (`writeup/`): CC BY 4.0.
The OGLE, 2MASS and AllWISE data remain subject to the terms of their
providers.

## Citation

See `CITATION.cff`.
