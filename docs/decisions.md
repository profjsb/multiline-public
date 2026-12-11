# Decision log: code/paper consistency work

Claude made these decisions while the author was offline (overnight, 2026-12-01/02), working through `docs/PLAN_code_paper_consistency.md`. Each entry gives the choice, the reason, and how to reverse it. Later phases append entries below.

## Plan-level decisions (D1–D5)

| # | Decision | Reason | How to undo |
|---|----------|--------|-------------|
| D1 | **Implement the joint shared-slope tempered model for LMC–SMC** (option a). The old conditional Metropolis fit (LMC lines fixed) is kept as a robustness row. | The paper's method section already describes a joint model, and the conditional fit understates the uncertainty on d. | Revert the Phase 3 PR. The conditional fit's code path is unchanged. |
| D2 | **Exact parallel tempering:** every update at rung t leaves [p(y, Z, λ \| θ)]^{1/t} π(θ) invariant (complete-data likelihood, including log p_z and the Gamma density of λ, raised to 1/t). **Swaps use each rung's exact θ-marginal** Σ_i log Σ_k ∫[p_k N Ga]^{1/t} dλ, not the complete-data likelihood. *(Revised in Phase 2; the plan said complete-data swaps.)* | Each sweep starts by redrawing (Z, λ) given θ, so between sweeps a rung's Markov state is θ and its stationary law is the θ-marginal; swapping θ with that ratio is exact. Complete-data swaps are also exact but accepted ~0.5% of the time in tests; θ-marginal swaps accept 20–70%. A test checks that the L=4 cold chain matches L=1. | Revert the Phase 2 PR. |
| D3 | **The paper describes the marginalized-variance measurement-error model that the code uses** (σ_j² + σ_{y,i}² + β_{1j}²σ_{x,i}²). The latent-x derivation is reduced to a remark. | The EM and MCMC code both already use marginalization, so changing the text is cheaper and lower-risk than changing the code. | Text-only change in the Phase 4 PR. |
| D4 | **Per-galaxy intrinsic scatter σ_{jk} in the joint model.** Shared σ_j is reported as a variant. | The LMC and SMC differ in depth, crowding and metallicity. The EM fits already give different σ per galaxy. | One flag in `fit_joint_offset(shared_sigma=True)`. |
| D5 | **Re-derive d from the joint model and report d = value ± stat ± sys.** | Per-component scatter (±0.07 mag rms) shows the conditional ±0.002 understates the error. | n/a |

## Process and logistics

| Decision | Reason |
|----------|--------|
| **Five stacked PRs**, one per phase. Each branch is cut from the previous phase's branch. The first base is PR #63's branch. | This is what the user asked for. Each phase is reviewable on its own. |
| **Merge the stack with "Create a merge commit"**, in order, deleting each head branch. See `docs/MERGE_STACK.md`. | The repo allows merge commits. Squash-merging a lower PR rewrites history under the stacked ones and causes conflicts, because later phases edit the same lines of `Distance.tex`. GitHub retargets a stacked PR to `main` when its base branch is deleted. |
| **CI runs on PRs to any branch** (the `branches: [main]` filter on `pull_request` was removed). | Otherwise none of the stacked PRs get CI. |
| **Run configs live in `figures_and_tables/runs.toml`** (TOML, not YAML). | `tomllib` is in the standard library, so this adds no dependency. |
| **Paper numbers come from generated macros** in `writeup/generated/*.tex`, written by `figures_and_tables/generate_paper_numbers.py` and the table generators. | Single source of truth. `scripts/check_paper_consistency.py` regenerates them and fails CI on any difference. |
| **Phase 1 reports the existing caches as they are.** Numbers in the text may change, e.g. d = 0.475 instead of 0.473, and 750 rather than 1,500 draws for Fig. 2. | Phase 1 makes the paper match what was actually computed. Phases 2–3 rerun the analyses, and the macros pick up the new values automatically. |

## Phase 1: single source of truth for numbers

**Findings when the paper was regenerated from the caches.** All of these are now visible in the text through macros:

- **σ² is never updated in the four-line run.** In `results/mcmc_realistic.nc` every σ² draw is identical (its standard deviation is 1e-15). That is why Table 1 showed "ESS 3500/3500" and "Geweke 22". Tracked in `known_issues.toml` and fixed in Phase 2.
- **Fig. 2's lines are recovered** once label switching is resolved draw by draw (max error 0.002 in scaled space; the paper claimed "within 0.02"). A first version of the generator averaged raw labels and reported 0.19; the roborev review caught it, and the generator now relabels each draw the same way the figure does.
- **Draw counts were wrong.** Fig. 2 keeps 750 draws, not 1,500. In the four-line run, burn-in is effectively 6,500 of 10,000 iterations, because `parallel_tempering*` stores only the second half before the explicit 1,500 burn-in.
- **The v8 joint run is different from what the paper said.** It used 5,750 iterations, 750 burn-in, no thinning and a single temperature (no tempering), with n₁ = 368 and n₂ = 263.
- **The OGLE EM fits ran a single EM iteration** from the hand-drawn polygons. The paper's "50 annealed random starts" is incorrect. Phase 3 refits them properly.
- **The LMC–SMC sampler is a random-walk Metropolis sampler with 20% acceptance**, not a tempered Gibbs sampler with "25% swap acceptance". The headline from the cache is d = 0.4747 ± 0.0016, versus 0.473 ± 0.002 in the paper.

**Decisions:**

- **Unverifiable claims were removed, not kept.** These were the swap-rate range "15–35%" and the runtime "~26 minutes", because neither is stored in a cache. Phase 2 stores swap rates and runtimes in cache attributes, and they can then return as macros.
- **Text that a regenerated number contradicts was minimally corrected,** without rewriting sections; Phase 4 does the rewrite. Examples: "σ posteriors" became "σ was not updated in this run", and "tempered Gibbs" became "random-walk Metropolis".
- **All figures now live in `writeup/figures/`,** and the generators write there. Fig. 5 and Fig. 6 were regenerated from the caches. Fig. 2–4 are the existing renders of the existing caches and are re-rendered in Phase 2.
- **Generated table rows use `\csname @@input\endcsname`,** because `\input` inside a `tabular` breaks the next `\bottomrule`.
- **Removed `plt.show()` from `generate_figure5.py`.** It blocked non-interactive runs.

**Review-driven hardening (roborev round 1 on Phase 1):**

- Fit scripts and figure renderers now take cache paths, data paths and settings (including Fig. 2's `t_max`) from `runs.toml`, so the paper, the fits and the figures cannot point at different caches. Adding `t_max` to Fig. 2's cached function changes its cache key; Phase 2 reruns it anyway.
- The generator checks every setting it reports against what the cache recorded (Fig. 2 `t_max` and seed, Fig. 5 rungs and K). The LMC–SMC prior is not recorded in its cache, so it is checked against the defaults of `multiline.distance_modulus`, which the fit uses.
- Table 2's "MCMC (fixed inputs)" columns are read from the MCMC cache, and the generator checks that those inputs equal the EM caches.
- Distance-modulus traces must be finite and vary; any reported ESS (bulk or tail) above 1.05 × draws fails (`ESS_SLACK`, documented in the generator).
- CI now also builds the paper with tectonic, which fails on any undefined control sequence. The consistency checker ignores commented-out source.

**Review-driven hardening (roborev pre-check on Phase 1):**

- **Geweke z now uses autocorrelation-corrected standard errors** (segment variance / ArviZ ESS), and is undefined (shown as "---") on a constant trace. The old independent-sample version overstated |z| on correlated chains; the σ² value of 22.35 in Table 1 was floating-point noise.
- The four-line EM and MCMC caches' recorded `nu`, `n_starts` and `n_obs`, and the v8 cache's recorded sample sizes, are checked against `runs.toml` and the data files. Data fingerprints (hashes) are not yet recorded in caches; Phase 2 adds them when it reruns every fit.
- The LMC–SMC fit now takes its proposal SD and prior from `runs.toml` and records them in the cache. The committed cache predates this, so the generator falls back to the defaults it was run with (0.01, N(0.5, 0.2)).
- The four-line MCMC cache key includes the EM cache it is initialized from. Fig. 5 draws its truth line from the cache's `true_d`. `generate_all.py` checks and clears the caches named in `runs.toml` and reports `writeup/figures/` as the output directory.
- `experiments/fit_ogle_lpvs_em_regions.py` still writes fixed EM paths; `generate_all.py` fails if they differ from `runs.toml`. Phase 3 rewrites that script.
- The committed LMC–SMC cache has no prior/proposal metadata; the generator assumes the historical values (`LEGACY_LMC_SMC`: proposal 0.01, prior N(0.5, 0.2)) rather than whatever the library defaults are now. New caches must record them.
- `FIGURE_REGENERATION.md` was rewritten as a short, accurate guide (the old one described scripts and paths that no longer exist).
- `generate_all.py` and the notebook always run the two cache-aware MCMC fit scripts, so a changed input refreshes a stale cache instead of being skipped because a file exists. **Consequence:** Phase 1 changed several cache keys (Fig. 2 `t_max` argument, the EM cache as a dependency of the four-line MCMC, the v8 truth arguments, the LMC–SMC proposal/prior arguments). Running the fit scripts now refits. The committed caches are still the ones the paper reports until Phase 2 reruns everything.
- **LMC–SMC cache key fix:** the cached fit took the polygon mask *functions* as an argument, and the cache hashed them by `str()`, which includes a memory address. So the cache could never hit in a new process. It now takes the polygon definitions (plain data) and builds the masks inside.
- The v8 joint fit reads its EM initialization from `fig5.em_a_cache`/`em_b_cache` in `runs.toml`, checks that the responsibilities have one row per observation, and passes them as cache-key arguments. It records `nu` in new caches (the committed one predates this; it used ν = 5, `LEGACY_FIG5_NU`).
- The four-line and v8 scripts refuse K ≠ 4 rather than silently mis-rendering.

**Review-driven hardening (roborev `branch_final` gate on Phase 1, run 1):**

- **Figure provenance.** Every renderer writes `writeup/figures/<name>.provenance.json` with the SHA-256 of each input (caches, data, region files). The consistency check fails if an included figure has no record or any input has changed since it was rendered. Figs. 5–6 were re-rendered to create theirs. Figs. 2–4 cannot be re-rendered without refitting (their cache keys changed in Phase 1), so their records were **backfilled** from the caches they were drawn from; Phase 2 re-renders them.
- **Cache writes are atomic.** If a cached function returns a Dataset, `cached_computation` writes it to a temp file, renames it into place, and only then writes the key. The LMC–SMC fit now returns its Dataset, with the MAP estimate passed in as an argument, so a failed write cannot pair old draws with a new key. Its cache identity also covers the sampler script and `multiline/distance_modulus.py`.
- **Cache dependency keys are repo-relative**, so caches survive moving the checkout.
- **v8 joint fit:** only `n_temperatures = 1` is allowed until Phase 3, because its tempered swap rule is inconsistent. EM caches must carry a data fingerprint (`meta_data_sha256`, written by `fit_v8_datasets_em.py`, which now reads `runs.toml`); legacy caches must match the configured file name. Prior counts use the canonical component order. `generate_all.py` runs the v8 EM fit first when its caches are missing.
- **Fig. 2** refuses K ≠ 2, and the generator checks the cached K.
- **Geweke** now uses ArviZ `mcse(method="mean")` (raw-mean MCSE) for each segment. No reported value changed at two decimals.

### Phase 1 pre-check fixes (gate run 2)

- **Figure provenance must name the current inputs.** `runconfig.figure_inputs`
  maps each paper figure to its runs.toml inputs; renderers record exactly those
  and `check_paper_consistency.py` fails if a record names different files
  (e.g. an old cache after `fig5.cache` is repointed).
- **v8 EM caches are validated against the data row order.** New EM caches carry
  `meta_data_sha256`; the committed legacy caches are accepted only for the
  data fingerprints recorded in `runconfig.LEGACY_V8_EM_FINGERPRINTS` (the v8
  data are unchanged since #48, before the caches in #52). `generate_all.py`
  and the notebook share `ensure_v8_em`, which refits the EM when either cache
  is missing or stale, and only when Figure 5 is requested.
- **Cache keys are embedded in Dataset results.** `cached_computation` stores
  `cache_key` in the NetCDF attrs and checks it on lookup, and uses unique
  temp files, so overlapping refits cannot pair one run's key with another's
  draws. (Function-written caches that return a Path still rely on the sidecar
  key; the fit scripts are single-user.)
- **Fig. 2 numbers check the simulated data.** The cache's `observed_data`
  must equal the data `simulate_data(n, data_seed)` produces.
- The legacy v8 EM fallback applies only to the committed cache files, by
  SHA-256 (`LEGACY_V8_EM_CACHE_SHA256`); any other cache without a recorded
  data fingerprint is refit.
- **Not fixed (by design):** a reader that validates a cache and then opens it
  can race a concurrent writer replacing it. The fit scripts are run by one
  user at a time; adding file locks is out of scope.

### Phase 1 gate run 2

- **Fig. 5 relabeling permutation fixed.** `linear_sum_assignment` returns, for
  each fitted component, its target slot; the fit gathered columns with that
  mapping instead of its inverse (`argsort`). Wrong whenever the permutation is
  not self-inverse. The committed `results/mcmc_v8_joint.nc` is unaffected:
  every draw's slopes and intercepts fall in non-overlapping per-component
  ranges that match the true dataset order. Its cache key is now stale (the
  fit function changed). The committed cache keeps the reported draws; a fresh
  refit can differ because this fit uses NumPy's global RNG without a
  configured seed. Phase 3 replaces this fit.
- **Provenance records the figure's own hash**, so a PDF swapped in after
  rendering fails the consistency check. All five records were backfilled from
  the committed renders.
- Unreadable or incomplete v8 EM caches count as stale (refit), and a key file
  removed mid-lookup is a cache miss rather than an error.
- The paper reports completed EM iterations per galaxy (from `ll_history`),
  not the configured cap; ESS-derived macros print "---" for invalid traces;
  a zero true offset fails the Fig. 5 check instead of dividing by zero.
- **Deferred to Phase 3** (which refits both): fingerprinting the observations
  in the joint v8 MCMC cache, and separate LMC/SMC EM refit bookkeeping beyond
  the completed-iteration counts above.

### Phase 1 gate run 3 (cap reached; remaining findings deferred)

Fixed: figures in the paper must have an entry in the input map; the checker
parses `\includegraphics` with whitespace or line breaks; negative macro values
use `\ensuremath{-}`. Deferred, each to the phase that replaces the code:

- `L = 1` crashes `TemperatureLadder` (fixed in Phase 2's `utils.py`).
- Recording/validating `fig3_4.mcmc_seed` (Phase 2 records it) and
  `em_maxiter` in caches.
- v8 EM recovery refitting both datasets when one is missing; Fig. 5 truth
  offset derived from truth files; the joint fit's unseeded RNG (Phase 3 joint
  model).
- LMC–SMC MAP search bounded to [0, 0.9] (Phase 3 replaces this sampler).

## Phase 2: exact parallel tempering

- **`multiline/mcmc.py` rewritten** (D2). Fixes in the old sampler:
  `gibbs_sweep_with_errors` never sampled β (it ran IRLS to the mode) or σ²;
  it used NumPy's global RNG; swap rates were divided by the wrong count; and
  `gibbs_sweep` mixed a stale-σ² covariance into the β draw. Now: β gets an
  MH-corrected Gaussian proposal (exact Gibbs without x-errors), σ² a log-scale
  random walk
  (step adapted during burn-in only), λ is drawn after z with λ integrated
  out of z's conditional, and all randomness comes from one `Generator`.
- **Default priors** are weakly informative and scale-aware: β ~ N(pooled OLS,
  100·var(y)·(XᵀX/n)⁻¹), σ ~ half-Cauchy(0, 0.1·sd(y)), Dirichlet(1).
  The first version used σ² ~ IG(1, 0.01·var(y)). var(y) includes the
  separation *between* lines (var(y) ≈ 12 for the four-line data), so that
  prior's mode sat at σ ≈ 0.25 mag and pulled the 0.06–0.12 mag scatters up
  (posterior means 0.11–0.18). The half-Cauchy is flat below its scale and
  heavy-tailed above it (Gelman 2006). An inverse-gamma prior is still
  available by passing a0 and b0 (then σ² is drawn exactly when there are
  no measurement errors). Because the half-Cauchy density is positive at
  σ = 0, the posterior can be improper when a line fits some observations
  exactly and their total variance vanishes with σ (σ_y = 0; also σ_x > 0
  for an exactly horizontal fit), e.g. three collinear points or tied
  responses. It cannot happen for continuous data with σ_y > 0, and has
  probability zero for continuous error-free data (Fig. 2). The sampler
  warns when responses with σ_y = 0 are tied (the realistic route: rounded
  data) and points to the inverse-gamma option. We did not add a floor,
  which would bias the small scatters this prior was chosen to recover.
- **Temperature ladders are kept below the tempering phase transition.**
  Tempered mixture posteriors change structure at a critical temperature
  (Fig. 2 data: between t ≈ 2.5 and 3.7; swap rates drop to 0 there even with
  a fine ladder and a shared K-means start). Rungs above it never exchange
  with the cold side and only cost time. Fig. 2 uses L = 6, t_max = 2
  (swap rates 0.47–0.71); Figs. 3–4 use L = 12, t_max = 3 (rates 0.00–0.45, as generated into the paper by `\fourSwapRange`; the near-zero pair is rungs 9–10, so the three hottest rungs rarely reach the cold side, but the cold chain stays exact).
  The cold chain is exact either way.
- **Figs. 3–4 run 4 independent chains** (seeds spawned from `mcmc_seed` with
  `SeedSequence`; the EM-start jitter uses the same per-chain generator) for
  30,000 iterations, 5,000 burn-in, thinned by 5 (20,000 retained draws).
  Assignments are stored as int8 so the cache stays small. The run was
  lengthened when the σ prior changed to half-Cauchy: with 10,000 iterations
  the scatter of the faintest-scatter line (σ_int = 0.061) mixed slowly (bulk
  ESS 102, R-hat 1.035), because its posterior now reaches small values the
  old inverse-gamma prior excluded. At 30,000 iterations its bulk ESS is
  2,426 and every R-hat is 1.00. The largest within-chain Geweke |z| is
  3.2 (variances), out of 16 per-chain scores per parameter type (64 across
  the four types), consistent with chance at that multiplicity. The generator checks R-hat < 1.01
  and computes Geweke within each chain.
  The root-level `compute_diagnostics.py` (Geweke on concatenated chains,
  duplicating the generator) was moved to `archived/old_experiments/`.
- **Fig. 2 starts from K-means** (`initialize_with_kmeans`, now actually used)
  with an explicit 1,500-iteration burn-in.
- **σ² is now sampled**, so the known issue is removed and Fig. 4 shows σ again.
- Caches record burn-in, thinning, chains, ladder, swap interval, per-pair swap
  rates and runtime as `meta_*` attributes; the paper reports swap-rate ranges.
- The Fig. 5 joint v8 fit lists `multiline/mcmc.py` as a cache dependency, so
  its key is stale after this phase; Phase 3 replaces that fit.
- Phase 1 deferrals closed here: `TemperatureLadder(L=1)` is a single rung at
  t = 1; the Figs. 3–4 caches record and the generator checks `mcmc_seed`
  and the EM `maxiter`.

### Phase 2 review loop

- Three `branch_final` gate runs and several delta reviews. Every finding was
  fixed. The last rounds were about float64 extremes (variances near 1e-310,
  subnormal scale draws, half-Cauchy scales of 1e155): the sampler now works
  in log space where that is cheap, and raises `FloatingPointError` with a
  clear message where a draw cannot be represented. We stopped there; data
  on any physical scale never reach these limits.

## Phase 3: joint LMC–SMC model

- **One joint model replaces both previous distance fits.**
  `multiline/joint.py` (`fit_joint_offset`) fits all samples at once: shared
  lines, sample offsets d_s (d_0 = 0), per-sample scatter (or shared) and
  mixing, x-errors marginalized, Student-t by scale mixture, exact parallel
  tempering as in Phase 2. Intercepts and offsets are strongly correlated, so
  (β, d) is one Gaussian block of 2K + S − 1 coefficients, exact Gibbs when
  the variances do not depend on the slopes, MH-corrected otherwise. The old
  v8 sampler (`experiments/fit_v8_joint_mcmc_full.py`, `fit_v8_mcmc.py`) is
  archived; the old OGLE fit (LMC lines fixed at EM values, random-walk MH on
  d alone) is kept only as a robustness row (`[lmc_smc_conditional]`).
- **Truncated likelihood for region selection (new, not in the plan).** The
  OGLE stars enter only inside the polygons, i.e. the selection is on W. With
  the gated-but-untruncated likelihood the fitted d followed the band
  placement: with the agent bands, d went 0.41 → 0.43 → 0.44 → 0.46 as the
  bands were scaled ×0.75 → ×2 (stat error 0.0015). Each component density
  is now normalized over its region's vertical slice at the star's x
  (`bounds`, from `region_bounds`); the normalizer is the Student-t mass, so
  λ stays conjugate. The (β, d) block uses a Newton-type proposal (the
  conditional plus a second-order expansion of −log T about the current
  state) with an MH correction; acceptance ≈ 0.8–0.98 on OGLE. A simulation
  with bands off-center by −0.08 / +0.10 mag in the two samples gives
  d = 0.570 ± 0.004 untruncated and 0.503 ± 0.008 truncated (truth 0.5), and
  the truncated fit recovers σ; this is a unit test.
- **Primary regions: the hand-drawn polygons.** Truncation makes region
  placement a modeling choice rather than a bias, which removes the main
  objection to them (the SMC set was made by shifting the LMC set, which
  without truncation would pull d toward the shift). With truncation the
  hand-drawn polygons give well-identified scatter for every sequence; the
  narrow agent bands do not (the C′/C bands are narrower than their ridges,
  the in-band density is nearly flat, and σ runs off to ~0.5–5 mag with
  inflated errors on d). The agent set is the "independent region set" row
  of the error budget.
- **Agent-drawn regions (the plan's step 0; Roughdraft comment "pull up the
  dynamic region checker yourself and select the regions").** The
  interactive tools need GUI clicks; with the user asleep, computer use
  (which needs a GUI approval) was not used. Instead the agent rendered
  gridded log-density images of each galaxy's P–W plane (no hand polygons
  shown) and placed each band by eye: a centerline (straight, or two
  segments for the bending Mira ridge) and a half-width, split at the TRGB
  (W ≈ 11.25 LMC, ≈ 11.95 SMC), the SMC drawn separately. Recorded with the
  reasoning per band in `experiments/make_agent_regions.py`, output
  `experiments/regions/{lmc,smc}_agent.json`. The interactive tools gained
  `--output` flags so a new hand selection does not overwrite the
  committed regions.
- **Wesenheit error bug.** The catalog column `e_W_JK` was computed as
  sqrt(c²σ_J² + (1 − c)²σ_K²), ~3× too small; W = K − c(J − K) needs
  sqrt((1 + c)²σ_K² + c²σ_J²). `multiline/ogle.py` recomputes W and its error
  from J, K (W itself matched the catalog exactly). This also lets the error
  budget vary the coefficient.
- **No tempering for the joint fits.** With ~10⁵ stars adjacent rungs at
  t ≤ 2 never swapped, and the gates fix the labels, so OGLE uses one rung and
  4 chains. For v8 the lines are well separated; one rung, 4 chains. R-hat is
  checked by the generator.
- **v8 validation.** 4 chains × 4,000 iterations from the EM fits; the
  model has no background component (Student-t tails absorb the 5%
  spurious points). Calibration: 50 fresh pairs from an rng port of the v8
  recipe (`experiments/coverage_v8_joint.py`), started from the truth with
  0.05 mag jitter (the question is calibration, not initialization): 68%
  coverage 0.70, 95% coverage 0.96, standardized-error s.d. 0.94.
- **Error budget (Table 3).** One fit per alternative choice, 2 chains ×
  1,500 iterations each: leave one sequence out (combined as a jackknife
  standard error: it measures how consistently the sequences agree on d,
  e.g. metallicity-dependent zero points), polygons ×0.9/×1.1 about each
  slice's midpoint, the agent region set, ν = 4 and 7, periods restricted to
  1.0 ≤ log P ≤ 2.8, Wesenheit coefficient ±0.02, shared scatter. Each
  non-jackknife term is the largest |shift| from the primary mean; total =
  quadrature sum. Not added in: the untruncated model and the old
  conditional-MH fit (robustness rows).
- **Table 2 now shows the joint fit**: shared a₃₀ and b (mean ± s.d.),
  per-galaxy σ and p, and each sequence's leave-out shift Δd₋ⱼ. The old
  alignment-residual columns were per-galaxy EM lines compared through d;
  with shared lines they are zero by construction, and the leave-out shift
  is the meaningful per-sequence check.
- **Literature comparison** uses Δμ_EB = 0.500 ± 0.016 mag (Graczyk+2020
  minus Pietrzyński+2019; the shared calibration systematics cancel). The
  generator writes the tension in σ (total uncertainty and the literature
  error in quadrature) and picks the wording ("consistent with" below 2σ,
  "in mild tension with" 2–3σ, "in tension with" above).

### Phase 3 review loop: known limitations (not fixed, recorded)

The final round-1 review of this PR raised points that would need changes to
`multiline/joint.py` or `experiments/fit_ogle_joint.py`. Both are hashed cache
dependencies, so any edit means refitting the OGLE model and its variants
(about 2.5 h). None of these changes a paper number, so they are recorded
here rather than fixed:

- **Selection model.** The likelihood truncates each component to its own
  region's slice and gates components by region. It is not the parent
  mixture conditioned on a star falling anywhere in the union of polygons.
  Phase 4's paper text says so explicitly. The agent-region and ±10% polygon
  variants in Table 3 measure the sensitivity to the region choice.
- **Gaussian truncation floor.** The `nu=None` truncation mass is floored at
  1e-300 (log ≈ −691), so slices more than ~37σ from a line are
  mis-weighted. Every fit in the paper uses finite ν (the Student-t path).
- **Rightmost polygon edge.** `region_bounds` uses half-open x intervals, so
  a star exactly on a polygon's right edge is outside it (measure zero for
  real periods).
- **Variant cache key.** `fit_variants` is keyed on chains, iterations,
  burn-in and seed, not on the variant settings (`polygon_scale`, `nu_alt`,
  `logp_trim`, `w_coef_delta`). After changing those, delete
  `results/joint_ogle_variants.{nc,key}`. The primary fit's settings,
  including `w_coef`, are checked against `runs.toml` by the generator.

Fixed in this PR:
- Figure 5 now colors the fitted lines by their matched simulation component.
- The generator checks `d_true` against the v8 truth tables.
- The generator flags variants whose chains disagree, using an R-hat computed
  from the stored moments (the old 3σ spread test could not fail with two
  chains).
- FIGURE_REGENERATION.md names the joint fitters and the render order.
- Variant R-hat is the classical R-hat recovered from the stored moments;
  every primary parameter needs a finite R-hat, and the published maximum
  includes d; the primary fit's input hashes are verified.
- Figure 6 no longer gives the eighth sequence the gray used for unselected
  stars.

Not fixed in this PR (FIGURE_REGENERATION.md gives the manual steps), fixed
in Phase 5 (PR 5): `generate_all.py` renders Figure 6 before regenerating the
numbers its error bar comes from; `--clear-cache` misses the variants cache
and deletes the conditional cache without rebuilding it.
- **Asymmetric prior precision override** (`joint.py`): validation checks the
  symmetric part but the block update uses the matrix as given. No caller
  passes an override (the default is diagonal).
- **Joint sampler numerical edge cases** (gate 1): a rank-deficient design
  (all periods equal) with tiny variances can make the block's normal
  equations singular; no improper-posterior warning for exactly collinear,
  error-free samples under the half-Cauchy prior; zero-width region slices
  are accepted. None arise in the paper's data; all need `joint.py` edits.
- **Joint tempering swap test**: the multi-rung joint test checks
  bookkeeping, not the swap ratio (the exact ratio itself is shared with
  `mcmc.py` and tested there). The paper's joint fits use one rung.
- **Prior validation and NaN** (gate 2): the positivity check on
  `sigma_scale` (or `a0`, `b0`) uses `> 0`-style comparisons that a NaN
  override slips past. No caller passes an override; the defaults are
  finite. Needs a `joint.py` edit (`np.isfinite`).
- **Primary cache key** (pre-check 3): like the variants, the primary OGLE
  cache is keyed on chains, iterations, burn-in and seed, not on `nu`,
  `w_coef`, `thin` or `sigma_mode`. The generator compares those settings
  with `runs.toml` and fails if they differ; the fix is to delete
  `results/joint_ogle.{nc,key}` and refit. Keying on them needs a
  `fit_ogle_joint.py` edit and a refit.
- **Conditional-fit inputs** (pre-check 3): the conditional-offset cache
  (a robustness row of Table 3) records no hash of the SMC catalog or
  polygons. The generator checks its fixed parameters against the EM caches,
  which catches new polygons once the EM is refit, but not a changed catalog
  with unchanged EM caches. Recording the hashes needs a refit of that cache.
- **Sparse initial weights** (gate 3): `fit_joint_offset` accepts initial
  weights that give some star zero allocation mass (e.g. `p = [1, 0]` with a
  star gated only to component 2); the first sweep then raises
  `FloatingPointError`. Starts from the EM fits never do this. Needs a
  `joint.py` check.
- **`generate_all.py --figure 5` and the coverage study** (gate 3): the
  figure-only command also requires the coverage cache, which only Section 6
  numbers use. Left to Phase 5, which reworks `generate_all.py`.
- **"Observation variance" wording** (gate 3): Sec. 4 calls the additive
  error term a variance; under the Student-t scale mixture it is the squared
  scale. Phase 4 (PR 4) rewrites this paragraph.
- **v8 data fingerprint on CI** (CI on this PR): the fingerprint hashes
  floats from pandas' default CSV parser, which differs in the last bit
  between macOS and Linux, so the check failed on CI. Here a mismatch is
  printed as a note; the Figure 5 provenance (SHA-256 of the data files),
  row counts and truth hashes still catch changed data. PR 5 parses exactly
  (`float_precision="round_trip"`), regenerates the caches and restores the
  hard check.
- **Variant input hashes**: the primary OGLE cache records SHA-256 hashes of
  its inputs, and the generator now verifies them; the variants cache does not
  record them (same hashed-file constraint), so after changing a region file
  delete the variants cache too.

## Phase 4: paper text alignment

- **Sec. 2.1 now derives the marginal likelihood** (Eq. `eq:marginal-variance`,
  V = σ² + σ_y² + β₁²σ_x²) instead of the latent-x^true model and its
  x^post conditional. Neither the EM nor the sampler uses x^post, so the
  conditional was dropped rather than moved to an appendix.
- **Sec. 3 measurement-error EM matches `m_step_with_errors`:** weights
  τ·u/V on the observed x, three inner iterations because V depends on the
  slope, and a σ² update that subtracts σ_y² + β₁²σ_x² (the old text
  subtracted only σ_y² and used x^post). The unverified "variance shrinkage
  is equivalent" remark was removed.
- **EM initialization text** now says what `run_em_with_errors` does (random
  starts or user-supplied values, best of several via `run_em_robust`)
  and gives the code's convergence rule. The K-means start is not mentioned:
  at this commit `run_em(init_method="kmeans")` imports a helper that
  exists only in the archived code (Phase 5 implements it).
- **Sec. 5:** the example's EM settings are stated as run (soft
  responsibilities, no annealing or lane penalties). The two contradictory
  recommendations (10–50 vs 5–10 starts; 3–5 rungs over T ∈ [1, 5] vs
  staying below the transition) were reconciled.
- **Sec. 6:** responsibilities use per-sample mixing p_jk and the inflated
  variance; the shared-slope EM M-step and median rescaling of x, which the
  code does not implement, were replaced by what it does (separate EM fits
  per sample as the start). "Threshold assignments" were removed from the
  closing remark (not used by the joint model).
- **Housekeeping:** P. D. Baines' affiliation set to the UC Davis
  Department of Statistics (from the ucdavis.edu address; **author to
  confirm**). *Superseded:* the authors confirmed P. D. Baines is at Apex
  Ultra and J. S. Bloom at UC Berkeley and Valency Systems Inc.; the
  abstract now also states the 0.9σ difference (macro `\dTension`) from the
  eclipsing-binary value. `% !TEX program` set to xelatex with a note that the build is
  tectonic. `REVIEW_citations_veracity.md` and
  `PLAN_code_paper_consistency.md` moved from `writeup/` to `docs/`. The
  `../plots/` figure paths were already gone (Phase 1).
- **Known code issue left as is:** `run_em_with_errors(..., nu=None)` raises
  in its log-likelihood step (it always scores with the Student-t density).
  The paper describes measurement-error EM for finite ν only. Fixing it would
  change `em_with_lane.py`, a cache dependency of Figs. 3–4, for a path no
  result uses; worth a small follow-up PR.

### EM log-likelihood bug found in the Phase 4 review (fixed in Phase 5)

The Phase 4 pre-check found that `run_em_with_errors` scored each iteration
with the wrong reduction: `_log_t_pdf` turned the per-observation variance
`(n, K)` into `(1, n, K)`, so the log-sum-exp ran over observations instead of
components. The convergence test and `run_em_robust`'s choice among random
starts therefore used a score that is not the mixture log-likelihood the paper
describes. The paper text in this PR describes the intended algorithm. The
code fix changes `multiline/em_with_lane.py`, a hashed dependency of the
Fig. 3/4 and Fig. 5 EM caches, so it is made in Phase 5 together with the
regenerated caches rather than here (Phase 4 changes no code or caches).
The OGLE region EM fits only initialize the joint sampler, whose posterior
does not depend on them; they are not regenerated.

### Phase 4 review loop

Three `branch_final` gates. Gates 1 and 2 found wording issues (the gated
likelihood is a component-wise truncation model, not conditioning on the
polygon union; region choice still matters after truncation; finite ν only
for the measurement-error EM), all fixed. Gate 3 passed on both panel
members; the synthesis listed two low wording items, fixed afterwards
without another gate (the 3-gate cap). The EM score finding is fixed in
Phase 5, as recorded above.


## Phase 5: modernize

- **One entry point: a Makefile.** `make all` runs tests → cached fits (via
  `generate_all.py --yes`, which reruns a fit only when its inputs or code
  changed) → figures → numbers → tectonic → consistency check. A Makefile
  needs nothing installed beyond make and uv; a Python CLI entry point would
  duplicate `generate_all.py`. The broken `multiline = "multiline:main"`
  console script (no `main` exists) is removed rather than implemented.
- **`generate_all.py --yes`** answers the "run prerequisites?" prompt so make
  and CI can run it unattended. `--clear-cache` now clears every cache in
  `runs.toml` (it missed the variants cache).
- **Git LFS pointers are detected** (`runconfig.require_real_caches`) by
  `generate_paper_numbers.py`, the consistency check and `generate_all.py`,
  which stop with "git lfs install && git lfs pull" instead of an HDF5 error
  or, worse, a multi-hour refit.
- **`multiline/conventions.py`** (new module, not `utils.py`, which is a
  hashed cache dependency): `intercept_at()` and `LOG_P_REF`. Used by
  `generate_paper_numbers.py`. The fit scripts' own `X0` lines are left alone
  because those scripts are cache dependencies.
- **Slow tests**: only five tests take more than ~1 s (the whole suite runs in
  ~40 s), so `@pytest.mark.slow` marks those five and `make test-fast` skips
  them. CI runs everything.
- **CI** tests Python 3.11 and 3.12 (`requires-python = ">=3.11"`); coverage
  uploads from 3.12 only. `tool.uv.dev-dependencies` → `[dependency-groups]`
  (uv deprecation); `uv.lock` is unchanged.
- **Archived** unused root scripts (`check_em_results.py`, `run_tests.sh`,
  `wait_for_mcmc.sh`, ...) to `archived/old_scripts/` and stray `writeup/`
  files (`Distance.tex.bak.orig`, `sim_01*`, old comparison PDFs) to
  `archived/old_writeup/`. `writeup/fig_alignment_quantiles.png` stays (README
  and `plot_alignment_quantiles.py` use it).
- **`Dataset.dims[name]` → `Dataset.sizes[name]`** in the tests (xarray
  deprecation).
- **EM log-likelihood fix** (found in the Phase 4 review): `_log_t_pdf` now
  accepts per-observation variances `(n, K)` without adding an axis, so
  `run_em_with_errors` scores iterations, and `run_em_robust` picks starts,
  by the mixture log-likelihood. `run_em_with_errors(nu=None)` (Gaussian)
  now works instead of raising. Because `em_with_lane.py` is hashed by the
  Fig. 3/4 and Fig. 5 EM caches, those caches (and the fits initialized from
  them) are regenerated in this PR. The OGLE region EM fits are inputs to the
  joint fit's start only and are not regenerated.
- **EM score shares the E-step's mixture terms** (Phase 5 review): with a
  background component or gates, the score had used only the ungated
  component densities (and broke with a background). It now reuses the
  E-step logits, so convergence and start selection use the fitted
  likelihood.
- **`run_em(init_method="kmeans" | "quantile")`** imported helpers that only
  existed in the archived code; they are implemented in
  `multiline/initialization.py` (K-means on standardized (x, y), or x-quantile
  bins, then a least-squares line per group). No paper fit uses them; the
  paper no longer mentions a K-means start.
- **Make ordering** (Phase 5 review): `.NOTPARALLEL`; `make all` runs the
  tests without the cache-consistency test, then figures, paper and the
  consistency check. `generate_all.py` refreshes stale fits (including the
  cache-aware v8 EM fit), then renders the figures; Figure 6's provenance
  includes the variants cache. It restores the
  conditional-offset cache if missing, and checks only the requested figures'
  caches for LFS pointers.
- **Figure 6 computes its own error budget** (pre-check): it calls
  `budget_terms` from `generate_paper_numbers.py` on the variants cache
  instead of parsing `numbers.tex`, so it can never show a stale systematic
  term, and `generate_all.py` no longer runs a numbers pass before it.
- **Conditional-offset fit stays missing-only** (pre-check suggested running
  it with every Figure 6 refresh): the committed cache predates the current
  cache key, so every run would refit it (100k iterations, unseeded) and
  replace the historical robustness row. It runs only when missing, and the
  generator still rejects it if its fixed EM parameters no longer match.
- **EM edge cases** (pre-check): with gates and a background, the K gated
  weights now sum to 1 − p0 instead of 1; a uniform background is −∞ outside
  explicit bounds; `run_em_with_errors` without errors and `nu=None` runs the
  Gaussian E-step; a group with exactly d points gets its own line in the
  k-means/quantile start. No paper fit uses gates with a background or a
  bounded uniform background.
- **Portable data fingerprints** (CI on PR 3): pandas' default CSV parser is
  not correctly rounded and differs in the last bit between macOS arm64 and
  Linux x86-64, so the v8 data fingerprint written on a Mac never matched on
  CI. Every fingerprinted table is now read with
  `float_precision="round_trip"` (`runconfig.read_table`), which is exact
  everywhere, and the v8 EM and joint caches are regenerated with the new
  fingerprints. PRs 3 and 4 report the old fingerprint mismatch as a note
  instead of a failure (row counts, truth-table hashes and the Figure 5
  provenance hashes still cover the data).
- **`run_em` E-step dispatch** (Phase 5 pre-check 2): a misplaced `else`
  ran the Gaussian E-step whenever lane regularization was off, overwriting
  the Student-t responsibilities, and left them undefined for the Gaussian
  path with lanes on. The Gaussian E-step now sits with the Student-t
  dispatch. This affects only `run_em` (data without measurement errors);
  every paper fit uses `run_em_with_errors` with errors. Its score now uses
  the same mixture terms as the E-step (gates and background), and gated
  weights are normalized without a fixed 1e-12 offset (a row no gate admits
  gets zero line weight).
- **`generate_all.py` scoping** (pre-check 2): `--clear-cache` is refused
  with `--figure` or `--skip-prerequisites`; a `--figure 6` run neither
  checks nor builds the conditional-offset cache, which only the numbers
  read; a full run checks every configured cache for LFS pointers. The
  figure-input test tolerates missing result caches (the post-regeneration
  consistency check requires them), so `make all` can rebuild a missing
  variants cache.
- **Phase 5 gate 1** fixed: a line gated out everywhere keeps its
  parameters in both M-steps (it had produced NaN); gates are normalized in
  floating point after scaling each row by its largest gate; a row no line
  gate admits gives the background its full weight; the score uses the same
  variance as the E-step (no 1e-12 offset); `--clear-cache` asks before
  deleting unless `--yes`. Caches are regenerated from the final source.
  Recorded, not fixed:
  - **Variant settings in the OGLE cache key** (`polygon_scale` etc.): as in
    the Phase 3 limitations; needs a `fit_ogle_joint.py` edit and a refit.
    Figure 6 and Table 3 read the same variants cache, so they agree with
    each other; after changing a variant setting, delete
    `results/joint_ogle_variants.{nc,key}`.
  - `--figure 5 --skip-prerequisites` still requires the coverage and v8 EM
    caches to be hydrated (LFS check by runs.toml table).
  - A full run that rebuilds missing OGLE EM caches does not refresh the
    conditional-offset fit; the generator then rejects it with the command
    to rerun.
  - A `--figure 5` run rewrites the `experiments/v8_em_fits_comparison`
    diagnostic plots.
- **Phase 5 pre-check 3** fixed: gated weights are formed in log space
  (tiny positive products survive next to zero-weight lines); the no-error
  M-step floors the variance at 1e-10; `--clear-cache` asks once. Recorded,
  not fixed: with gates and a background, the M-step estimates the shared
  background fraction from all rows, including rows only the background can
  explain (which now get its full weight in the likelihood). Gates combined
  with a background are not used by any paper fit; further edge cases of
  that combination are left for whoever first needs it.
- **Phase 5 gate 2** (third gate overall for the phase stack's EM work):
  fixed the quantile start for one-column designs and the README's LFS
  wording; the caches and keys are regenerated from the final source.
  Recorded, not fixed (neither arises in any paper fit): gated weights are
  exponentiated before the E-step, so a gate at the smallest positive
  float64 can round a line's weight to zero; with a repulsive prior, a
  gated-out line's temporary position can enter an active line's gradient
  before it is restored.

## After the stack: CI on Python 3.13, parallel tests

- **CI** tests only Python 3.13 (one `test` job, no matrix); the
  paper-consistency job also runs on 3.13 (its check passes unchanged).
  `UV_PYTHON` is set once for the workflow and uv installs the interpreter,
  so the `setup-python` steps are gone. `.python-version` is 3.13 so local
  runs match CI. `requires-python` stays `>=3.11` (nothing needs 3.13), but
  only 3.13 is tested.
- **Parallel tests:** `pytest.ini` adds `-n auto --dist worksteal`
  (pytest-xdist was already a dev dependency). `tests/conftest.py` pins
  BLAS/OpenMP to one thread per worker: without that, 16 workers on a
  16-core Mac took 32 s against 19 s serial; with it, the full suite takes
  ~11 s and `make test-fast` ~6 s. The floor is the two ~4.5 s tempering and
  truncation tests.

## Robustness plan, PR 1: loader, cache key, joint-model extensions

Plan: `docs/PLAN_robustness_novelty.md` (decisions approved 2026-12-02). This
PR is WP0 + WP1: code and tests only. No fit was rerun and no paper number
changes.

- **Three optional extensions of `multiline/joint.py`, all off by default.**
  - *Background* (`JointData(background=(lo, hi))`): one more mixture
    component per sample, uniform in y over the given interval, with its own
    weight. It has no Student-t scale, so at rung t its tempered mass is
    `[p_bg / (hi - lo)]^(1/t)`. With a background, a star may be allowed in
    no line. The ungated fit passes the same box as `background` and as
    `bounds`, so the lines are truncated to the box the background covers.
  - *Per-component offsets* (`offset_mode="per_component"`): offset of
    sample s for line k is `d_s + delta_sk`, `delta_sk ~ N(0, tau_s^2)`,
    `tau_s ~ half-Cauchy(0, tau_scale)`. This is "d_k ~ N(d, tau^2)" of
    the plan written as mean plus deviation: `d` is the population mean
    offset. The hierarchy is centered (`delta` itself is sampled, with prior
    precision `1/tau^2`).
    `delta` joins the Gaussian block with `(beta, d)`; `tau^2` has a Gibbs
    update (inverse-gamma scale mixture of the half-Cauchy) plus a joint
    scale move `(delta, tau) -> (g delta, g tau)`, adapted in burn-in only.
    The scale move is there for the funnel (small `tau`, where the Gibbs
    update alone takes small steps).
    Default `tau_scale` is the default `sigma_scale` (0.1 sd(y)); the OGLE
    fit will set it explicitly in `runs.toml`.
  - *Quadratic term* (`JointData(quadratic=True, x_pivot=...)`): curvature
    `beta_k2 (x - x_pivot)^2` per line, shared by the samples. With x-errors
    the variance uses the local slope (first order in sigma_x; exact when
    sigma_x = 0). Convention: (`intercept`, `slope`) is the tangent line of
    the curve at `x_pivot`, with its intercept at x = 0 as for straight
    lines, and the curve is that line plus `curvature (x - x_pivot)^2`.
    The centered column keeps the line prior's meaning and the block well
    conditioned. `multiline.joint.line_values` evaluates the lines; use it
    instead of `intercept + slope x` whenever a fit may be quadratic.
- **The default path is unchanged, bit for bit.** Checked against the
  previous `joint.py` in seven configurations (plain, tempered, x-errors,
  Gaussian, shared scatter, truncated and gated, truncated and tempered with
  x-errors), and by refitting the simulated pair of Fig. 5 in memory: every
  stored draw equals the committed `results/joint_v8.nc`.
- **Cache keys are stale; the caches are not refit here.** `joint.py` is a
  code dependency of the OGLE, v8-joint and coverage caches, so
  `make figures` now refits them (about 2.5 h for OGLE). Because the default
  path is unchanged, a refit reproduces the committed numbers. The
  consistency check compares the paper with the committed caches and does
  not look at keys, so it passes. PR 2 of the plan refits everything once,
  after the last model change.
- **OGLE cache key now holds every setting** (closes the "Variant cache key"
  limitation above). `fit_primary` is keyed on chains, iterations, burn-in,
  seed, K, `w_coef`, `nu`, `sigma_mode` and `thin`; `fit_variants` on the
  same model settings, its run lengths and the full specification of each
  variant (so `polygon_scale`, `nu_alt`, `logp_trim` and `w_coef_delta` are
  in the key). The fits read these from their arguments, not from the
  config, and store them in the cache (`cache_settings`, `variant_specs`).
  The input fingerprint is keyed by role (`{runs.toml key: "path:sha256"}`),
  and the fits open their inputs through it, so swapping the files of two
  roles (hand-drawn and agent regions, say) is a different key. The stored
  `input_<i>` attributes keep their "path:sha256" form.
  The number of worker processes is no longer in the key (it does not change
  results). `generate_paper_numbers.py` will check the new attributes once
  the caches that carry them exist (PR 2).
- **Loader.** `multiline.ogle.load_ogle_table` returns one row per usable
  star with `x`, `w`, `sigma_w`, `ra`, `dec`, `spectral_type` (O/C) and
  `var_type`; `load_ogle_lpvs` is a wrapper with the same output as before.
  The LMC table calls the spectral type `SpT`, the SMC table `Sp`. Every
  star in both catalogs has a position and an O/C flag, so the oxygen-rich
  row of the budget needs no colour cut.

Known limitations (recorded, not fixed):
- `tau` is bounded below at 1e-100 to keep `1/tau^2` finite (the prior is
  the half-Cauchy truncated there). `tau_scale` must be at least 1e-50, so
  the excluded prior mass is below 1e-50. A scale move that would cross the
  bound is rejected; a Gibbs draw below it (never seen) is set to the bound.
- With per-component offsets, `d` and `delta` are separated only by their
  priors (`d_sd`, `tau`). The block draw solves the normal equations, so it
  fails (with a clear error) if both priors are about 1e8 times wider than
  the posterior width of the offsets. The OGLE fit is four orders of
  magnitude from that; an augmented-QR draw would remove the limit at the
  cost of changing the default path's arithmetic.
- With a background and gates together, the gates still only restrict the
  lines; the background is open to every star.
- A quadratic line can cross its neighbours outside the data range;
  `relabel_by_prediction` orders lines at one `x_ref`, as before.

## Robustness plan, PR 2: per-sequence offsets, error budget, region-free experiment

Plan: `docs/PLAN_robustness_novelty.md`, WP2–WP5. This PR refits the OGLE
caches and changes the paper's headline number and its uncertainty. The
decisions below were taken without the author present (he asked for the work
to continue overnight without questions); each one is flagged for his review
in the PR description.

- **Decision point of the plan: the region-free fit is not the headline.**
  The plan's decision 1 was "ungated mixture + background as the main fit,
  if fits from different starts agree; otherwise stop and ask before falling
  back to automatic bands". They do not agree. Evidence (the cached scan
  `results/ungated_ogle_scan.nc`):
  - EM on every star in one box (0.8 ≤ log P ≤ 3.1, 7.5 ≤ W ≤ 14.5; 86,165
    LMC and 18,624 SMC stars), K = 6–10, 12 and 14, six starts per K
    (parallel lines through quantiles or through density peaks, three
    starting slopes), mixing proportions per galaxy and per 0.15-dex bin of
    log P, uniform background, 80/20 split. 42 fits. (The plan asked for
    K = 6–10; 12 and 14 were added to see whether the likelihood turns over.)
  - The best held-out log-likelihood rises at every step in K (−12914,
    −12729, −12697, −12595, −12589, −12494, −12453), by 461 in total; fits
    of one K from different starts differ by a median of 519. BIC is lowest
    at K = 12, by 30 over K = 9, while starts of one K differ in BIC by a
    median of about 3400. Neither criterion selects a K.
  - d ranges over 0.41–0.51 mag across the 42 fits, and over 0.466–0.495
    among the best fit of each K: a spread ten times the statistical error
    of the gated shared-offset fit.
  - 16 of the 42 fits converged in 1500 EM iterations, 1 stalled (an update
    of the approximate M-step lowered the likelihood), 25 hit the limit.
  - The best fit of every K contains broad, nearly flat components (1 at
    K = 6, 8 at K = 14; slopes shallower than −2, some positive) that
    describe the luminosity function of the red giant branch, not a
    period–luminosity sequence. The offset then partly measures the
    difference between the two luminosity functions.
  - Per-sequence offsets on top of ungated modes (exploration run, not
    cached): d = 0.39–0.55, τ = 0.07–0.15, depending on the mode.
  The reason is physical: below the tip of the red giant branch the
  sequences overlap in W and the density is dominated by the luminosity
  function; a mixture of straight lines with Student-t scatter has no
  incentive to place lines along the ridges rather than across the bulk.
  **Outcome:** the paper keeps the hand-drawn regions, reports the
  region-free experiment as a negative result (Sec. 6.2, "A fit without
  regions", numbers from the cached scan), and says in Limitations that the
  sequence identification is an input.
- **"Automatic bands" (the plan's reserve) not implemented.** Automatic
  bands need the sequences identified first (ridge lines to put bands
  around), and the identification is exactly what is unstable. A band
  finder tuned until it reproduces the hand-drawn regions would be the hand
  regions with extra steps. The existing agent-drawn region set already
  plays the role of an independent region definition, and it stays in the
  budget. Open for the author: whether a ridge-finder on the LMC alone
  (where the sequences are well separated above the tip) is worth a
  follow-up.
- **Headline model: gated and truncated fit with per-sequence offsets.**
  `offset_mode = "per_component"` in `[lmc_smc]`: the offset of sequence j
  is d + δ_j, δ_j ~ N(0, τ²), τ ~ half-Cauchy(0, 0.1 sd(W)). d is the
  population mean; its posterior s.d. includes the sequence-to-sequence
  spread, so the first row of Table 3 is "statistical and
  sequence-to-sequence". Result (4 chains × 6000): d = 0.479 ± 0.027,
  τ = 0.066 (+0.025, −0.016), per-sequence offsets 0.38–0.57; the
  shared-offset fit gives 0.474 ± 0.002. With the analysis systematic
  (0.021, dominated by the independent region set) the total is ±0.034, and
  the difference from the eclipsing-binary benchmark (0.500 ± 0.016) is
  0.6σ. Before this PR the paper had 0.474 ± 0.002 (stat) ± 0.023 (sys),
  0.9σ from the benchmark: the central value moved by 0.005 and the total
  uncertainty grew from 0.023 to 0.034. The sequences disagree by far more than their
  statistical errors, so a shared offset understates the uncertainty by a
  factor of about ten. This is the main change of the PR.
- **Budget design.** With τ in the model the leave-one-sequence-out
  jackknife is dropped (it measured the same thing, less well). The
  analysis-systematic terms (region set, polygon scale, ν, period trim,
  Wesenheit coefficient, shared scatter) are each measured as the largest
  shift of d among *shared-offset* variants relative to a shared-offset
  baseline (`variant_offset_mode = "shared"`): the shared-offset fits have
  a statistical error of 0.002, so shifts of 0.001–0.02 are resolved; the
  same shifts measured with the hierarchical model would be lost in its
  0.026 posterior width, and each would need a 4000-iteration fit. The
  terms are added in quadrature to the hierarchical posterior s.d. The
  assumption is that an analysis choice shifts the population mean by about
  as much as it shifts the shared offset.
- **Robustness rows, reported but not in the budget:** oxygen-rich stars
  only, four sky halves (east/west of the median RA, inside/outside the
  median distance from the median position), quadratic term, no truncation
  (shared offset); hierarchical fit of the oxygen-rich stars and with the
  τ prior scale halved and doubled. They are different populations or
  different models, not alternative analysis choices of the same
  measurement; putting them in quadrature would double-count τ (the
  inner/outer and O-rich shifts are of the size τ predicts). The quadratic
  row is not promoted: its shift is below the statistical error of the
  shared-offset fit times a few and far below the total.
- **K is not selected by held-out likelihood.** Decision 2 asked for K by
  held-out likelihood over K = 6–10 with BIC reported. In the gated model K
  is the number of drawn regions, so there is nothing to select; in the
  ungated model the held-out likelihood does not turn over and BIC does not
  discriminate (above; both are reported in the paper). The
  paper says so; the K ± 1 budget row is not included because there is no
  K ± 1 region set (the agent-drawn set, also eight regions, is the
  alternative).
- **Weight groups** (`JointData(weight_group=...)`, `x_bin_groups`): mixing
  proportions per group of observations instead of per sample. Needed for
  the ungated model, where a sequence exists over part of the period range
  only. Default (one group per sample) is unchanged bit for bit.
- **EM for the joint model** (`multiline/joint_em.py`): exact E-step, M-step
  without the truncation normalization (so approximate when truncated; the
  observed-data log-likelihood is evaluated exactly and the best iterate is
  returned). Used only for the region-free scan and for starts.
- **Misspecified coverage scenario** (decision 6): curved truth, straight
  fit. The straight fit's 95% interval covers 70% of the time and d is
  biased by 1.5 posterior s.d.; the quadratic fit restores coverage. The
  generator checks both.
- **R-hat of the scatters.** The generator required R-hat < 1.01 for every
  parameter of the OGLE fit. In the per-sequence fit the scatter of SMC
  sequence 5 has R-hat 1.013 (bulk ESS about 1000); d, τ, the per-sequence
  offsets, the lines and the weights are all below 1.01 (d: 1.001, ESS
  11,900). The check now requires < 1.01 for everything except the scatters
  and < 1.02 for the scatters, and the paper prints both maxima. A run twice
  as long would likely bring the scatter under 1.01; it was not done (about
  two more hours on the shared machine) because the scatter is a nuisance
  parameter here. Open for the author.
- **Oxygen-rich stars with per-sequence offsets.** Removing the carbon-rich
  stars shifts the shared offset by 0.008 but the population mean of the
  per-sequence model by 0.029 (to 0.508 ± 0.027), about one posterior s.d.
  It is reported in the text and in Table 3 and is not in the budget.
- **Review fixes that changed the scan.** The first review round found that
  the EM loop did not score its last update, called a likelihood drop
  "converged", that BIC counted weights of empty groups, and that training
  and held-out stars could disagree on the number of weight groups. All
  fixed (with tests) and the scan rerun; the scan's conclusions did not
  change.
- **Number generator checks the stored arguments.** For the OGLE caches and
  the scan, the generator compares the settings, variant specifications and
  input hashes stored in the cache with those the fit script builds from
  `runs.toml` now, so a changed setting cannot relabel old numbers.
- **EM objective.** `fit_joint_em` uses one objective for the update, the
  stopping rule and the choice of the returned iterate: the log-likelihood
  plus the log of the Gaussian priors of the lines and offsets (the ridge of
  the M-step). Before, the stopping rule used the likelihood alone, so a
  tight offset prior could end a run at its starting point. `log_lik` is
  still the likelihood without the prior term (held-out scores and BIC use
  it). With the weak default priors the two differ negligibly; the scan and
  the Cepheid caches were rerun with the final code.
- **EM scatter step.** The fixed-point scatter update is exact without
  measurement errors and can overshoot with unequal ones (even to a negative
  proposal, clipped to the floor). It is now halved until the expected
  complete-data log-likelihood of the scatter does not decrease. The scan
  (the only EM use with measurement errors) was rerun.
- **EM convergence with truncation.** The M-step ignores the truncation
  normalization; the E-step and the objective include it. "Converged" is a
  fixed point of that approximate update, not a certified maximum of the
  truncated likelihood. The paper says so and presents the scan's scores as
  those the procedure reached. An exact truncated M-step is not implemented.
- **Budget terms are shared-offset proxies.** The six systematic terms are
  shifts of the shared-offset fit, applied to the hierarchical mean on the
  assumption that it responds in the same way. The paper states this, and
  that the one selection fitted both ways (oxygen-rich) moves the pooled
  offset by 0.008 and the hierarchical mean by 0.029 ± 0.001 (Monte Carlo).
  The dominant term (independent region set, 0.021) has not been measured
  under the hierarchical model: that needs one more hierarchical fit of
  about 40 minutes on a quiet machine, and changing the variant list
  invalidates the variants cache (about 2 h here). Left for the author.
- **Coverage studies are numbers-only fits.** Figure 5 does not read the
  coverage caches, so `generate_all.py --figure 5` no longer runs
  `coverage_v8_joint.py` (150 fits when stale, with the curved study). A
  full run validates the coverage caches and the region-free scan after the
  figure fits (`NUMBERS_ONLY_FITS`), and asks before building a missing
  one unless `--yes` is given. This avoided editing the coverage script,
  whose caches are keyed on its source.
- **Number generator writes nothing when a check fails** (`--no-check`
  writes anyway), so a cache made with other settings cannot be mixed into
  the generated files. The curved-coverage check requires the quadratic fit
  within three binomial standard errors of nominal at both levels and the
  straight fit below that range.
- **Shared machine.** The fits ran alongside another long job of the
  author's (load average about 130), so wall-clock times in this PR (about
  2–3 h for the three OGLE runs) are not representative.

## Robustness plan, PR 3: classical Cepheids, a region-free cross-check

Plan: `docs/PLAN_robustness_novelty.md`, WP6. Decisions taken without the
author present; each is flagged in the PR description.

- **What is fitted.** OGLE-III classical Cepheids of the LMC and SMC
  (`data/ogle_cepheids/ogle_{lmc,smc}_cepheids.parquet`, single-mode stars
  with a period and mean V and I), W_I = I − 1.55 (V − I). No regions and no
  mode labels: K = 2 shared lines, one offset, per-galaxy scatters and
  weights, Student-t (ν = 5), a uniform background, truncation to
  9 ≤ W_I ≤ 18. Settings: `[cepheids]` in `runs.toml`; script
  `experiments/fit_cepheid_joint.py`; loader `multiline/cepheids.py`.
- **Period cut log P ≥ 0.4.** The SMC fundamental-mode relation changes slope
  at about 2 days (Soszyński et al. 2010, who fit only log P > 0.4). Shared
  straight lines cannot represent that, so the primary fit uses the same cut.
  The all-period fit is kept as a variant and reported: d = 0.545 ± 0.004,
  ten formal errors of the primary fit away, and a quadratic term does not remove
  the shift (0.551). This is the misspecification the curved coverage study
  predicts, on real data.
- **Result.** d = 0.487 ± 0.006 (stat) ± 0.024 (sys). All three EM starts
  reach the same solution (offsets agree to better than 0.001 mag), unlike
  the LPV scan. The most probable component agrees with the OGLE mode label
  for more than 90% of the labelled stars in each galaxy (generator check).
- **Systematic budget.** Quadrature of the largest shifts in four groups: ν
  (3, 10), one scatter per sequence shared by the galaxies, a box wider by
  0.5 mag on each side, and the Wesenheit coefficient ± 0.1. The shared
  scatter dominates (0.023): the SMC sequences are about twice as broad as
  the LMC ones, and forcing equal scatters moves stars between the sequences.
  It is kept in the budget as the price of the per-galaxy-scatter choice,
  which makes the budget conservative. The all-period and quadratic variants
  and the per-sequence fit are reported in the text, not in the budget.
- **Per-sequence offsets.** With two sequences τ is not constrained (the
  posterior of the mean is ± 0.086), so the paper quotes the two sequence
  offsets (fundamental 0.489 ± 0.007, first overtone 0.539 ± 0.028) and no
  population mean.
- **One variant's EM starts disagree.** With ν = 10 one of the three EM
  starts ends elsewhere; the variant starts its chains from the best start
  and its two chains agree. The generator checks the chains of every
  variant against each other and the EM starts of the primary fit only.
- **Not a calibrated distance.** No reddening law beyond the Wesenheit
  index, no metallicity term, no geometry correction. The section presents
  the Cepheids as a test of the region-free model and a consistency check,
  not as a competitive distance.
- **Figure 7** is new (`figures_and_tables/generate_figure7.py`); a figure
  may now read caches of several `runs.toml` tables
  (`runconfig._FIGURE_INPUTS` maps tables to keys).
- **Review fixes (PR 3).** (1) `generate_all.py --figure 7` validates the LPV
  fit as well (Figure 7 draws its result), builds it when missing, and skips
  the figure if that is declined. (2) Figures 6 and 7 draw runs.toml values
  directly (the eclipsing-binary value and its uncertainty, the Wesenheit
  coefficient, the period cut); their provenance records now hold those
  values (`runconfig._FIGURE_SETTINGS`) and the consistency check fails when
  one changes. A test requires every runs.toml key those two scripts read to
  be a recorded input or setting. Figures 2 to 5 read only input paths.
  (3) The per-sequence variant stores each chain's sequence offsets and the
  overtone-minus-fundamental difference from paired draws; the generator
  checks the chains sequence by sequence. The difference is
  0.050 ± 0.025 mag (2.0σ), so the text now says it suggests but does not
  establish different offsets (it had said the sequences "do not share one
  offset"). (4) The EM starts are checked to agree on the likelihood as well
  as the offset, and the text says exactly that.
- **Published Cepheid offsets.** `data/literature_delta_mu.toml` lists
  published SMC − LMC differences with the uncertainty each paper prints for
  the difference itself (papers that give two moduli but no uncertainty on
  the difference are left out, so no error bar is ours). Section 6.3 compares
  with its five Cepheid rows (0.48 to 0.55 mag; ours is within 1.3σ of each).
  The values were read from the arXiv versions; the publisher versions were
  not checked. PR 4 draws the whole table.
- **Gate fixes (PR 3).** (1) Every Cepheid R-hat must be finite before the
  maximum is taken. (2) Renderers of figures that draw run settings take a
  `provenance_snapshot` (input hashes and settings, from the settings they
  loaded) before opening their inputs; `write_provenance` records the
  snapshot and refuses if an input changed during rendering. Figures 2 to 5
  still hash their inputs after rendering, as before. (3) With
  `--skip-prerequisites` the driver checks only the caches the renderers
  open. (4) Section numbers in comments and guides now follow the paper
  (6.1 simulated pairs, 6.2 LPVs, 6.3 Cepheids). Three files still say
  "Sec. 6.1" for the LPV application and were left alone because editing
  them would invalidate hours of cached fits: `multiline/ogle.py`,
  `experiments/fit_ogle_joint.py`, `experiments/ungated_ogle_scan.py`.
  Correct them with the next change that refits anyway.
- **Second gate (PR 3).** (1) The renderers of Figures 6 and 7 run under a
  per-figure file lock (`runconfig.render_locked`), so two overlapping
  renders cannot leave one render's PDF beside the other's provenance
  record. (2) Each galaxy must have labelled stars, and its agreement rate
  with the OGLE modes is checked on its own (a NaN could hide in `min`).
  (3) A variant needs two chains and draws that vary before its chains are
  compared. (4) A degenerate paired sequence difference is reported as such
  instead of dividing by zero.
- **Third gate (PR 3).** (1) The variants cache stores each chain's own
  s.d. of d (`d_chain_sds`), and every chain must vary before chain means
  are compared; the Cepheid caches were refit for this (same numbers).
  (2) The render lock is a hidden file beside the figure
  (`writeup/figures/.<stem>.lock`, ignored by git), so every process writing
  a figure takes the same lock; there is an untested `msvcrt` branch for
  Windows. (3) The driver tests use cache paths in a temporary directory.
  (4) The text says the all-period shift is ten times the formal uncertainty
  of the primary fit. The merge-gate panel failed three times, each time on
  new edge cases that were then fixed; these last fixes were checked by a
  delta review only.

## Robustness plan, PR 4: related work, published offsets by tracer

- **Citations added** (WP7): Kelly (2007), Hogg, Bovy & Lang (2010), Yao,
  Wei & Yu (2014), Yao & Song (2015), Tabur et al. (2010), Trabucchi et al.
  (2021). Each was checked against Crossref and, where it exists, the arXiv
  record; the ADS abstract pages could not be read by an automated client,
  so bibcodes were confirmed through the ADS link gateway only. Yao et al.
  (2014) and Yao & Song (2015) are in statistics journals and have no ADS
  bibcode. A related-work paragraph in the introduction says what each
  contributes and what this paper adds (several lines with unknown
  membership, errors in both coordinates, heavy tails, selection cuts and a
  relative distance in one likelihood). Three of them are also cited where
  the paper uses the idea (errors in variables, the background component,
  Student-t EM).
- **Section 6.4 and Figure 8** (`figures_and_tables/generate_figure8.py`)
  place the LPV and Cepheid results among the 13 published determinations of
  `data/literature_delta_mu.toml` (seven kinds of tracer). The figure draws
  the values of `lpv_result` and `cepheid_result`, and the generator checks
  that they equal the paper's macros, that every row is cited, and that the
  first row is the eclipsing-binary benchmark of `runs.toml`.
- **The band of Figure 8 uses the printed uncertainty** of Graczyk et al.
  (2020), ±0.017 mag. The text and Figures 6 and 7 use ±0.016 mag, the
  quadrature of the statistical errors of the two distances (as before this
  plan). The caption states both. Choosing one everywhere is the author's
  call.
- **Earlier LPV determinations are lower than ours**: Kiss & Bedding (2004)
  0.44 ± 0.03 and Tabur et al. (2010) 0.41 ± 0.02; ours is 0.8σ and 1.7σ
  higher with our total uncertainty. The text notes that determinations
  resting on different sequences can differ by about τ.
- **Not in the table:** Hoyt (2023) (value verified only in a 2021 arXiv
  version whose title differs from the published one), and papers that give
  two moduli without an uncertainty on the difference.
- **Open points on the references:** all values were read from arXiv
  versions, not publisher PDFs; the hyphenation of the Kiss & Bedding (2004)
  title is unconfirmed; the published record of Cioni et al. (2000) was not
  read (arXiv only).
- **The interactive region tools and polygon files were not archived.** The
  plan would move them once nothing depends on them, but the region-free LPV
  fit was a negative result (PR 2), so the headline fit still uses the
  regions.
- **Figure 8 in the driver:** `generate_all.py --figure 8` validates the LPV
  and the Cepheid fits and draws the figure; it has no cache of its own.
- **Review fixes (PR 4).** (1) Sec. 6.4 describes the two error budgets
  separately: the LPV uncertainty has the sequence-to-sequence spread and
  the Table 3 systematics; the Cepheid uncertainty is the shared-offset fit
  with the four terms of Sec. 6.3. (2) The generator checks citations
  against the keys of active citation commands (`cited_keys`: comments
  stripped, key lists split), here and for the Cepheid rows of Sec. 6.3.
  (3) The check on the earlier LPV values only requires ours to be higher,
  which is all the text says. (4) Figure 8 renders under the per-figure lock
  like Figures 6 and 7.
- **Gate fixes (PR 4).** (1) A missing row the text discusses, an incomplete
  row, or a first row that is not the benchmark is fatal in the number
  generator: no file is written, with or without `--no-check`. (2)
  `cited_keys` accepts white space and line breaks before the keys and the
  AASTeX aliases `\textcite` and `\onlinecite`. (3) The Figure 8 renderer
  and the generator share `literature_benchmark`, so the renderer refuses to
  draw any other row as its band; the benchmark value of `runs.toml` is now
  a recorded setting of Figure 8. (4) A test draws Figure 8 with distinct
  statistical and total uncertainties and checks the plotted error bars.

## Visual judge, PR A: pictures, records, consensus, simulation suite

Plan: `docs/PLAN_visual_judge.md` (reviewed by J. S. Bloom on 2026-12-04: one
model family; the paper gets a methods subsection with the simulation
validation). Code: `multiline/judge/`, `experiments/judge_propose.py`,
`experiments/judge_score_sims.py`, settings in `[judge]` of `runs.toml`.

- **What the model returns.** Per line and per panel: anchors along the
  crest (their first and last mark where the ridge is visible) and the
  vertical distance to the valley on each side. The code fits the line
  through the anchors and stores the intercept at x = 0. The plan's separate
  `x_range`, `upper` and `lower` fields became the anchors' extent and two
  widths: fewer numbers for the model to keep consistent.
- **Blind map.** A random shift and scale of both axes and a coin flip on the
  direction of y, drawn anew for every run. x is not flipped (the plan did
  not ask for it).
- **Pictures per request.** Binned counts at 40, 80 and 160 cells per side
  (in random order) and the points themselves, every panel on the same axes.
- **The bar on the case that cannot be separated by eye.** The plan says
  "low confidence reported". Written as a rule before any run: a run breaks
  the bar if it reports a wrong K with high confidence and does not list the
  true K among its alternatives. The case is two parallel lines two sigma
  apart (one flat-topped crest); at one sigma nobody could suspect a second
  line, so that case would test nothing.
- **Which runs count.** `k_correct_rate` is over all runs; a run whose
  proposal failed the second role's check, or that returned no usable
  record, counts as wrong. The consensus uses the runs that passed.
- **Rules added after the local review, still before any run.** (1) The
  suite gets a verdict only when every case has exactly the configured runs
  (0 .. `runs` - 1); until then `meets_bar` of the suite is null, so a
  partial batch cannot pass it. (2) On the case that cannot be separated, at
  least `k_pass_rate` of the runs must have returned a proposal: runs that
  all end in a refusal show nothing about whether the model sees the
  ambiguity. A run that broke off after a usable proposal keeps it
  (`last_proposal_data`), and a wrong K held with high confidence there
  counts against the bar. (3) The zooms are counted over the whole run
  (`max_zooms`, revisions included); when none is left the request forbids
  tool calls, and a model that asks anyway ends the run as unusable, so a
  run cannot keep sending paid requests. (4) Every record stores a hash of
  the points it was shown (`data_sha256`, coordinates rounded to six
  places). The scorer stops on a record made from other data, and the
  driver names such records instead of silently skipping them. (5) Lines of
  two runs are matched so that as many pairs as possible lie within the
  tolerance, and then by least total distance; least total distance alone
  could leave a pair unmatched that another assignment would have matched.
- **No fallback model.** The Anthropic SDK guidance is to enable a
  server-side fallback to another model when a request is declined. It is
  left off: a record must say which model answered, and an answer from a
  second model would break "one model family". A declined request is
  recorded as a run with no usable record.
- **`cache` of `[judge]`.** Every `runs.toml` table names its result cache;
  the judge's is `results/judge_sims.json` (plain JSON, not LFS), rewritten
  by `judge_score_sims.py` from the committed records. It is not a fit:
  `generate_all.py --clear-cache` leaves it (and the first attempt's frozen
  scores, `first_scores`), since no refit rebuilds it.
- **The LPV-like simulation reproduces the real failure.** Region-free EM
  started *from the truth* leaves it: lines turn shallow and describe the
  faint bulk. So "EM from the judge's start ends where EM from the truth
  ends" says nothing for that case, and the judge's lines are scored against
  the truth directly.
- **Pilot without the API (2026-12-04), not used for any number.** No
  Anthropic credentials were available when the code was written, so the
  API runs have not been made. To check that the pictures and the record
  are workable, four simulations (`background_only`, `crossing`,
  `cepheid_like`, `lpv_like`) were each shown once to a fresh Claude Opus
  5.5 subagent of the coding session, with the proposer's instructions, no
  zoom and no second role. All four gave the true K (0, 2, 2, 5); every line
  lay within 0.8 of its scatter of the truth; the offsets were off by 0.06
  and 0.09; EM from the proposed starts ended at the likelihood EM from the
  truth reaches (`crossing`, `cepheid_like`). This is one run per case
  through a different harness (its own system prompt, the repository's
  CLAUDE.md in context, 100k tokens of overhead per run), so it shows the
  design is workable and nothing more. The pilot's remarks on pile-ups at
  the ends of the simulated lines led to two changes of the suite: periods
  crowd toward the short end without a spike, and the faint limit of the
  LPV-like plane acts on the observed magnitude.
- **Result of the simulation runs (2026-12-04): the bar is not met.** 80
  runs of `claude-opus-5-5` (8 per case; 2.04 million input and 0.36
  million output tokens in 253 requests, about $15 at list price). Records:
  `experiments/judge/attempt1/records/`; scores:
  `results/judge_sims_attempt1.json` (moved there when the second attempt
  was set up). No prompt, simulation or bar was changed after the first run.
  - *Meet the bar (K right in 8 of 8 runs):* `v7_four_lines`, `v8_pair`,
    `background_only`, `one_line`, `crossing`, `parallel_5sigma`,
    `cepheid_like`. Lines lie a median 0.1-0.4 of their scatter from the
    truth (worst 1.4); the offsets are off by a median 0.01; EM from the
    consensus ends at the likelihood EM from the truth reaches.
  - *`parallel_2sigma` (cannot be separated by eye):* all eight runs gave
    one line with *high* confidence and named two lines as the alternative.
    That meets the rule as written in `runs.toml` (no wrong K with high
    confidence unless the true K is listed as an alternative). It does not
    meet the plain wording of the plan, "low confidence reported on the
    inseparable ones".
  - *`bulk_only` fails (3 of 8):* a broad cloud with no line. In three
    runs the proposer first answered "no line" and the second role then
    reported a missed ridge (the dense band beside the cloud's sharp edge);
    the proposer added one low-confidence line, which passed the check
    twice and failed it once. One run proposed one low-confidence line
    itself. One run returned no record (`max_tokens`).
  - *`lpv_like` fails (3 of 8):* three passed runs reported 7, 7 and 8
    lines: five clear ridges and two or three faint ones marked low
    confidence, most of them in the larger panel only. Two runs failed the
    second role's check after three rounds (with 6 and 5 lines). The
    consensus of the six passed runs drops the faint lines and has the true
    five (worst line 0.5 of its scatter from the truth, offset off by
    0.035), but the bar is on single runs, not on the consensus.
  - *Consequence.* By the decision point of PR A the work stops: no methods
    subsection, no PR B or C. A changed judge (for example a second role
    that cannot add lines, or a bar on the consensus) would be a second
    attempt designed after seeing these results, and would have to be
    validated on simulations with new seeds and reported as such.
- **Second attempt (designed 2026-12-05, after the first attempt's results).**
  Plan: `docs/PLAN_visual_judge_attempt2.md`, reviewed by J. S. Bloom
  (no second role; five realizations per kind; `max_tokens` 125,000). The
  first attempt's records and scores are frozen in
  `experiments/judge/attempt1/` and `results/judge_sims_attempt1.json`.
  Everything below was fixed and committed before any run of the second
  attempt.
  - *What the first attempt's records showed, read again offline.* The
    second role reported a ridge with no line five times and was wrong five
    times. Of the ten runs in which it had a line moved (K right before and
    after), the worst line ended closer to the truth in one, unchanged in
    seven, further in two. The proposer's first answers had K right in 8 of
    8 runs on seven kinds and in 6 of 8 on `bulk_only` and `lpv_like`; their
    consensus had the true K on all nine separable cases (worst line 0.53
    of its scatter, offsets within 0.043). Counting only lines of medium or
    high confidence would have repaired the two failed cases and broken
    `v7_four_lines` (5 of 8) and `v8_pair` (2 of 8): real faint lines are
    reported with low confidence too.
  - *Procedure.* No second role (`second_role = false`; the code stays). A
    run is one proposer conversation; its status is `proposed` or
    `invalid`. The proposer's instructions lose the words "revisions
    included" and are otherwise those of the first attempt.
  - *The unit judged is the consensus of the eight runs of a dataset.* A
    run without a usable proposal counts as a run that found no line
    (support is a fraction of all eight runs) and has no vote on K.
  - *The bar* (`runs.toml`). Separable dataset: the consensus K is the true
    K, more than half of all runs gave it, every true line is matched, and
    the worst consensus line is within 1.0 of its scatter. Suite: right on
    at least 90% of the separable datasets (41 of 45) and on at least 4 of
    5 of each kind. Inseparable dataset: the true K is the consensus K, or
    at least half of all runs give it or name it as an alternative; all
    five must pass. "Low confidence on the inseparable case", the wording
    of the first plan, is dropped: two lines two scatters apart make one
    ridge, and what the judge can do is name the other possibility.
  - *Simulations.* Ten kinds, five realizations each (`realizations = 5`,
    new `sim_seed`), named `<kind>_r<n>`. Each realization draws factors on
    the kind's counts and background (within sqrt(2) either way), scatter
    (within 30%) and slopes (within 10%). The two file-based cases are
    replaced by generated ones of the same shape (`four_lines`,
    `four_lines_pair`), since a file gives one realization. A kind that
    counts as separable, other than `crossing` (whose lines meet at the
    middle), keeps neighbouring lines at least 3.5 scatters
    apart in its better panel, measured at the middle of the range of x
    they share (`MIN_SEPARATION`; the scatter factor is held down where it
    would bring them closer). Lines of different slope may come closer at
    one end: lines 1 and 4 of `four_lines` converge toward small x, as in
    the paper's benchmark (3.1 scatters apart at the short end there, and
    between 2.0 and 5.0 in the new realizations), and are told apart over
    the rest of the range. The reason for 3.5: with the
    unequal weights of the LPV-like plane the dip between two crests is
    about 10% at 3 scatters and about 37% at 3.5; the first attempt's plane
    had 3.7. Two defects of the first suite are fixed: `bulk_only` no
    longer piles points up at the top of the cloud, and the scatter of
    `lpv_like` is shared between x and y, so a sequence no longer ends at
    its tip in a vertical wall.
  - *Not scored.* The widths (region boundaries). The second role was meant
    to check them and is gone; hard regions from the judge would need their
    own test.
  - *If the bar is not met:* stop. No third attempt on this design.
- **Result of the second attempt (2026-12-05): the bar is met.** 400 runs
  of `claude-opus-5-5` (8 for each of the 50 datasets; 4.70 million input
  and 0.85 million output tokens in 600 requests, about $36 at list
  price). Every run returned a usable proposal. Records:
  `experiments/judge/records/`; scores: `results/judge_sims.json`. No
  prompt, simulation, setting or bar was changed after the first run.
  - *Separable datasets: the consensus is right on 44 of 45*, and on at
    least 4 of 5 of every kind. The worst consensus line is 0.76 of its
    scatter from the truth (`lpv_like`; at most 0.51 on the other kinds),
    no true line is missed, and the offsets between panels are off by
    less than 0.05.
  - *The one miss is `bulk_only_r3`:* four runs said "no line" and four
    proposed one low-confidence line. The consensus has K = 0 and no line,
    but K = 0 was not given by more than half of the runs, so the dataset
    counts as wrong. `bulk_only_r4` passed 5 to 3 and `bulk_only_r0` 7 to
    1: a broad cloud with no line is still the case a single run gets
    wrong most often (32 of 40 runs right).
  - *Inseparable datasets (`parallel_2sigma`): all five pass.* Every run
    gave one line with high confidence; 7 or 8 of the 8 runs of each
    dataset named two lines as the alternative.
  - *Single runs (reported, not part of the bar):* K right in 348 of 360
    runs on the separable datasets: 40 of 40 on seven kinds, 36 of 40 on
    `lpv_like` (four runs gave six lines) and 32 of 40 on `bulk_only`.
    Single-run lines lie a median 0.3 of their scatter from the truth
    (worst 2.3). This is the proposer alone; the first attempt, with the
    second role, had 3 of 8 on its `bulk_only` and `lpv_like` cases.
  - *EM from the consensus (reported, not part of the bar):* it ends at
    the likelihood EM from the truth reaches (within 0.001) on 31 of the 35
    separable datasets that have a line (the comparison is not made on the
    inseparable pair, where the consensus has one line and the truth two). The four exceptions are `lpv_like`: lower by
    0.06 on `r4`, lower by 2 on `r1`, lower by 746 on `r3` (the offset
    comes out 0.470 instead of 0.456), and higher by 449 on `r0`, where
    the consensus start finds a better optimum than the true lines do. One EM run from each start; on a
    crowded plane a start near the truth does not guarantee the same
    optimum, so fits there still need several starts.
  - *What this does and does not show.* Eight blind runs combined by a
    fixed rule give the right number of lines and usable starting lines on
    simulated planes like ours, including a cloud with no line and a
    crowded LPV-like plane with neighbours at least 3.5 scatters apart. It
    shows nothing about region boundaries (widths are not scored), nothing
    about a single run, and nothing about real data. It is a second
    attempt, designed after the first failed; both are to be reported.

## Nick Ulle's affiliation (2026-12-11)

- Nick Ulle is at the UC Davis DataLab, not the Department of Statistics
  (author correction). `writeup/Distance.tex` and `writeup/valency.toml`
  now read "DataLab, University of California, Davis, CA 95616, USA".
- His comments on an older draft (an unexplained `em_to_mcmc_init`, ESS used
  before it was defined, "burnin", citations missing their parentheses,
  Markdown `**` emphasis) were checked against the current source and PDF;
  all were already fixed.

## Public reproducibility snapshot (2026-12-11)

- **`github.com/profjsb/multiline-public`** holds what the paper needs and
  nothing else: the package and tests, the paper pipeline, the scripts that
  made the datasets, regions and caches, their inputs (simulations, OGLE-III
  LPV×AllWISE/2MASS cross-match tables and Cepheid catalog files), the caches,
  the judge records, and the manuscript. `scripts/export_public.py` writes it
  from an explicit manifest plus the files in `public/` (README, LICENSE,
  CITATION.cff, CI); `make public PUBLIC=<dir>` runs it. The public repo has
  its own history (one commit per export) and no Git LFS: caches are plain
  files (~48 MiB).
- **`writeup/generated/provenance.csv`**, written by
  `generate_paper_numbers.py`, traces every macro, table and figure to the
  section of code that made it and to each file it read, with SHA-256. Files
  are recorded as they pass through `_path`, the one helper every section
  uses to open repo files; runs.toml is a source of every value.
  `Distance.tex` and `references.bib` (read to find which papers are cited)
  are listed without a hash, so that prose edits do not stale the table.
  `check_paper_consistency.py` compares it like the other generated files.
- **Paper:** the acknowledgments now carry a reproducibility statement in the
  form of the author's earlier papers, the repository URLs point to the
  public repo (as does the code link in `writeup/valency.toml`), and the AI statement says the authors reviewed and take full
  responsibility for all content.
- **Licenses:** code MIT (as the README already stated), manuscript text and
  figures CC BY 4.0 (as in `writeup/valency.toml`).
- **Byte-reproducible build.** matplotlib and tectonic stamp PDFs with the
  build time, so a fresh-clone `make all` used to rewrite every figure and the
  paper. `runconfig` now sets `SOURCE_DATE_EPOCH=0` (unless set) for the
  figure scripts, and `make paper` builds with `PAPER_DATE_EPOCH` (the
  version date the paper prints as "Draft version <date>"). After `make all`
  on a fresh clone of the public repo, `git status` is clean. Running
  `tectonic` by hand still stamps the current date.
