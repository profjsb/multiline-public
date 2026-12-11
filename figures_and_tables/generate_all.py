#!/usr/bin/env python3
"""
Generate all figures for the MultiLine paper.

This script generates figures 2-8 by calling the individual generation scripts.
Figures are saved to writeup/figures/ (the paper includes them from there).

Usage:
    python figures_and_tables/generate_all.py [--figure N] [--skip-prerequisites] [--yes]

Options:
    --figure N              Generate only figure N (2-8)
    --skip-prerequisites    Skip checking/running prerequisite MCMC/EM fits
    --yes                   Run missing prerequisite fits without asking
    --help                  Show this help message
"""

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runconfig import (  # noqa: E402
    REPO_ROOT,
    figure_inputs,
    load_runs,
    require_real_caches,
    v8_em_cache_problems,
)
from runconfig import refit_caches as all_cache_paths  # noqa: E402

FIGURES_DIR = REPO_ROOT / "writeup" / "figures"


def configured_caches():
    """Cache paths for every prerequisite, from runs.toml."""
    runs = load_runs()
    return {
        "fig5": REPO_ROOT / runs["fig5"]["cache"],
        "fig5_em_a": REPO_ROOT / runs["fig5"]["em_a_cache"],
        "fig5_em_b": REPO_ROOT / runs["fig5"]["em_b_cache"],
        "fig6_em_lmc": REPO_ROOT / runs["lmc_smc"]["em_lmc_cache"],
        "fig6_em_smc": REPO_ROOT / runs["lmc_smc"]["em_smc_cache"],
        "fig6_mcmc": REPO_ROOT / runs["lmc_smc"]["cache"],
        "fig6_variants": REPO_ROOT / runs["lmc_smc"]["variants_cache"],
        "fig6_conditional": REPO_ROOT / runs["lmc_smc_conditional"]["cache"],
        "fig7_cepheids": REPO_ROOT / runs["cepheids"]["cache"],
        "fig7_variants": REPO_ROOT / runs["cepheids"]["variants_cache"],
    }


# runs.toml tables whose caches each figure reads or refreshes. Figure 6
# computes its error budget from the variants cache itself. The
# conditional-offset cache (Table 3 robustness row) and the caches of
# NUMBERS_ONLY_FITS are checked and built only on a full run.
FIGURE_TABLES = {
    2: ("fig2",),
    3: ("fig3_4",),
    4: ("fig3_4",),
    5: ("fig5",),
    6: ("lmc_smc",),
    # Figure 7 also draws the LPV result, read from the Figure 6 caches.
    7: ("cepheids", "lmc_smc"),
    # Figure 8 draws both results among the published values.
    8: ("cepheids", "lmc_smc"),
}

# The conditional-offset cache feeds a robustness row of Table 3 and no
# figure: it is a prerequisite of the numbers, on full runs only.
NUMBERS_ONLY_PREREQUISITE = "fig6_conditional"
# Figures that are drawn from another figure's caches as well as their own
# (keys of configured_caches). Figure 7 draws the LPV result of Figure 6.
LPV_CACHES = ("fig6_em_lmc", "fig6_em_smc", "fig6_mcmc", "fig6_variants")
# Figure 8 has no cache of its own: it draws the LPV and the Cepheid results.
SHARED_PREREQUISITES = {7: LPV_CACHES, 8: (*LPV_CACHES, "fig7_cepheids", "fig7_variants")}


def figure_prerequisites(fig):
    """Names (keys of configured_caches) of the caches figure ``fig`` is drawn from."""
    own = [
        name
        for name in configured_caches()
        if int(name[3]) == fig and name != NUMBERS_ONLY_PREREQUISITE
    ]
    return {*own, *SHARED_PREREQUISITES.get(fig, ())}


# Cache-aware fit scripts whose caches feed the paper's numbers but no figure,
# with the runs.toml tables of those caches: the coverage studies of Sec. 6.1
# (150 fits when stale) and the region-free scan of Sec. 6.2. Run on full runs
# only, so drawing one figure never starts them.
NUMBERS_ONLY_FITS = {
    "coverage_v8_joint.py": ("fig5_coverage", "fig5_coverage_curved"),
    "ungated_ogle_scan.py": ("lmc_smc_ungated",),
}


def missing_numbers_only_caches():
    """Caches of NUMBERS_ONLY_FITS that do not exist, as {script: [paths]}."""
    runs = load_runs()
    out = {}
    for script, tables in NUMBERS_ONLY_FITS.items():
        paths = [p for p in all_cache_paths({t: runs[t] for t in tables}) if not p.exists()]
        if paths:
            out[script] = paths
    return out


# PDFs each figure number's script draws (stems in runconfig._FIGURE_INPUTS).
FIGURE_OUTPUTS = {
    2: ("fig2_mcmc_two_line",),
    3: ("fig3_em_mcmc_comparison", "fig4_corner_plot"),
    4: ("fig3_em_mcmc_comparison", "fig4_corner_plot"),
    5: ("fig5_distance_modulus",),
    6: ("fig6_lmc_smc_distance",),
    7: ("fig7_cepheid_distance",),
    8: ("fig8_tracer_comparison",),
}


def renderer_caches(figures):
    """Caches the renderers of the given figures open (not those only a fit reads)."""
    opened = {p for f in figures for stem in FIGURE_OUTPUTS[f] for p in figure_inputs(stem)}
    return sorted(opened & set(all_cache_paths()))


def caches_for(figures):
    """Cache paths the given figures depend on (all of them if 6 is included)."""
    runs = load_runs()
    if any(FIGURE_TABLES[f] is None for f in figures):
        return all_cache_paths(runs)
    tables = {t for f in figures for t in FIGURE_TABLES[f]}
    return all_cache_paths({t: runs[t] for t in tables})


def run_script(script_path, description, cwd=None, args=()):
    """Run a Python script and report results."""
    print("\n" + "=" * 80)
    print(f"{description}")
    print("=" * 80)

    if cwd is None:
        cwd = Path(__file__).parent.parent

    result = subprocess.run(
        [sys.executable, str(script_path), *args], cwd=cwd, capture_output=True, text=True
    )

    print(result.stdout)

    if result.stderr:
        print("STDERR:", result.stderr)

    if result.returncode != 0:
        print(f"❌ ERROR: Script failed with exit code {result.returncode}")
        return False
    else:
        print(f"✓ {description} completed successfully")
        return True


def check_prerequisites(project_root):
    """Check if prerequisite files exist."""
    prereqs = configured_caches()

    missing = {}
    for name, path in prereqs.items():
        if not path.exists():
            missing[name] = path

    return missing


def ensure_v8_em(project_root):
    """Make the v8 EM caches usable for the Fig. 5 joint fit; refit if not.

    Shared by this CLI and generate_all_figures.ipynb. Returns False if the
    EM fit fails or still does not match the data.
    """
    if not v8_em_cache_problems():
        return True
    for problem in v8_em_cache_problems():
        print(f"\n⚠️  {problem}")
    # Drop the cache keys so the (cache-aware) EM script refits instead of
    # trusting a key that still matches an unusable file.
    # Only the unusable caches: problems read "EM cache <a|b> (...) ...".
    runs = load_runs()
    for name in ("a", "b"):
        if any(p.startswith(f"EM cache {name} ") for p in v8_em_cache_problems()):
            cache = REPO_ROOT / runs["fig5"][f"em_{name}_cache"]
            cache.with_suffix(".key").unlink(missing_ok=True)
    if not run_script(
        project_root / "experiments" / "fit_v8_datasets_em.py",
        "Fitting v8a/v8b EM",
        cwd=project_root,
    ):
        return False
    if problems := v8_em_cache_problems():
        print("ERROR: " + "; ".join(problems))
        return False
    return True


def run_prerequisites(missing, project_root):
    """Run scripts to generate missing prerequisites."""
    print("\n" + "=" * 80)
    print("Running prerequisite computations")
    print("=" * 80)

    # Figure 5 prerequisites
    # ``missing`` holds only the requested figures' caches, so the v8 EM fits
    # run only when Figure 5 was requested. The joint fit needs them.
    if {"fig5", "fig5_em_a", "fig5_em_b"} & set(missing) and not ensure_v8_em(project_root):
        print("ERROR: Failed to generate v8 EM results")
        return False
    # The v8 joint fit runs in the ordered loop in main() (EM -> joint), so a
    # refreshed EM start is always picked up.

    # Figure 6 prerequisites
    if "fig6_em_lmc" in missing or "fig6_em_smc" in missing:
        print("\n⚠️  Missing: EM fits for LMC/SMC")
        print("Running experiments/fit_ogle_lpvs_em_regions.py (~15-30 min)...")
        success = run_script(
            project_root / "experiments" / "fit_ogle_lpvs_em_regions.py",
            "Fitting OGLE LPVs with EM",
            cwd=project_root,
        )
        if not success:
            print("ERROR: Failed to generate EM results")
            return False
        # fit_ogle_lpvs_em_regions.py writes fixed paths; make sure they are
        # the ones runs.toml names.
        caches = configured_caches()
        for key in ("fig6_em_lmc", "fig6_em_smc"):
            if not caches[key].exists():
                print(f"ERROR: EM fit did not produce configured cache {caches[key]}")
                return False

    if "fig6_conditional" in missing:
        print("\n⚠️  Missing: conditional-offset fit (robustness row of Table 3)")
        success = run_script(
            project_root / "experiments" / "fit_distance_modulus_mcmc_cached.py",
            "Fitting the conditional-offset model",
            cwd=project_root,
        )
        if not success or not configured_caches()["fig6_conditional"].exists():
            print("ERROR: Failed to generate the conditional-offset fit")
            return False

    # A missing joint LMC-SMC fit (or its variants, ~1 h) is built by the
    # validation loop in main(): fit_ogle_joint.py is cache-aware, so it runs
    # once there whether the cache is missing or stale. The same holds for the
    # Cepheid fit.

    return True


def main():
    parser = argparse.ArgumentParser(
        description="Generate all figures for the MultiLine paper",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--figure",
        type=int,
        choices=[2, 3, 4, 5, 6, 7, 8],
        help="Generate only this figure (2-8)",
    )
    parser.add_argument(
        "--skip-prerequisites",
        action="store_true",
        help="Skip checking/running prerequisite computations",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Run missing prerequisite fits without asking (for make / CI)",
    )
    parser.add_argument(
        "--clear-cache",
        action="store_true",
        help="Clear all cached results and regenerate from scratch",
    )

    args = parser.parse_args()
    if args.clear_cache and (args.figure or args.skip_prerequisites):
        # Clearing deletes every cache; a filtered run would rebuild only some.
        parser.error("--clear-cache cannot be combined with --figure or --skip-prerequisites")

    # Set up paths
    script_dir = Path(__file__).parent
    project_root = script_dir.parent

    print("=" * 80)
    print("MultiLine Paper: Figure Generation")
    print("=" * 80)
    print(f"Project root: {project_root}")
    print(f"Output directory: {FIGURES_DIR}")

    # Clear caches if requested (after confirmation: the refit takes hours
    # and a declined prompt later would leave the caches deleted).
    if args.clear_cache and not args.yes:
        try:
            answer = input("Delete every cache and refit everything (several hours)? [y/N]: ")
        except EOFError:
            answer = ""
        if answer.strip().lower() != "y":
            print("Not clearing caches.")
            return 1
        args.yes = True  # the refit was confirmed; do not ask again after deleting
    if args.clear_cache:
        print("\n" + "=" * 80)
        print("Clearing cached results...")
        print("=" * 80)

        # Every key ending in "cache" in runs.toml (incl. the variants cache),
        # except tables that are not fits (the judge's scores).
        cache_files = []
        for nc in all_cache_paths():
            cache_files += [nc, nc.with_suffix(".key")]

        removed_count = 0
        for cache_file in cache_files:
            if cache_file.exists():
                cache_file.unlink()
                print(f"  ✓ Removed {cache_file.name}")
                removed_count += 1

        if removed_count == 0:
            print("  No cache files found")
        else:
            print(f"\n  Cleared {removed_count} cache file(s)")

    # A checkout without `git lfs pull` has text pointers in place of the
    # caches; stop with instructions instead of refitting for hours. Only the
    # caches the requested figures use are checked.
    wanted = [args.figure] if args.figure else [2, 3, 4, 5, 6, 7, 8]
    # A full run also needs the caches only the numbers read (the Table 3
    # conditional-offset row).
    if args.skip_prerequisites:
        # No fit is validated or built: only the caches the renderers open
        # are needed (not, for example, the EM starts of a fit).
        require_real_caches(renderer_caches(wanted))
    else:
        require_real_caches(caches_for(wanted) if args.figure else all_cache_paths())

    # Figures whose prerequisites the user declined to compute; they are
    # neither validated nor plotted (their caches may be missing or stale).
    declined = set()
    # True when the user declined to build a missing numbers-only cache.
    numbers_declined = False

    # Check prerequisites (only those of the requested figures)
    if not args.skip_prerequisites:
        needed = {name for f in wanted for name in figure_prerequisites(f)}
        if not args.figure:
            # The conditional-offset fit feeds Table 3, not a figure: build it
            # only on a full run.
            needed.add(NUMBERS_ONLY_PREREQUISITE)
        missing = {
            name: path for name, path in check_prerequisites(project_root).items() if name in needed
        }
        # A full run also builds the caches only the numbers read; ask about
        # those in the same confirmation.
        missing_numbers = {} if args.figure else missing_numbers_only_caches()
        if missing or missing_numbers:
            print("\n⚠️  Missing prerequisite files:")
            for name, path in missing.items():
                print(f"  - {name}: {path}")
            for script, paths in missing_numbers.items():
                for path in paths:
                    print(f"  - numbers only ({script}): {path}")

            if args.yes:
                response = "y"
            else:
                response = input("\nRun prerequisite computations? (may take hours) [y/N]: ")
            if response.lower() == "y":
                success = run_prerequisites(missing, project_root)
                if not success:
                    print("\n❌ Failed to generate prerequisites. Exiting.")
                    return 1
            else:
                # A figure is declined when a cache it is drawn from stays
                # missing; a missing cache that only the numbers read stops
                # the numbers, not a figure.
                declined = {f for f in wanted if set(missing) & figure_prerequisites(f)}
                numbers_declined = bool(missing_numbers) or NUMBERS_ONLY_PREREQUISITE in missing
                print(f"\nSkipping prerequisites; not generating figure(s) {sorted(declined)}.")
                if numbers_declined:
                    print("Not building the numbers-only caches.")
        else:
            print("\n✓ All prerequisite caches found")
        # The MCMC fit scripts are cache-aware: they reuse a cache only when
        # its inputs (data, truth, settings, code) are unchanged, and refit
        # otherwise. Run them even when the cache file exists so stale caches
        # are refreshed. (The OGLE EM fit is not cache-aware and only runs
        # when its output is missing.)
        # fit_v8_datasets_em.py is cache-aware too (keyed on the EM code), so
        # an EM change refits the EM start, and fit_v8_joint.py (keyed on that
        # start) then refits the joint model.
        fits = {
            5: ("fit_v8_datasets_em.py", "fit_v8_joint.py"),
            # The conditional-offset fit is not rerun here: its committed cache
            # predates the current key, and a refit (unseeded, 100k iterations)
            # would replace the historical robustness row. It runs only when
            # missing (run_prerequisites).
            6: ("fit_ogle_joint.py",),
            # The LPV fit, whose result Figure 7 draws, then the Cepheid fit
            # and its variants (a few minutes when stale).
            7: ("fit_ogle_joint.py", "fit_cepheid_joint.py"),
            # Figure 8 draws both results.
            8: ("fit_ogle_joint.py", "fit_cepheid_joint.py"),
        }
        validated = set()  # a fit shared by two figures is validated once
        for fig, scripts in fits.items():
            if fig in declined or fig not in wanted:
                continue
            if fig == 5 and not ensure_v8_em(project_root):
                print("\n❌ v8 EM initialization failed. Exiting.")
                return 1
            for script in scripts:
                if script in validated:
                    continue
                validated.add(script)
                if not run_script(
                    project_root / "experiments" / script,
                    f"Validating cache via {script} (refits only if inputs changed)",
                    cwd=project_root,
                ):
                    print("\n❌ Prerequisite fit failed. Exiting.")
                    return 1
        # Caches that only the numbers read (no figure). Their scripts are
        # cache-aware, so a full run rebuilds them when missing or stale;
        # single-figure runs leave them alone.
        if not args.figure and not declined and not numbers_declined:
            for script in NUMBERS_ONLY_FITS:
                if not run_script(
                    project_root / "experiments" / script,
                    f"Validating cache via {script} (refits only if inputs changed)",
                    cwd=project_root,
                ):
                    print("\n❌ Prerequisite fit failed. Exiting.")
                    return 1

    # Define figure scripts
    figures = {
        2: ("generate_figure2.py", "Figure 2: Two-line MCMC fit"),
        3: ("generate_figure3_and_4.py", "Figures 3 & 4: EM-MCMC comparison + corner plot"),
        4: ("generate_figure3_and_4.py", "Figures 3 & 4 (same as Figure 3)"),
        5: ("generate_figure5.py", "Figure 5: Distance modulus (synthetic)"),
        6: ("generate_figure6.py", "Figure 6: LMC/SMC distance modulus"),
        7: ("generate_figure7.py", "Figure 7: Cepheid cross-check"),
        8: ("generate_figure8.py", "Figure 8: published offsets by tracer"),
    }

    # Determine which figures to generate
    if args.figure:
        to_generate = [args.figure]
        # Skip figure 4 if figure 3 requested (they're the same script)
        if args.figure == 3:
            print("\nNote: Figure 3 script also generates Figure 4")
    else:
        to_generate = [2, 3, 5, 6, 7, 8]  # Skip 4 since it's generated with 3

    to_generate = [f for f in to_generate if f not in declined]

    # Generate figures
    success_count = 0
    failed = []

    to_generate = sorted(to_generate)
    for fig_num in to_generate:
        script_name, description = figures[fig_num]
        script_path = script_dir / script_name
        success = run_script(script_path, description, cwd=project_root)

        if success:
            success_count += 1
        else:
            failed.append(fig_num)

    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)

    if declined:
        print(f"⚠️  Not generated (prerequisites declined): {', '.join(map(str, sorted(declined)))}")
    if numbers_declined:
        print("⚠️  Numbers-only caches not built: generate_paper_numbers.py will fail")
    if failed or declined or numbers_declined:
        print(f"✓ Successfully generated {success_count} figure(s)")
        if failed:
            print(f"❌ Failed to generate figure(s): {', '.join(map(str, failed))}")
        return 1
    else:
        print(f"✓ Successfully generated all {success_count} figure(s)!")
        print(f"\nOutputs saved to: {FIGURES_DIR}/")
        return 0


if __name__ == "__main__":
    sys.exit(main())
