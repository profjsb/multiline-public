#!/usr/bin/env python3
"""
Download and process OGLE-III Cepheid data for LMC and SMC.

This script:
1. Downloads raw .dat files from OGLE FTP server if not present
2. Parses and merges all Cepheid parameter files
3. Adds RA/Dec coordinates from ident.dat files
4. Exports to both Parquet and CSV formats

Usage:
    python process_ogle_data.py [--force-download]
"""

import sys
import urllib.request
from pathlib import Path

import pandas as pd

# Base URL for OGLE-III data
OGLE_BASE_URL = "https://ftp.astrouw.edu.pl/ogle/ogle3/OIII-CVS"

# Column definitions
SINGLE_MODE_COLS = [
    "id",
    "I_mag",
    "V_mag",
    "period",
    "period_err",
    "t_max",
    "I_amp",
    "R_21",
    "phi_21",
    "R_31",
    "phi_31",
]

DOUBLE_MODE_COLS = [
    "id",
    "I_mag",
    "V_mag",
    "period_1",
    "period_1_err",
    "t_max_1",
    "I_amp_1",
    "R_21_1",
    "phi_21_1",
    "R_31_1",
    "phi_31_1",
    "period_2",
    "period_2_err",
    "t_max_2",
    "I_amp_2",
    "R_21_2",
    "phi_21_2",
    "R_31_2",
    "phi_31_2",
]

TRIPLE_MODE_COLS = [
    "id",
    "I_mag",
    "V_mag",
    "period_1",
    "period_1_err",
    "t_max_1",
    "I_amp_1",
    "R_21_1",
    "phi_21_1",
    "R_31_1",
    "phi_31_1",
    "period_2",
    "period_2_err",
    "t_max_2",
    "I_amp_2",
    "R_21_2",
    "phi_21_2",
    "R_31_2",
    "phi_31_2",
    "period_3",
    "period_3_err",
    "t_max_3",
    "I_amp_3",
    "R_21_3",
    "phi_21_3",
    "R_31_3",
    "phi_31_3",
]


def download_file(url, local_path, force=False):
    """Download a file from URL if it doesn't exist locally."""
    local_path = Path(local_path)

    if local_path.exists() and not force:
        print(f"  {local_path.name}: Already exists, skipping")
        return True

    try:
        print(f"  Downloading {local_path.name}...", end=" ")
        urllib.request.urlretrieve(url, local_path)

        # Check if we got an HTML error page
        if local_path.stat().st_size < 500:
            with open(local_path) as f:
                content = f.read()
                if "DOCTYPE HTML" in content or "404" in content:
                    print("FAILED (404)")
                    return False

        print(f"OK ({local_path.stat().st_size / 1024:.1f} KB)")
        return True
    except Exception as e:
        print(f"FAILED ({e})")
        return False


def download_galaxy_data(galaxy, data_dir, force=False):
    """Download all Cepheid data files for a galaxy."""
    galaxy_dir = data_dir / galaxy
    galaxy_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nDownloading {galaxy.upper()} data files...")

    files = [
        "cepF.dat",
        "cep1O.dat",
        "cep2O.dat",
        "cepF1O.dat",
        "cep1O2O.dat",
        "cep1O3O.dat",
        "cepF1O2O.dat",
        "cep1O2O3O.dat",
        "ident.dat",
    ]

    success_count = 0
    for filename in files:
        url = f"{OGLE_BASE_URL}/{galaxy}/cep/{filename}"
        local_path = galaxy_dir / filename
        if download_file(url, local_path, force):
            success_count += 1

    print(f"  Downloaded: {success_count}/{len(files)} files")
    return success_count


def read_single_mode(filepath, mode_type):
    """Read single-mode Cepheid file."""
    df = pd.read_csv(
        filepath,
        sep=r"\s+",
        names=SINGLE_MODE_COLS,
        na_values=["-"],
        dtype={col: float if col != "id" else str for col in SINGLE_MODE_COLS},
    )
    df["mode"] = mode_type
    df["n_modes"] = 1
    return df


def read_double_mode(filepath, mode_type):
    """Read double-mode Cepheid file."""
    df = pd.read_csv(
        filepath,
        sep=r"\s+",
        names=DOUBLE_MODE_COLS,
        na_values=["-"],
        dtype={col: float if col != "id" else str for col in DOUBLE_MODE_COLS},
    )
    df["mode"] = mode_type
    df["n_modes"] = 2
    return df


def read_triple_mode(filepath, mode_type):
    """Read triple-mode Cepheid file."""
    df = pd.read_csv(
        filepath,
        sep=r"\s+",
        names=TRIPLE_MODE_COLS,
        na_values=["-"],
        dtype={col: float if col != "id" else str for col in TRIPLE_MODE_COLS},
    )
    df["mode"] = mode_type
    df["n_modes"] = 3
    return df


def parse_ra(ra_h, ra_m, ra_s):
    """Convert RA from HMS to decimal degrees."""
    return 15.0 * (ra_h + ra_m / 60.0 + ra_s / 3600.0)


def parse_dec(dec_sign, dec_d, dec_m, dec_s):
    """Convert Dec from DMS to decimal degrees."""
    dec_val = dec_d + dec_m / 60.0 + dec_s / 3600.0
    if dec_sign == "-":
        dec_val = -dec_val
    return dec_val


def read_ident_file(filepath):
    """Read ident.dat file and parse RA/Dec coordinates."""
    data = []

    with open(filepath) as f:
        for line in f:
            if len(line) < 65:  # Need at least 65 chars for coordinates
                continue

            star_id = line[0:17].strip()
            ra_str = line[44:56].strip()
            dec_sign = line[56]
            dec_str = line[57:69].strip()

            try:
                # Parse RA
                ra_parts = ra_str.split(":")
                ra_deg = parse_ra(float(ra_parts[0]), float(ra_parts[1]), float(ra_parts[2]))

                # Parse Dec
                dec_parts = dec_str.split(":")
                dec_s_str = dec_parts[2].split()[0]  # Strip trailing characters
                dec_deg = parse_dec(
                    dec_sign, float(dec_parts[0]), float(dec_parts[1]), float(dec_s_str)
                )

                data.append({"id": star_id, "RA": ra_deg, "Dec": dec_deg})
            except (ValueError, IndexError):
                continue

    return pd.DataFrame(data)


def process_galaxy(galaxy, data_dir):
    """Process Cepheid data for a galaxy."""
    galaxy_dir = data_dir / galaxy

    print(f"\nProcessing {galaxy.upper()} Cepheids...")

    # Define files to read
    files_to_read = [
        ("cepF.dat", "F", read_single_mode),
        ("cep1O.dat", "1O", read_single_mode),
        ("cep2O.dat", "2O", read_single_mode),
        ("cepF1O.dat", "F/1O", read_double_mode),
        ("cep1O2O.dat", "1O/2O", read_double_mode),
        ("cep1O3O.dat", "1O/3O", read_double_mode),
        ("cepF1O2O.dat", "F/1O/2O", read_triple_mode),
        ("cep1O2O3O.dat", "1O/2O/3O", read_triple_mode),
    ]

    dfs = []
    for filename, mode, reader_func in files_to_read:
        filepath = galaxy_dir / filename
        if filepath.exists() and filepath.stat().st_size > 500:
            try:
                df = reader_func(filepath, mode)
                dfs.append(df)
                print(f"  {filename}: {len(df)} stars")
            except Exception as e:
                print(f"  {filename}: Skipped (error: {e})")
        else:
            print(f"  {filename}: Skipped (not found or too small)")

    # Merge dataframes
    merged = pd.concat(dfs, ignore_index=True, sort=False)
    merged["galaxy"] = galaxy.upper()
    merged = merged.sort_values("id").reset_index(drop=True)

    # Add coordinates
    ident_file = galaxy_dir / "ident.dat"
    if ident_file.exists():
        print("  Adding coordinates from ident.dat...")
        coords_df = read_ident_file(ident_file)
        merged = merged.merge(coords_df, on="id", how="left")

        # Reorder columns to put RA/Dec after id
        cols = merged.columns.tolist()
        cols.remove("RA")
        cols.remove("Dec")
        id_idx = cols.index("id")
        new_cols = cols[: id_idx + 1] + ["RA", "Dec"] + cols[id_idx + 1 :]
        merged = merged[new_cols]

        missing = merged["RA"].isna().sum()
        if missing > 0:
            print(f"  WARNING: {missing} stars missing coordinates")
        else:
            print("  All stars matched with coordinates!")
    else:
        print("  WARNING: ident.dat not found, skipping coordinates")

    print(f"  Total: {len(merged)} stars, {len(merged.columns)} columns")
    return merged


def save_outputs(lmc_df, smc_df, data_dir):
    """Save parquet and CSV files."""
    combined = pd.concat([lmc_df, smc_df], ignore_index=True)

    print("\nSaving output files...")

    # Save parquet files
    lmc_parquet = data_dir / "ogle_lmc_cepheids.parquet"
    smc_parquet = data_dir / "ogle_smc_cepheids.parquet"
    combined_parquet = data_dir / "ogle_cepheids_combined.parquet"

    lmc_df.to_parquet(lmc_parquet, index=False, engine="pyarrow")
    smc_df.to_parquet(smc_parquet, index=False, engine="pyarrow")
    combined.to_parquet(combined_parquet, index=False, engine="pyarrow")

    print(f"  {lmc_parquet.name}: {len(lmc_df):,} rows")
    print(f"  {smc_parquet.name}: {len(smc_df):,} rows")
    print(f"  {combined_parquet.name}: {len(combined):,} rows")

    # Save CSV files
    lmc_csv = data_dir / "ogle_lmc_cepheids.csv"
    smc_csv = data_dir / "ogle_smc_cepheids.csv"
    combined_csv = data_dir / "ogle_cepheids_combined.csv"

    lmc_df.to_csv(lmc_csv, index=False)
    smc_df.to_csv(smc_csv, index=False)
    combined.to_csv(combined_csv, index=False)

    print(f"  {lmc_csv.name}: {len(lmc_df):,} rows")
    print(f"  {smc_csv.name}: {len(smc_df):,} rows")
    print(f"  {combined_csv.name}: {len(combined):,} rows")

    return combined


def main(data_dir=None, force_download=False):
    """Main processing pipeline."""
    data_dir = Path(__file__).parent if data_dir is None else Path(data_dir)

    print("=" * 70)
    print("OGLE-III Cepheid Data Processing Pipeline")
    print("=" * 70)

    # Download data
    download_galaxy_data("lmc", data_dir, force=force_download)
    download_galaxy_data("smc", data_dir, force=force_download)

    # Process data
    lmc_df = process_galaxy("lmc", data_dir)
    smc_df = process_galaxy("smc", data_dir)

    # Save outputs
    combined = save_outputs(lmc_df, smc_df, data_dir)

    # Print summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Total Cepheids: {len(combined):,}")
    print(f"  LMC: {len(lmc_df):,}")
    print(f"  SMC: {len(smc_df):,}")
    print("\nCepheids by mode:")
    print(combined.groupby(["galaxy", "mode"]).size().unstack(fill_value=0))

    if "RA" in combined.columns:
        print("\nCoordinate ranges:")
        for gal in ["LMC", "SMC"]:
            gal_df = combined[combined["galaxy"] == gal]
            print(f"  {gal} RA:  {gal_df['RA'].min():.2f} - {gal_df['RA'].max():.2f} deg")
            print(f"  {gal} Dec: {gal_df['Dec'].min():.2f} - {gal_df['Dec'].max():.2f} deg")

    print("\n" + "=" * 70)
    print("Processing complete!")
    print("=" * 70)

    return combined


if __name__ == "__main__":
    force_download = "--force-download" in sys.argv
    main(force_download=force_download)
