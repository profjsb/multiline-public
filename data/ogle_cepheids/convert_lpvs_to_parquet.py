#!/usr/bin/env python3
"""
Convert OGLE LPV CSV files to parquet format with Wesenheit index.

Adds columns:
- W_JK: Wesenheit index = K - 0.686 * (J - K)
- e_W_JK: Error in Wesenheit index
"""

from pathlib import Path

import numpy as np
import pandas as pd


def calculate_wesenheit(j, k, dj, dk):
    """
    Calculate Wesenheit index W_JK = K - 0.686 * (J - K).

    Error propagation:
    W_JK = K - 0.686*J + 0.686*K = 0.314*K - 0.686*J
    dW_JK = sqrt( (0.314)^2 * dK^2 + (0.686)^2 * dJ^2 )

    Parameters
    ----------
    j, k : array-like
        J and K-band magnitudes
    dj, dk : array-like
        Errors in J and K-band magnitudes

    Returns
    -------
    w_jk, dw_jk : array-like
        Wesenheit index and its error
    """
    w_jk = k - 0.686 * (j - k)
    dw_jk = np.sqrt((0.314**2) * dk**2 + (0.686**2) * dj**2)
    return w_jk, dw_jk


def convert_lpv_to_parquet(csv_file, parquet_file):
    """Convert LPV CSV to parquet with Wesenheit index."""

    print(f"Reading {csv_file.name}...")
    df = pd.read_csv(csv_file)
    print(f"  Rows: {len(df):,}")
    print(f"  Columns: {len(df.columns)}")

    # Calculate Wesenheit index where J and K are available
    print("  Calculating Wesenheit index...")

    # Initialize columns with NaN
    df["W_JK"] = np.nan
    df["e_W_JK"] = np.nan

    # Calculate only where all required values are present
    mask = df["Jmag"].notna() & df["Kmag"].notna() & df["e_Jmag"].notna() & df["e_Kmag"].notna()

    n_valid = mask.sum()
    print(f"  Valid J/K measurements: {n_valid:,} ({100 * n_valid / len(df):.1f}%)")

    if n_valid > 0:
        w_jk, e_w_jk = calculate_wesenheit(
            df.loc[mask, "Jmag"].values,
            df.loc[mask, "Kmag"].values,
            df.loc[mask, "e_Jmag"].values,
            df.loc[mask, "e_Kmag"].values,
        )
        df.loc[mask, "W_JK"] = w_jk
        df.loc[mask, "e_W_JK"] = e_w_jk

    # Save to parquet
    print(f"  Writing {parquet_file.name}...")
    df.to_parquet(parquet_file, index=False, compression="snappy")

    # Check file size
    size_mb = parquet_file.stat().st_size / 1024 / 1024
    print(f"  Saved: {size_mb:.2f} MB")

    return df


def main():
    """Convert both LMC and SMC LPV files."""

    data_dir = Path(__file__).parent

    # LMC
    print("=" * 70)
    print("LMC Long Period Variables")
    print("=" * 70)
    lmc_csv = data_dir / "ogle_lmc_lpvs.csv"
    lmc_parquet = data_dir / "ogle_lmc_lpvs.parquet"
    lmc_df = convert_lpv_to_parquet(lmc_csv, lmc_parquet)

    print()

    # SMC
    print("=" * 70)
    print("SMC Long Period Variables")
    print("=" * 70)
    smc_csv = data_dir / "ogle_smc_lpvs.csv"
    smc_parquet = data_dir / "ogle_smc_lpvs.parquet"
    smc_df = convert_lpv_to_parquet(smc_csv, smc_parquet)

    print()
    print("=" * 70)
    print("Summary")
    print("=" * 70)
    print(f"LMC: {len(lmc_df):,} stars, {lmc_df['W_JK'].notna().sum():,} with W_JK")
    print(f"SMC: {len(smc_df):,} stars, {smc_df['W_JK'].notna().sum():,} with W_JK")

    # Print Wesenheit statistics
    print("\nWesenheit Index Statistics:")
    print("-" * 70)

    for name, df in [("LMC", lmc_df), ("SMC", smc_df)]:
        valid = df["W_JK"].notna()
        if valid.sum() > 0:
            w_data = df.loc[valid, "W_JK"]
            e_data = df.loc[valid, "e_W_JK"]
            print(f"{name}:")
            print(f"  W_JK range: {w_data.min():.3f} to {w_data.max():.3f}")
            print(f"  W_JK median: {w_data.median():.3f}")
            print(f"  e_W_JK median: {e_data.median():.4f}")


if __name__ == "__main__":
    main()
