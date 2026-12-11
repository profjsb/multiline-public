# OGLE-III Cepheid Variable Data

This directory contains processed data from the OGLE-III (Optical Gravitational Lensing Experiment) Cepheid variable star catalog for the Large and Small Magellanic Clouds.

## Data Source

Original data from: https://ftp.astrouw.edu.pl/ogle/ogle3/OIII-CVS/

- **LMC**: https://ftp.astrouw.edu.pl/ogle/ogle3/OIII-CVS/lmc/cep/
- **SMC**: https://ftp.astrouw.edu.pl/ogle/ogle3/OIII-CVS/smc/cep/

## Files

### Parquet Files (Processed)

- **`ogle_lmc_cepheids.parquet`** - 3,371 Cepheids in the Large Magellanic Cloud
- **`ogle_smc_cepheids.parquet`** - 4,627 Cepheids in the Small Magellanic Cloud
- **`ogle_cepheids_combined.parquet`** - 7,998 Cepheids from both galaxies

### Raw Data Files

- **`lmc/`** - Original `.dat` files from OGLE-III LMC catalog
- **`smc/`** - Original `.dat` files from OGLE-III SMC catalog

## Data Structure

Each parquet file contains 38 columns:

### Common Columns (all stars)

- `id` - Unique OGLE identifier (e.g., OGLE-LMC-CEP-0001)
- `galaxy` - 'LMC' or 'SMC'
- `mode` - Pulsation mode: 'F' (fundamental), '1O' (first overtone), '2O' (second overtone), or combinations for multi-mode pulsators
- `n_modes` - Number of pulsation modes (1, 2, or 3)
- `I_mag`, `V_mag` - Mean I-band and V-band magnitudes

### Single-Mode Parameters

For stars with `n_modes=1`:

- `period`, `period_err` - Pulsation period (days) and uncertainty
- `t_max` - Time of maximum brightness (HJD - 2450000)
- `I_amp` - I-band amplitude (mag)
- `R_21`, `phi_21`, `R_31`, `phi_31` - Fourier coefficients

### Multi-Mode Parameters

For double-mode (`n_modes=2`) and triple-mode (`n_modes=3`) pulsators:

- `period_N`, `period_N_err`, `t_max_N`, `I_amp_N` - Parameters for mode N (N=1,2,3)
- `R_21_N`, `phi_21_N`, `R_31_N`, `phi_31_N` - Fourier coefficients for mode N

**Note**: Mode 1 is the longest period, mode 2 is intermediate, mode 3 is shortest.

## Pulsation Modes

| Mode | Count (LMC) | Count (SMC) | Description |
|------|------------|------------|-------------|
| F    | 1,849      | 2,626      | Fundamental mode |
| 1O   | 1,238      | 1,644      | First overtone |
| 2O   | 14         | 83         | Second overtone |
| F/1O | 61         | 59         | Double-mode (F + 1O) |
| 1O/2O| 206        | 215        | Double-mode (1O + 2O) |
| 1O/2O/3O | 3      | 0          | Triple-mode (LMC only) |

## Period Ranges

- **Fundamental mode**: 0.83 - 208.8 days (median: 2.9 days)
- **First overtone**: 0.25 - 5.9 days (median: 1.6 days)
- **Second overtone**: ~0.5 - 1.0 days

## Data Completeness

- **Core parameters** (id, galaxy, mode, magnitudes): >95% complete
- **Single-mode parameters**: 100% complete for single-mode stars
- **Multi-mode parameters**: Fourier coefficients may be missing for some modes

Missing values are represented as `NaN`.

## Usage

```python
import pandas as pd

# Read combined data
df = pd.read_parquet('ogle_cepheids_combined.parquet')

# Filter by galaxy
lmc = df[df['galaxy'] == 'LMC']
smc = df[df['galaxy'] == 'SMC']

# Filter by mode
fundamental = df[df['mode'] == 'F']
double_mode = df[df['n_modes'] == 2]

# Get single-mode periods
single_mode = df[df['n_modes'] == 1]
periods = single_mode['period'].dropna()
```

## Processing Scripts

- **`process_ogle_data.py`** - Main unified script (download, merge, add coordinates, export to Parquet/CSV)
- **`inspect_ogle_data.py`** - Data inspection and verification
- **`plot_period_luminosity.py`** - Generate period-luminosity relation plots

See [USAGE.md](USAGE.md) for detailed usage instructions and examples.

### Archived Scripts

Superseded scripts moved to `archived_scripts/`:
- `merge_ogle_cepheids.py`, `merge_ogle_cepheids_v2.py` - Merged into `process_ogle_data.py`
- `add_coordinates.py` - Coordinate addition now integrated into main script

## References

- OGLE-III Collaboration: https://ogle.astrouw.edu.pl/
- Soszyński et al. (2008, 2010) - OGLE-III Cepheid catalogs

## Citation

If you use this data, please cite the original OGLE-III papers:

- **LMC**: Soszyński et al. 2008, AcA, 58, 163
- **SMC**: Soszyński et al. 2010, AcA, 60, 17

## Notes

- Some files from the original dataset were not available (e.g., `cep1O3O.dat` for SMC)
- Times are in Heliocentric Julian Day minus 2450000
- Magnitudes are in the standard Johnson-Cousins system
- Periods are in days
