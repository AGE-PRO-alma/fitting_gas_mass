# gridfit — Measuring Protoplanetary Disk Gas Masses

A Python interface to the AGE-PRO/exoALMA thermochemical model grids for measuring protoplanetary disk gas masses via MCMC fitting of molecular line emission.

## Overview

This package provides a wrapper class (`DALI_modelgrid_interface`) around a database of ~54,000 [DALI](https://ui.adsabs.harvard.edu/abs/2022A%26A...664A.166K/abstract) thermochemical disk models. It builds linear interpolators over an 8-dimensional parameter space and uses them in an MCMC (via [emcee](https://emcee.readthedocs.io/)) least-squares fit to derive disk properties — most importantly gas mass — from observed integrated fluxes and sizes.

The code was used in:
- **AGE-PRO V** (Trapman et al. 2025c) — gas disk masses for 20 Class II disks in the AGE-PRO ALMA Large Program
- **exoALMA XIII** (Trapman et al. 2025a) — gas disk masses for the exoALMA sample

## Model Parameters

The grid varies 8 physical parameters:

| Parameter | Symbol | Range | Unit |
|-----------|--------|-------|------|
| Disk mass | M_disk | 10⁻⁶ – 0.5 | M_sun |
| Characteristic radius | R_c | 1 – 300 | au |
| Gas-to-dust mass ratio | g/d | 10 – 1000 | — |
| Stellar luminosity | L_star | 0.1 – 17.0 | L_sun |
| Vertical structure | psi | 0.1 – 0.25 | — |
| Dust properties | f_large | 0.8 – 0.9 | — |
| Midplane ionization rate | zeta_CR | 10⁻²⁰ – 10⁻¹⁶ | s⁻¹ |
| Bulk CO abundance | x_CO | 3×10⁻⁷ – 10⁻⁴ | — |

## Model Grids

Three CSV databases are included (stored with [Git LFS](https://git-lfs.github.com/)):

- **N2Hp_AGEPRO_database_v6.csv** (~54,000 models) — The default grid for T Tauri disks. Covers L_star = 0.1–17.0 L_sun. Recommended for most use cases.
- **N2Hp_AGEPRO_database_v5.csv** (~40,000 models) — The original AGE-PRO grid (L_star = 0.1–1.0 L_sun). Fully contained within v6.
- **N2Hp_AGEPRO_database_cavity_v2.csv** (~31,000 models) — Disk models with dust cavities of 10, 30, and 60 au (no gas cavity).

For Herbig disks, the [Stapper et al. 2024](https://ui.adsabs.harvard.edu/abs/2024A%26A...682A.149S/abstract) model grid is recommended; a wrapper class (`Stapper2024_modelgrid_interface`) is included.

## Synthetic Observables

All observables assume a distance of 150 pc and inclinations of 0, 50, and 80 degrees.

**Integrated fluxes:** 12CO, 13CO, C18O, C17O (J=2-1, 3-2), N2H+ (J=3-2, 4-3), [CI] 1-0, HD (J=1-0, 2-1), and continuum at 15 wavelengths (1–1300 micron).

**Sizes:** Radii enclosing 50/68/90/95% of flux for CO isotopologues and mm continuum, measured at native resolution and after convolution with 0.1–0.4 arcsec beams. For N2H+, the peak radius of the azimuthally averaged intensity profile is provided.

## Requirements

- Python 3
- numpy, scipy, astropy, pandas, matplotlib
- [emcee](https://emcee.readthedocs.io/)
- [corner](https://corner.readthedocs.io/) (for plotting)

## Quick Start

See `Fitting_gas_masses_full_disks.ipynb` for a complete example fitting the disk of AA Tau. The basic workflow is:

```python
import pandas as pd
from class_gridfit import DALI_modelgrid_interface, log_probability

# Load the model database
database = pd.read_csv('tables/N2Hp_AGEPRO_database_v6.csv')

# Initialize the grid interface (optionally restrict parameter ranges)
disk = DALI_modelgrid_interface(database, rng_star=[0.9, 3.1], rng_Rc=[15, 120],
                                 rng_mdisk=[1e-4, 0.5], inclinations=[50])

# Prepare flux arrays and interpolators
lines_info = [['13CO', '32'], ['C18O', '32'], ['HN2+', '32'], ['cont', 1100.0]]
disk.make_flux_arrays(lines_info)
disk.make_interpolators(lines_info)

# Run MCMC with emcee
mcmc_args = disk.return_mcmc_args(fluxes, err_fluxes, ['f'] * len(fluxes))
# ... set up emcee sampler with log_probability and mcmc_args ...
```

## Contact

Leon Trapman — leon.trapman@gmail.com

## License

This project is licensed under [CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/).
