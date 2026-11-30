# Longwave maps and cloud radiative effect (paper, Section 4)

`gen_cloudy_global.py` runs both schemes on every column of the ERA5 grid
(720 by 360 = 259,200 columns of 0.25° by 1°), clear and with the ERA5 cloud
fields; `CRE_LAT_STEP` and `CRE_LON_STEP` select a subsample (12 and 8 give
the 60 by 45 columns of about 3° by 8° that the comparisons with the Fortran
code use). The cloud optical properties are those of the scheme. Results:
`results_v2/cloudy_lw_global.npz` and `cloudy_lw_global_summary.json`. They
give the clear-sky longwave maps (`fig4` in `experiments/plot_all_v2.py`) and
the cloud radiative effect, cloudy minus clear flux with downward fluxes
positive (`fig5`). The summary gives the shortwave means over the sunlit
columns and over all columns with the night half at zero.

`BUGFIX_LW_FLUXDOWN.md` records the corrections of the downward longwave flux
profile in the solver.

The script takes the path of the ERA5 input file as its first argument
(default `ERA5_NC_DEFAULT` in `experiments/era5_common.py`), needs a GPU and
writes to `$RAD_OUT`. Columns are processed in batches (`CRE_BATCH`, 16,384
by default).
