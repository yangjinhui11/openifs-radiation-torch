# Longwave maps and cloud radiative effect (paper, Section 4)

`gen_cloudy_global.py` runs both schemes on the 2,700-column ERA5 subsample
(every 12th latitude and every 8th longitude), clear and with the ERA5 cloud
fields; the cloud optical properties are those of the scheme. Results:
`results_v2/cloudy_lw_global.npz` and `cloudy_lw_global_summary.json`. They
give the clear-sky longwave maps (`fig4` in `experiments/plot_all_v2.py`) and
the cloud radiative effect, cloudy minus clear flux with downward fluxes
positive (`fig5`).

`BUGFIX_LW_FLUXDOWN.md` records the corrections of the downward longwave flux
profile in the solver.

The script takes the path of the ERA5 input file as its first argument
(default `ERA5_NC_DEFAULT` in `experiments/era5_common.py`), needs a GPU and
writes to `$RAD_OUT`.
