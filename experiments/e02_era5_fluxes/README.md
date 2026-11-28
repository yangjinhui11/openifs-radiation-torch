# ERA5 input and clear-sky fluxes (paper, Sections 3 and 4)

| File | Content | Result |
| --- | --- | --- |
| `prepare_era5.sh` | builds the ERA5 input file from GRIB with CDO (0.25° latitude by 1° longitude, 137 levels); see `data/README.md` | `era5_20240101_00_r360x720.nc` |
| `gen_fig1_profiles.py` | state, clear-sky shortwave and longwave fluxes and heating rates of the four columns at 180°E (60°N, 45°N, equator, 60°S) | `multi_region_fluxes_v2.json` |
| `gen_fig2_verification.py` | six-band shortwave flux profiles of the four columns against the Fortran band solvers | `fig2_sw_profiles_v2.json` |
| `gen_global_sw.py` | clear-sky shortwave fluxes on all 259,200 columns of the grid | `global_sw_maps.npz`, `global_sw_maps_summary.json` |

The scripts take the path of the ERA5 file as their first argument (default
`ERA5_NC_DEFAULT` in `experiments/era5_common.py`) and write to `$RAD_OUT`.
They use the shared runners in `experiments/rad_runners.py`, which hold the
configuration of the paper (one albedo of 0.15, aerosol optical depth 1e-5,
CO2 348 ppmv, exact clear sky by default). The figures are drawn by
`experiments/plot_all_v2.py`.

The files `gen_data.py`, `generate_fig1_multi*.py`, `generate_global_map.py`,
`plot_figure*.py` and the `*.json` files without `_v2` belong to the first
submission and are superseded.
