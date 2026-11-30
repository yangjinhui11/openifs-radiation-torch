# Derivatives and sensitivity fields (paper, Section 6)

| File | Content | Result |
| --- | --- | --- |
| `gen_gradient_data_v2.py` | shortwave derivatives of one column (equator, 180°E, μ₀ = 0.5) against central finite differences: convergence with the perturbation, and the derivatives with respect to temperature and humidity at every fifth level | `results_v2/gradient_verification_v2.json` |
| `gen_lw_verification_v2.py` | longwave derivatives on eight columns from 75°N to 75°S: skin temperature against a finite difference of the scheme; air temperature and humidity at every fifth level against finite differences of the smooth function (transmittance evaluated as the exponential) and of the tabulated scheme; one step of the tabulated scheme against the Fortran chain | `results_v2/lw_gradient_verification_v2.json` |
| `gen_global_gradients_v2.py` | shortwave and longwave sensitivities on the full ERA5 grid (259,200 columns; `GRAD_LAT_STEP`, `GRAD_LON_STEP` select a subsample) from one backward pass per batch, with a finite-difference check at one column | `results_v2/global_gradients_v2.npz`, `global_gradients_v2_summary.json` |
| `plot_all_v2.py fig9` | besides Figure 9, the medians of its panels (c) and (d) in classes of column water vapour | `results_v2/global_sensitivities_summary.json` |

The longwave scheme reads the layer absorptivity from a table, so its flux is a
step function of the optical depths; what the derivatives of the reformulation
are in this case is stated in the docstring of `gen_lw_verification_v2.py` and
in Section 2.10 of the paper. The finite differences of the tabulated scheme
need a perturbation large enough to average over many steps (1 K, a third of
the humidity) and are averaged over four offsets of the base state.

Each script takes the path of the ERA5 input file as its first argument
(default `ERA5_NC_DEFAULT` in `experiments/era5_common.py`), needs a GPU and
writes to `$RAD_OUT`. The gradients of the full grid are computed in batches
(`GRAD_BATCH`, 4096 columns by default; about 4 GB per 1,000 columns for the
shortwave scheme). The figures are drawn by `experiments/plot_all_v2.py`
(`fig7` for the longwave derivatives, `fig8` for the shortwave, `fig9` for the
sensitivity fields).
