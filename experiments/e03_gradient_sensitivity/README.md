# Derivatives and sensitivity fields (paper, Section 6)

| File | Content | Result |
| --- | --- | --- |
| `gen_gradient_data_v2.py` | shortwave derivatives of one column (equator, 180°E, μ₀ = 0.5) against central finite differences: convergence with the perturbation, and the temperature derivative at every fifth level | `results_v2/gradient_verification_v2.json` |
| `gen_lw_verification_v2.py` | derivative of the OLR with respect to the surface skin temperature on eight columns from 75°N to 75°S against a central finite difference | `results_v2/lw_gradient_verification_v2.json` |
| `gen_global_gradients_v2.py` | shortwave and longwave sensitivities on the 2,700-column subsample from one backward pass per batch, with a finite-difference check at one column | `results_v2/global_gradients_v2.npz`, `global_sw_lw_full_v2.npz`, `global_gradients_v2_summary.json` |

Each script takes the path of the ERA5 input file as its first argument
(default `ERA5_NC_DEFAULT` in `experiments/era5_common.py`), needs a GPU and
writes to `$RAD_OUT`. The figures are drawn by `experiments/plot_all_v2.py`
(`fig7` for the longwave derivative, `fig8` for the shortwave, `fig9` and
`fig10` for the maps).
