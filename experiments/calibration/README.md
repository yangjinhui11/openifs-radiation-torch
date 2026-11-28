# Parameter calibration experiments (paper, Section 7)

`run_calibration_v2.py {1,2,3}` runs the three controlled-recovery experiments
of the paper with the differentiable shortwave scheme and L-BFGS:

1. surface albedo, 32 clear-sky columns (truth 0.30, start 0.10), with a
   grid search for comparison;
2. surface albedo and a column-uniform cloud fraction, 16 columns with a
   fixed random cloud optical thickness (truth 0.25 and 0.60);
3. six per-band scaling factors of the cloud optical thickness, 16 columns
   (truth 1.3, 0.8, 1.1, 0.9, 1.2, 0.85).

The target fluxes are computed with the true parameters, so the recovery can
be judged exactly. Results are written to `$RAD_OUT`:
`calibration_results_v2.json`, `calibration2d_results_v2.json`,
`calibration6d_results_v2.json` and (per-column flux residuals of Experiment 2)
`flux_residual_v2.json`; copies are in `results_v2/`. `experiments/plot_all_v2.py`
draws `fig11` (calibration) and `fig12` (flux residuals) from them.

The script needs a GPU and the ERA5 input file (`data/README.md`).
