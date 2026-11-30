# openifs-radiation-torch

A differentiable PyTorch reformulation of the two radiation schemes that ECMWF OpenIFS 48r1 runs when ecRad is switched off (`LECSRAD = .FALSE.`): the six-band shortwave scheme that goes back to Fouquart and Bonnel (1980) and Morcrette (1991), and the 16-band RRTM-G longwave scheme (Mlawer et al., 1997; Iacono et al., 2008).

Every Fortran routine is rewritten as double-precision tensor operations that follow the original arithmetic operation by operation. The schemes can therefore be evaluated for batches of atmospheric columns on a GPU and differentiated by automatic differentiation. Nothing is trained and no coefficient is fitted: this is the same scheme in another language, not a machine-learning emulator.

## Agreement with the Fortran code

Compared with the unmodified OpenIFS 48r1 routines, called through a shared library:

- Shortwave fluxes agree to within 2e-8 W m-2 and longwave fluxes to within 7e-13 W m-2 at every level of 2,700 ERA5 columns, in clear sky and with ERA5 clouds; that is round-off for both schemes.
- The single routines agree to within a few 1e-13 (shortwave, in units of the incident flux) and 2e-14 (longwave, relative), on random inputs and on ERA5 columns.
- The shortwave derivatives agree with central finite differences to relative errors of 1e-11 to 1e-7, and so does the longwave derivative with respect to the surface skin temperature.
- The longwave scheme reads the layer absorptivity of every g-point from a table with 5001 entries, which makes its flux a step function of every argument that enters an optical depth. The reformulation keeps the table in the forward pass, so that its fluxes are those of the Fortran code, and differentiates in the backward pass the function that the table tabulates; the longwave derivatives with respect to temperature, humidity, gases and cloud properties are therefore exact to the resolution of the table, a few per cent (Sections 2.9 and 6.2 of the paper).

The comparisons are in `experiments/e01_bitexact_verification/` (Table 2 of the paper); `test_lw_gradients.py` there checks that the gradients of the longwave chain are finite for every input, in clear and in cloudy sky, and compares them with finite differences. `test_radina_driver.py` there checks `radina.py`, the model's radiation interface, against the formulas of the Fortran interface (zenith angle, CO2 unit, in-cloud condensate, half-level temperature) and against the two schemes run separately.

## Repository structure

```
radiation_solver/
  openifs_radiation/
    classic_sw/        shortwave: SWU, SWTT, SWTT1, SWUVO3, SWDE, SWCLR, SWR, SW1S, SWNI
    rrtm_lw/           longwave: ECRT, SETCOEF, GASABS (16 bands), RTRN1A; tables
    radina.py          the model's radiation interface (radina.F90 and the input preparation of radlsw.F90): prepares the inputs of both schemes and returns the fluxes in the convention of the model
  offline_ref/         Fortran reference: BIND(C) wrappers, build script and README
experiments/
  run_all_v2.sh        regenerates every result of the paper
  plot_all_v2.py       draws the ten manuscript figures (and writes the medians of Figure 9 to the result directory)
  era5_common.py, rad_runners.py, path_config.py, plot_style.py   shared helpers
  e01_bitexact_verification/   comparisons with the Fortran routines; kernel tests
  e02_era5_fluxes/             ERA5 input, flux profiles, clear-sky shortwave maps
  fig4_global_gradients/       longwave maps and cloud radiative effect
  e03_gradient_sensitivity/    derivatives against finite differences, sensitivity maps
  calibration/                 three parameter-calibration experiments
  perf_benchmark/              run times on GPU and on one CPU core
  */results_v2/                result files the figures and the numbers of the paper are built from
paper_figure/                  manuscript figures (PDF and PNG)
presentation/                  lecture notes (HTML)
data/                          notes on the ERA5 input
```

## Use

```python
import torch
from openifs_radiation.classic_sw.driver import sw_solver
from openifs_radiation.rrtm_lw.driver import rrtm_rrtm_140gp
from openifs_radiation.rrtm_lw.ecrt import RadLSWInputs

fd = sw_solver(p_half=..., temp=..., q_h2o=..., q_co2_vmr=..., mu0=..., albd=..., albp=..., ...)   # torch tensors
out = rrtm_rrtm_140gp(RadLSWInputs(...), novlp=1)
out["flux_up"].sum().backward()
```

`albd` is the surface albedo for diffuse radiation and `albp` the albedo for parallel (direct) radiation; the scheme uses the two in different places. Arrays are top-down (index 0 at the top of the atmosphere) at this interface.

## Running the tests

```bash
pytest experiments/e01_bitexact_verification
```

The comparisons with the Fortran routines need the reference libraries; they are skipped when these are not built. Building them requires an OpenIFS 48r1 source tree; see `radiation_solver/offline_ref/README.md`.

## Reproducing the paper

1. Download the ERA5 analysis of 1 January 2024, 00 UTC, on 137 model levels from the Copernicus Climate Data Store and build the input file with `experiments/e02_era5_fluxes/prepare_era5.sh` (CDO; 0.25° latitude by 1° longitude, 720 by 360 columns).
2. Set `ERA5_NC_DEFAULT` in `experiments/era5_common.py` to that file.
3. `bash experiments/run_all_v2.sh` runs the experiments on three GPUs (edit the device numbers in the script), `python3 plot_all_v2.py` draws the figures. Set `RAD_ROOT` to the directory that holds `openifs_radiation` and `offline_ref`, `RAD_OUT` to the result directory and `LD_LIBRARY_PATH` to the reference libraries.

## Performance

On one NVIDIA A100 (80 GB), in eager mode, the shortwave scheme takes 4.7 s for the 8,192 columns of a T42 grid and the longwave scheme 1.1 s (137 levels); the Fortran shortwave code needs 4.0 s for the same columns on one processor core, and for 131,072 columns the GPU is 12 times faster than one core. A fixed overhead of about 4.6 s per call dominates for small numbers of columns.

## Dependencies

Python >= 3.10, PyTorch >= 2.0 (CUDA recommended), NumPy, Matplotlib, netCDF4, cartopy (maps); CDO for the ERA5 input; gfortran and an OpenIFS 48r1 source tree for the reference library.

## License

- OpenIFS source code: ECMWF OpenIFS License (not part of this repository)
- PyTorch reformulation and experiment scripts: MIT License
- ERA5 data: Copernicus Climate Data Store (Hersbach et al., 2020)

## Contact

Yang Jinhui — National University of Defense Technology, Changsha, China
Corresponding author: Zhao Juan — zhaojuan@nudt.edu.cn
