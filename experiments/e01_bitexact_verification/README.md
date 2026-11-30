# Verification against the Fortran code (paper, Section 3)

Comparisons of the PyTorch reformulation with the unmodified OpenIFS 48r1
routines, which are called through shared libraries (`libsw_ref.so` for the
shortwave, `librad_ref.so` for the longwave). The wrappers and the build
script are in `radiation_solver/offline_ref/`; the compiled libraries and the
OpenIFS sources are not distributed (ECMWF OpenIFS licence).

## Scripts

| File | Content | Result |
| --- | --- | --- |
| `validate_sw_bands_era5.py` | shortwave routines and band solvers on four ERA5 columns in six configurations (clear, aerosol, two albedos, ERA5 clouds, clouds with two albedos, overcast) | `sw_validation_era5.json` |
| `validate_sw_global.py` | the six shortwave band solvers on the 2,700-column ERA5 subsample | `sw_validation_global.json` |
| `validate_lw_era5.py` | longwave routines stage by stage on two columns, RTRN1A with identical inputs, and the whole chain on eight columns and on the 2,700-column subsample | `lw_validation_era5.json` |
| `rebuild_sw_ref.sh` | builds the shortwave reference library in the model's default configuration (`LRAYL = .TRUE.`, security constants set) | |
| `scan_bare_literals.py` | lists real literals without kind suffix in the Fortran sources (they are 4-byte reals in the OpenIFS build) | |
| `test_*.py` | kernel tests on random inputs; tolerances at round-off |
| `test_lw_gradients.py` | gradients of the longwave chain: finite for every input in clear and in cloudy sky; against central finite differences of the scheme for the skin temperature and of the smooth function (transmittance evaluated as the exponential) for the air temperature and the humidity at every level; needs no reference library |
| `test_radina_driver.py` | the radiation interface `radina` (`radina.py`: half-level temperature, curvature-corrected zenith angle, in-cloud condensate and security limits of `radina.F90` and `radlsw.F90`, CO2 as mass mixing ratio) against the formulas of the Fortran interface and against the two schemes run through the shared runners of the experiments; gradients of the interface finite; needs no reference library | |

Run, for example:

```bash
RAD_ROOT=<package root> RAD_OUT=<results> LD_LIBRARY_PATH=<package root>/offline_ref \
  python3 validate_sw_bands_era5.py
pytest test_sw1s_ref.py test_rrtm_gasabs_ref.py        # or the whole directory
```

The tests are skipped when the reference libraries are not built. The test
files find the package root through `RAD_ROOT`, or in the parent directory of
the file (package layout), or in `radiation_solver/` of this repository.

## Conventions of the Fortran routines

The shortwave band solvers and the longwave routines take the per-level
arrays with the surface first, except the aerosol optical depth, the
specific humidity and its saturation value, which start at the top of the
atmosphere. `PALBD` is the albedo for diffuse radiation and `PALBP` that for
parallel radiation. The longwave SETCOEF leaves some quantities undefined
outside their part of the column; the comparison excludes them.
