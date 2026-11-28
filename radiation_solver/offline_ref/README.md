# `offline_ref/` — Fortran reference for the OpenIFS radiation port

This directory is the **validation harness** of the PyTorch port of the OpenIFS 48r1
radiation schemes (`openifs_radiation/`). It wraps the unmodified routines of the
OpenIFS 48r1 source tree (`arpifs/phys_radi/`) in a `BIND(C)` interface, so that the
port can be compared with the upstream arithmetic without any Python code in common
between the two.

What is here:

| File | Content |
| --- | --- |
| `rad_ref.py` | ctypes wrapper around `librad_ref.so`: ECRT, SETCOEF, GASABS, RTRN1A (longwave) |
| `sw_ref.py` | ctypes wrapper around `libsw_ref.so`: SWU, SWTT, SWTT1, SWUVO3, SWDE, SWCLR, SWR, SW1S, SWNI (shortwave) |
| `fortran/rad_ref.F90` | `BIND(C)` wrapper for the longwave routines |
| `fortran/sw_ref.F90` | `BIND(C)` wrapper for the shortwave routines |
| `fortran/sw_yoerad.F90`, `sw_yomct0.F90`, `sw_model_physics_radiation_mod.F90`, `sw_vexp.F90` | minimal stubs of IFS modules that the shortwave routines need |
| `build_ref.sh` | builds `librad_ref.so` |

Compiled libraries (`*.so`), object and module files are not distributed.

## What the build needs

1. **An OpenIFS 48r1 source tree** (registered users obtain it from ECMWF;
   not redistributable). The routines that are compiled are the unmodified files
   `rrtm_ecrt_140gp.F90`, `rrtm_setcoef_140gp.F90`, `rrtm_gasabs1a_140gp.F90`,
   `rrtm_rtrn1a_140gp.F90`, the 16 `rrtm_taumol*.F90`, their table modules and the
   shortwave `sw*.F90` files.
2. **The RRTM-G data files** `ifsdata/RADRRTM` of the OpenIFS test case. The longwave
   initialisation reads `$DATA/ifsdata/RADRRTM`; set `DATA` to a directory that
   contains `ifsdata/`.
3. `build_ref.sh` links against object files of a separately built library of IFS
   support modules (the variable `BRIDGE_DIR` at the top of the script, by default the
   ecRad reference build of the `nhpy_torch` project). Set `OIFS_SRC` and `BRIDGE_DIR`
   to your installation. The shortwave library `libsw_ref.so` is built from the same
   sources with the stubs above in place of the full model modules.

The shortwave library has to be built in the **model's default configuration**, which
two details of the offline build get wrong by default: `LRAYL = .TRUE.` (the
Rayleigh polynomials of `suecrad.F90`, not the constant coefficients) and the
security constants that `suecrad.F90` and `surdi.F90` set at run time
(`REPSC = 1e-4`, `REPSCA = 1e-10`, `REPSCO`, `REPSCQ`, `REPSCT`, `REPSCW`,
`REPLOG`, `REPCLC` = `1e-12`). With them unset, SWNI returns NaN at the top
boundary; with `LRAYL = .FALSE.` the clear-sky fluxes differ by up to 2 %.
`experiments/e01_bitexact_verification/rebuild_sw_ref.sh` shows the corrections.

The reference is compiled **without** promoting default reals to eight bytes, as
the OpenIFS build does for these files; see `_lit4` in
`openifs_radiation/rrtm_lw/taumol.py` for the two places where this matters.

## Use from Python

```python
from offline_ref.rad_ref import RadRef
from offline_ref.sw_ref import SwRef

lw = RadRef(); assert lw.init() == 0      # needs DATA (see above)
sw = SwRef();  assert sw.init() == 0
```

## Tests

The kernel tests (`experiments/e01_bitexact_verification/test_*.py`) compare every
routine of the port with these libraries, on random inputs, with tolerances at
round-off. They are skipped when the libraries are not built. They find the package
root through `RAD_ROOT` if it is set, otherwise `radiation_solver/` of this
repository:

```bash
DATA=/path/to/directory-with-ifsdata pytest experiments/e01_bitexact_verification
```

## Conventions of the Fortran routines

The shortwave band solvers and the longwave routines work with arrays that start at
the surface, except for the aerosol optical depth, the specific humidity and the
saturation specific humidity, which start at the top of the atmosphere. `PALBD` is
the albedo for diffuse radiation and `PALBP` the albedo for parallel radiation; the
wrappers take them in this order.
