# Longwave downward-flux profile: history of two corrections

Routine: `rrtm_rrtm_140gp` in `openifs_radiation/rrtm_lw/rtrn1a.py`, assembly of
`totdflux` and `totdfluc` (top of the atmosphere first, index 0 = TOA, index `nlev` = surface).

## July 2026: surface value was zero

The downward loop collects, for every layer from the top down, the flux at the
interface below the layer: element `k` of the list is the flux at interface
`k + 1` (counting interfaces from the top, 0 = TOA). A single `torch.flip` was
applied to this list as to the upward one, which put a spurious zero at the
surface.

## 2026-07-28: first correction (still wrong by one interface)

The flip was removed and the value of the last layer was copied into the last
slot. This removed the symptom at the surface, but the profile stayed shifted by
one interface: index 0 held the flux at the first interface below the top instead
of the TOA value (zero), and every following index the flux of the interface
above its own.

## 2026-11-28: second correction (current code)

The Fortran routine leaves `TOTDFLUX(:, 0)` (the TOA) at zero and fills
`TOTDFLUX(:, 1:KLEV)` with the interfaces from the top down to the surface. The
port now does the same:

```python
_zero = torch.zeros(nlon, 1)
stack_down = lambda lst: torch.cat([_zero, torch.stack(lst[:-1], dim=1)], dim=1)
totdflux = stack_down(tdf_list)          # [TOA = 0, interface 1, ..., surface]
totdfluc = stack_down(tdfc_list)
```

## Validation

With this assembly the downward and upward flux profiles of the whole longwave
chain (ECRT, SETCOEF, GASABS, RTRN1A) agree with the unmodified OpenIFS 48r1
routines to within 6.8e-13 W m-2 at every level of 2,700 ERA5 columns, clear sky
and ERA5 clouds (`experiments/e01_bitexact_verification/validate_lw_era5.py`).
The OLR was not affected by either error; the surface downward flux and the
heating rates were.
