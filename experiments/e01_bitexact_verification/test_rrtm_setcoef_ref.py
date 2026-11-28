"""M2: bit-exact validation of the torch ``RRTM_SETCOEF_140GP`` translation.

The Fortran reference harness (``offline_ref/librad_ref.so``) and the torch
implementation are fed identical single-column profiles and the resulting
SETCOEF quantities are compared. Outputs that are defined only in the lower or
upper atmosphere are compared only in the layers where the reference sets them;
other layers are masked out because the Fortran routine leaves those array
elements uninitialized.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_HERE = Path(__file__).resolve().parent
# the directory that holds openifs_radiation and offline_ref: $RAD_ROOT, the parent of this file
# (package layout) or radiation_solver/ of the repository
_PKG_ROOT = next(p for p in (os.environ.get("RAD_ROOT"), _HERE.parent, _HERE.parent.parent / "radiation_solver")
                 if p and (Path(p) / "openifs_radiation").is_dir())
sys.path[:0] = [str(_PKG_ROOT / "offline_ref"), str(_PKG_ROOT)]


# Default OpenIFS test data location used by rrtm_init_140gp (RADRRTM).
_IFS_DATA_ROOT = Path(os.environ.get("IFS_DATA", _HERE.parent.parent.parent / "openifs-48r1" / "ifs-test" / "tests" / "t42"))

from rad_ref import JPINPX, RadRef  # noqa: E402
from openifs_radiation.rrtm_lw.setcoef import rrtm_setcoef_140gp  # noqa: E402


@pytest.fixture
def ifsdata_env():
    """Point the Fortran DATA environment variable at the T42 ifsdata."""
    radrrtm = _IFS_DATA_ROOT / "ifsdata" / "RADRRTM"
    if not radrrtm.exists():
        pytest.skip(f"RADRRTM not found at {radrrtm} -- check T42 test data")
    old = os.environ.get("DATA")
    os.environ["DATA"] = str(_IFS_DATA_ROOT)
    yield
    if old is None:
        os.environ.pop("DATA", None)
    else:
        os.environ["DATA"] = old


@pytest.fixture
def reference(ifsdata_env):
    """Loaded and initialised Fortran reference harness."""
    if not RadRef.is_available():
        pytest.skip("librad_ref.so not built -- run offline_ref/build_ref.sh")
    ref = RadRef()
    istat = ref.init()
    assert istat == 0, f"rad_ref_init returned non-zero status {istat}"
    return ref


def _synthetic_profile(nlev: int) -> tuple[np.ndarray, ...]:
    """Return a simple single-column profile for SETCOEF testing."""
    # Pressure from ~1000 hPa down to ~1 hPa.
    pavel = np.exp(np.linspace(np.log(1000.0), np.log(1.0), nlev))
    # Temperature from 288 K down to 220 K.
    tavel = np.linspace(288.0, 220.0, nlev)
    # Dry-air column and broadened-density column.
    coldry = np.full(nlev, 1.0e24, dtype=np.float64)
    wbrodl = np.full(nlev, 1.0e24, dtype=np.float64)
    # Trace-gas amounts (JPINPX x nlev). Only the first seven slots are used.
    wkl = np.zeros((JPINPX, nlev), dtype=np.float64)
    wkl[0, :] = 1.0e-3  # H2O
    wkl[1, :] = 4.0e-4  # CO2
    wkl[2, :] = 1.0e-5  # O3
    wkl[3, :] = 3.0e-7  # N2O
    wkl[5, :] = 1.8e-6  # CH4
    wkl[6, :] = 2.1e-1  # O2
    return coldry, wbrodl, wkl, pavel, tavel


# Outputs that are defined only in the lower atmosphere by the Fortran routine.
_LOWER_ONLY = {
    "selffrac",
    "indself",
    "rat_h2oo3",
    "rat_h2oo3_1",
    "rat_h2on2o",
    "rat_h2on2o_1",
    "rat_h2och4",
    "rat_h2och4_1",
    "rat_n2oco2",
    "rat_n2oco2_1",
}
# Outputs that are defined only in the upper atmosphere.
_UPPER_ONLY = {
    "rat_o3co2",
    "rat_o3co2_1",
}

# All per-layer floating outputs that are produced by SETCOEF.
_FLOAT_KEYS = [
    "colbrd",
    "fac00",
    "fac01",
    "fac10",
    "fac11",
    "forfac",
    "forfrac",
    "colh2o",
    "colco2",
    "colo3",
    "coln2o",
    "colch4",
    "colo2",
    "co2mult",
    "selffac",
    "selffrac",
    "scaleminor",
    "scaleminorn2",
    "minorfrac",
    "rat_h2oco2",
    "rat_h2oco2_1",
    "rat_h2oo3",
    "rat_h2oo3_1",
    "rat_h2on2o",
    "rat_h2on2o_1",
    "rat_h2och4",
    "rat_h2och4_1",
    "rat_n2oco2",
    "rat_n2oco2_1",
    "rat_o3co2",
    "rat_o3co2_1",
]

# Integer per-layer outputs.
_INT_KEYS = ["jp", "jt", "jt1", "indfor", "indself", "indminor"]


def _compare_outputs(out_ref: dict, out_t: dict, lower_mask: np.ndarray) -> None:
    """Compare reference and torch SETCOEF outputs, masking branch-only fields."""
    upper_mask = ~lower_mask

    # Integer arrays must match exactly where they are defined.
    for key in _INT_KEYS:
        ref_arr = np.asarray(out_ref[key], dtype=np.int64)
        t_arr = out_t[key].cpu().numpy().reshape(ref_arr.shape).astype(np.int64)
        if key in _LOWER_ONLY:
            np.testing.assert_array_equal(
                ref_arr[lower_mask], t_arr[lower_mask], err_msg=f"{key} mismatch (lower only)"
            )
        elif key in _UPPER_ONLY:
            np.testing.assert_array_equal(
                ref_arr[upper_mask], t_arr[upper_mask], err_msg=f"{key} mismatch (upper only)"
            )
        else:
            np.testing.assert_array_equal(ref_arr, t_arr, err_msg=f"{key} mismatch")

    # Floating arrays agree to within a few ULP (the only source of residual
    # disagreement is libm log implementation differences between torch and the
    # Fortran reference; the arithmetic itself is identical).
    for key in _FLOAT_KEYS:
        ref_arr = np.asarray(out_ref[key], dtype=np.float64)
        t_arr = out_t[key].cpu().numpy().reshape(ref_arr.shape)
        if key in _LOWER_ONLY:
            mask = lower_mask
        elif key in _UPPER_ONLY:
            mask = upper_mask
        else:
            mask = np.ones_like(lower_mask, dtype=bool)
        if not mask.any():
            continue
        np.testing.assert_allclose(
            ref_arr[mask],
            t_arr[mask],
            rtol=1.0e-13,
            atol=1.0e-15,
            err_msg=f"{key} mismatch",
        )

    # Per-column scalar bookkeeping.
    assert out_ref["laytrop"] == int(out_t["laytrop"].item()), "laytrop mismatch"
    assert out_ref["layswtch"] == int(out_t["layswtch"].item()), "layswtch mismatch"
    assert out_ref["laylow"] == int(out_t["laylow"].item()), "laylow mismatch"


def test_setcoef_bitexact_single_column(reference):
    """Torch SETCOEF matches the Fortran reference for a single column."""
    nlev = 137
    coldry, wbrodl, wkl_f, pavel, tavel = _synthetic_profile(nlev)

    out_ref = reference.setcoef(nlev, coldry, wbrodl, wkl_f, pavel, tavel)

    # Convert to OpenIFS torch layout: (nlev, nlon) with nlon=1, wkl last axis.
    pavel_t = torch.from_numpy(pavel)[:, None]
    tavel_t = torch.from_numpy(tavel)[:, None]
    coldry_t = torch.from_numpy(coldry)[:, None]
    wbrodl_t = torch.from_numpy(wbrodl)[:, None]
    wkl_t = torch.from_numpy(wkl_f.T)[:, None, :]  # (nlev, 1, JPINPX)

    out_t = rrtm_setcoef_140gp(pavel_t, tavel_t, coldry_t, wbrodl_t, wkl_t)

    lower_mask = np.log(pavel) > 4.56
    _compare_outputs(out_ref, out_t, lower_mask)


def test_setcoef_bitexact_batched(reference):
    """Batched torch SETCOEF matches several independent Fortran columns."""
    nlev = 137
    nlon = 3

    # Build a batch of columns with the same pressure/temperature but different
    # trace-gas amounts to exercise the batching.
    coldry_1, wbrodl_1, wkl_f, pavel, tavel = _synthetic_profile(nlev)
    pavel_b = np.repeat(pavel[:, None], nlon, axis=1)
    tavel_b = np.repeat(tavel[:, None], nlon, axis=1)
    coldry_b = np.repeat(coldry_1[:, None], nlon, axis=1)
    wbrodl_b = np.repeat(wbrodl_1[:, None], nlon, axis=1)
    wkl_b = np.repeat(wkl_f.T[:, None, :], nlon, axis=1)  # (nlev, nlon, JPINPX)

    # Perturb the gas amounts column by column so the results are not trivially
    # identical across the batch.
    for c in range(nlon):
        wkl_b[:, c, 0] *= 1.0 + 0.1 * c  # H2O
        wkl_b[:, c, 1] *= 1.0 + 0.05 * c  # CO2

    pavel_t = torch.from_numpy(pavel_b)
    tavel_t = torch.from_numpy(tavel_b)
    coldry_t = torch.from_numpy(coldry_b)
    wbrodl_t = torch.from_numpy(wbrodl_b)
    wkl_t = torch.from_numpy(wkl_b)

    out_t = rrtm_setcoef_140gp(pavel_t, tavel_t, coldry_t, wbrodl_t, wkl_t)

    lower_mask = np.log(pavel) > 4.56

    for c in range(nlon):
        out_ref = reference.setcoef(nlev, coldry_b[:, c], wbrodl_b[:, c], wkl_b[:, c, :].T, pavel_b[:, c], tavel_b[:, c])
        out_c = {k: v[:, c] if v.dim() == 2 else v for k, v in out_t.items()}
        # scalars are 1-D tensors of length nlon.
        out_c["laytrop"] = out_t["laytrop"][c]
        out_c["layswtch"] = out_t["layswtch"][c]
        out_c["laylow"] = out_t["laylow"][c]
        _compare_outputs(out_ref, out_c, lower_mask)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
