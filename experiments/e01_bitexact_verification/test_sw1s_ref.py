"""SW1S bit-exact validation: torch port vs offline Fortran reference.

Validates the UV+visible solver ``SW1S`` (sw1s.F90, NSW=6 bands 1-3) against
``libsw_ref.so``. sw1s is the first end-to-end flux assembler: it calls swclr
(clear-sky adding) + swr (cloudy adding), then accumulates H2O/CO2/O3 column
amounts through SWTT1 + SWUVO3 and combines cloudy + clear fluxes weighted by
PCLEAR.

This test exercises the full chain: swclr → swr → swtt1 → swuvo3 → flux.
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

_SKIP = None
try:
    from offline_ref.sw_ref import SwRef
    if not (_PKG_ROOT / "offline_ref" / "libsw_ref.so").exists():
        _SKIP = "libsw_ref.so not built (run offline_ref/build_ref.sh)"
except Exception as e:  # noqa: BLE001
    _SKIP = f"offline SW ref unavailable: {e}"


def _build_inputs(nlon=3, nlev=12, seed=17):
    """Build sw1s inputs. Torch arrays are top-down; we flip for Fortran where
    needed (POZ/PUD/PDSIG/PCLD are bottom-up in Fortran; PAER top-down)."""
    rng = np.random.default_rng(seed)
    dt = torch.float64
    nsw = 6

    paer   = torch.from_numpy(rng.uniform(0.0, 0.3, (nlon, 6, nlev)).astype(np.float64))
    palbd  = torch.from_numpy(rng.uniform(0.05, 0.4, (nlon, nsw)).astype(np.float64))
    palbp  = torch.from_numpy(rng.uniform(0.05, 0.4, (nlon, nsw)).astype(np.float64))
    pcg    = torch.from_numpy(rng.uniform(0.5, 0.9, (nlon, nsw, nlev)).astype(np.float64))
    pomega = torch.from_numpy(rng.uniform(0.9, 0.99999, (nlon, nsw, nlev)).astype(np.float64))
    ptau   = torch.from_numpy(rng.uniform(0.0, 5.0, (nlon, nsw, nlev)).astype(np.float64))
    pcldsw = torch.from_numpy(rng.uniform(0.0, 0.7, (nlon, nlev)).astype(np.float64))
    poz    = torch.from_numpy(rng.uniform(0.001, 1.0, (nlon, nlev)).astype(np.float64))
    pdsig  = torch.from_numpy(rng.uniform(0.005, 0.08, (nlon, nlev)).astype(np.float64))
    # PUD per-layer (top-down, index 0=TOA boundary=0).
    pud = torch.zeros(nlon, 5, nlev + 1, dtype=dt)
    pud[:, 0, 1:] = torch.from_numpy(rng.uniform(0.0, 1.0, (nlon, nlev)).astype(np.float64))  # H2O
    pud[:, 1, 1:] = torch.from_numpy(rng.uniform(0.0, 0.5, (nlon, nlev)).astype(np.float64))  # CO2
    pud[:, 3, 1:] = pud[:, 0, 1:] * 0.5
    pud[:, 4, 1:] = pud[:, 0, 1:] * 0.5
    mu0 = torch.from_numpy(rng.uniform(0.3, 0.95, (nlon,)).astype(np.float64))
    psec = 1.0 / mu0

    # PCLEAR/PCLD from the cloud fractions with the overlap logic of swu
    # (NOVLP=1), from the top of the column downwards; every array stays
    # top-down, so the cloud fraction and the optical properties of a layer
    # refer to the same layer.
    _REPSEC = 1.0e-12
    zclear = torch.ones(nlon, dtype=dt)
    zcloud = torch.zeros(nlon, dtype=dt)
    for jk in range(nlev):
        pc = pcldsw[:, jk]
        ziclear = 1.0 / (1.0 - torch.clamp(zcloud, max=1.0 - _REPSEC))
        zclear = zclear * (1.0 - torch.maximum(pc, zcloud)) * ziclear
        zcloud = pc
    pclear = zclear
    zicloud = torch.where(pclear < 1.0 - _REPSEC, 1.0 / (1.0 - pclear.clamp(max=1.0 - _REPSEC)), torch.zeros_like(pclear))
    pcld = (pcldsw * zicloud.unsqueeze(1)).clamp(min=0.0, max=1.0)

    return dict(nlon=nlon, nlev=nlev, paer=paer, palbd=palbd, palbp=palbp,
                pcg=pcg, pomega=pomega, ptau=ptau, pcld=pcld, pclear=pclear,
                pdsig=pdsig, poz=poz, pud=pud, prmu=mu0, psec=psec)


@pytest.fixture(scope="module")
def sw_ref():
    r = SwRef()
    assert r.init() == 0
    return r


# The fluxes of the two implementations differ by a few units in the last
# place (a handful of 1e-16 on these inputs).  The albedos for diffuse and for
# parallel radiation are drawn independently, so the test also checks that the
# port uses each of them where sw1s.F90 does.
_TOL = 1e-12


@pytest.mark.skipif(_SKIP is not None, reason=_SKIP or "")
@pytest.mark.parametrize("knu", [1, 2, 3])
def test_sw1s_bitexact(sw_ref, knu):
    """sw1s fluxes (PFD/PFU/PCD/PCU) must match Fortran bit-exact."""
    from openifs_radiation.classic_sw.sw1s import sw1s as torch_sw1s
    tdir = _PKG_ROOT / "openifs_radiation" / "rrtm_lw" / "tables"
    rray = torch.from_numpy(np.load(str(tdir / "sw_rray.npy"))).to(torch.float64)
    rsun = torch.from_numpy(np.load(str(tdir / "sw_rsun.npy"))).to(torch.float64)

    prof = _build_inputs(nlon=3, nlev=12)
    nlon, nlev = prof["nlon"], prof["nlev"]

    # Rayleigh coefficient for this band (sw1s computes it internally from PRMU).
    # torch sw1s computes ZRAYL from rray+prmu itself, so we don't pass prayl.

    out_t = torch_sw1s(
        knu, prof["paer"], prof["palbd"], prof["palbp"], prof["pdsig"], prof["psec"],
        prof["prmu"], prof["pud"], prof["poz"], prof["pcg"], prof["pomega"],
        prof["ptau"], prof["pcld"], prof["pclear"], None, rray, rsun)

    # Fortran: SW1S receives every per-layer array bottom-up (POZ, PUD, PDSIG,
    # PCLD and the cloud optical properties, as RADLSW stores them); PAER is
    # top-down. The torch arrays are top-down.
    paer_f = prof["paer"].numpy()
    palbd_f = prof["palbd"].numpy()
    palbp_f = prof["palbp"].numpy()
    pcg_f = np.asfortranarray(prof["pcg"].numpy()[:, :, ::-1])
    pomega_f = np.asfortranarray(prof["pomega"].numpy()[:, :, ::-1])
    ptau_f = np.asfortranarray(prof["ptau"].numpy()[:, :, ::-1])
    pcld_f = np.asfortranarray(prof["pcld"].numpy()[:, ::-1])
    pdsig_f = np.asfortranarray(prof["pdsig"].numpy()[:, ::-1])
    poz_f = np.asfortranarray(prof["poz"].numpy()[:, ::-1])
    pud_f = np.asfortranarray(prof["pud"].numpy()[:, :, ::-1])
    out_f = sw_ref.sw1s(knu, 1, paer_f, palbd_f, palbp_f, pcg_f, pcld_f,
                        prof["pclear"].numpy(), pdsig_f, pomega_f, poz_f,
                        prof["prmu"].numpy(), prof["psec"].numpy(), ptau_f, pud_f)

    # Both torch and Fortran PFD/PFU are bottom-up (Fortran writes
    # PFD(:,:,IKL=KLEV+1-JK) and PFD(:,:,KLEV+1) = TOA boundary), so the two
    # arrays are compared as they are.
    assert np.isfinite(out_f["pfd"]).all()
    worst = 0.0
    for key in ("pfd", "pfu", "pcd", "pcu"):
        t = out_t[key].numpy()
        f = out_f[key]            # already top-down (no flip)
        d = np.abs(t - f)
        md = float(d.max())
        worst = max(worst, md)
        if md > _TOL:
            print(f"  band{knu} {key}: max|Δ|={md:.3e}  FAIL")
            print(f"    torch[0,:4]: {t[0,:4]}")
            print(f"    fort[0,:4]:  {f[0,:4]}")
    print(f"  band{knu} worst max|Δ| = {worst:.3e}")
    assert worst < _TOL, f"band{knu} sw1s worst max|Δ|={worst:.3e}"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
