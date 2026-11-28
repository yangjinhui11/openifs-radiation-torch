"""SWNI bit-exact validation: torch port vs offline Fortran reference.

Validates the near-IR solver ``SWNI`` (swni.F90, NSW=6 bands 4-6) against
``libsw_ref.so``. swni uses an inverse-Laplace grey-gas absorption approach
(PAKI) with a JABS=1,2 double loop — fundamentally different from sw1s.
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


def _build_inputs(nlon=3, nlev=12, seed=23):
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
    pwv    = torch.from_numpy(rng.uniform(1e-4, 0.02, (nlon, nlev)).astype(np.float64))
    pqs    = torch.from_numpy(rng.uniform(1e-4, 0.03, (nlon, nlev)).astype(np.float64))
    pud = torch.zeros(nlon, 5, nlev + 1, dtype=dt)
    pud[:, 0, 1:] = torch.from_numpy(rng.uniform(0.0, 1.0, (nlon, nlev)).astype(np.float64))
    pud[:, 1, 1:] = torch.from_numpy(rng.uniform(0.0, 0.5, (nlon, nlev)).astype(np.float64))
    pud[:, 3, 1:] = pud[:, 0, 1:] * 0.5
    pud[:, 4, 1:] = pud[:, 0, 1:] * 0.5
    mu0 = torch.from_numpy(rng.uniform(0.3, 0.95, (nlon,)).astype(np.float64))
    psec = 1.0 / mu0
    # paki (nlon,2,6): nonzero for bands 4-6
    paki = torch.zeros(nlon, 2, 6, dtype=dt)
    paki[:, :, 3:] = torch.from_numpy(rng.uniform(0.001, 0.1, (nlon, 2, 3)).astype(np.float64))
    # pclear/pcld from the cloud fractions with the overlap logic of swu
    # (NOVLP=1), from the top of the column downwards; every array stays
    # top-down, so the cloud fraction and the optical properties of a layer
    # refer to the same layer.
    _REPSEC = 1.0e-12
    zclear = torch.ones(nlon, dtype=dt); zcloud = torch.zeros(nlon, dtype=dt)
    for jk in range(nlev):
        pc = pcldsw[:, jk]
        zic = 1.0 / (1.0 - torch.clamp(zcloud, max=1.0 - _REPSEC))
        zclear = zclear * (1.0 - torch.maximum(pc, zcloud)) * zic
        zcloud = pc
    pclear = zclear
    zicloud = torch.where(pclear < 1.0 - _REPSEC, 1.0 / (1.0 - pclear.clamp(max=1.0 - _REPSEC)), torch.zeros_like(pclear))
    pcld = (pcldsw * zicloud.unsqueeze(1)).clamp(0.0, 1.0)
    return dict(nlon=nlon, nlev=nlev, paer=paer, palbd=palbd, palbp=palbp,
                pcg=pcg, pomega=pomega, ptau=ptau, pcld=pcld, pclear=pclear,
                pdsig=pdsig, poz=poz, pud=pud, prmu=mu0, psec=psec,
                paki=paki, pwv=pwv, pqs=pqs)


@pytest.fixture(scope="module")
def sw_ref():
    r = SwRef(); assert r.init() == 0
    return r


# The fluxes of the two implementations differ by a few units in the last
# place on these inputs.  The albedos for diffuse and for parallel radiation
# are drawn independently, so the test also checks that the port uses each of
# them where swni.F90 does.
_TOL = 1e-12


@pytest.mark.skipif(_SKIP is not None, reason=_SKIP or "")
@pytest.mark.parametrize("knu", [4, 5, 6])
def test_swni_bitexact(sw_ref, knu):
    """swni fluxes (PFDOWN/PFUP/PCDOWN/PCUP) must match Fortran to round-off."""
    from openifs_radiation.classic_sw.swni import swni as torch_swni
    tdir = _PKG_ROOT / "openifs_radiation" / "rrtm_lw" / "tables"
    rray = torch.from_numpy(np.load(str(tdir / "sw_rray.npy"))).to(torch.float64)
    rsun = torch.from_numpy(np.load(str(tdir / "sw_rsun.npy"))).to(torch.float64)
    prof = _build_inputs(nlon=3, nlev=12)
    out_t = torch_swni(
        knu, prof["paer"], prof["paki"], prof["palbd"], prof["palbp"], prof["pcg"],
        prof["pcld"], prof["pclear"], prof["pdsig"], prof["pomega"],
        prof["poz"], prof["prmu"], prof["psec"], prof["ptau"], prof["pud"],
        prof["pwv"], prof["pqs"], rray, rsun)
    # Fortran: POZ, PUD, PDSIG, PCLD and the cloud optical properties arrive
    # bottom-up; PAER, PWV and PQS arrive top-down. The torch arrays are all
    # top-down.
    paer_f = prof["paer"].numpy(); paki_f = prof["paki"].numpy()
    pcg_f = np.asfortranarray(prof["pcg"].numpy()[:, :, ::-1])
    pomega_f = np.asfortranarray(prof["pomega"].numpy()[:, :, ::-1])
    ptau_f = np.asfortranarray(prof["ptau"].numpy()[:, :, ::-1])
    pcld_f = np.asfortranarray(prof["pcld"].numpy()[:, ::-1])
    pdsig_f = np.asfortranarray(prof["pdsig"].numpy()[:, ::-1])
    poz_f = np.asfortranarray(prof["poz"].numpy()[:, ::-1])
    pud_f = np.asfortranarray(prof["pud"].numpy()[:, :, ::-1])
    pwv_f = np.ascontiguousarray(prof["pwv"].numpy())
    pqs_f = np.ascontiguousarray(prof["pqs"].numpy())
    out_f = sw_ref.swni(knu, 1, paer_f, paki_f, prof["palbd"].numpy(),
                        prof["palbp"].numpy(), pcg_f, pcld_f,
                        prof["pclear"].numpy(), pdsig_f, pomega_f,
                        poz_f, prof["prmu"].numpy(), prof["psec"].numpy(),
                        ptau_f, pud_f, pwv_f, pqs_f)
    worst = 0.0
    for key in ("pfdown", "pfup", "pcdown", "pcup"):
        t = out_t[key].numpy(); f = np.asarray(out_f[key])
        assert np.isfinite(f).all(), f"band{knu} {key}: Fortran produced non-finite fluxes"
        md = float(np.abs(t - f).max())
        worst = max(worst, md)
        if md > _TOL:
            print(f"  band{knu} {key}: max|Δ|={md:.3e}  FAIL")
            print(f"    torch[0,:4]: {t[0,:4]}")
            print(f"    fort[0,:4]:  {f[0,:4]}")
    print(f"  band{knu} worst max|Δ| = {worst:.3e}")
    assert worst < _TOL, f"band{knu} swni worst max|Δ|={worst:.3e}"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
