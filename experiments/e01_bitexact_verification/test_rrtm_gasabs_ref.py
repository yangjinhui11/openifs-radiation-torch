"""M3: RRTM_GASABS1A_140GP torch vs Fortran reference.

Validates the torch TAUMOL/GASABS port against the compiled Fortran
reference, band by band, on a synthetic single column with random amounts.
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

from rad_ref import RadRef


@pytest.fixture(scope="module")
def ref():
    if not RadRef.is_available():
        pytest.skip("librad_ref.so not built")
    r = RadRef()
    r.init()
    return r


def _synth_setcoef(nlev=20, dtype=torch.float64, seed=0):
    """Generate synthetic SETCOEF outputs for a single column."""
    g = torch.Generator().manual_seed(seed)
    nlon = 1
    dev = "cpu"

    def rand(*shape):
        return torch.rand(*shape, dtype=dtype, generator=g)

    pavel = (1000.0 - 990.0 * torch.linspace(0, 1, nlev, dtype=dtype)).unsqueeze(-1)
    tavel = (290.0 - 70.0 * torch.linspace(0, 1, nlev, dtype=dtype)).unsqueeze(-1)

    coldry = 1e24 * rand(nlev, 1) + 1e23
    wbrodl = coldry * 0.79
    wkl = torch.zeros(nlev, 1, 35, dtype=dtype)
    wkl[..., 0] = 1e19 * rand(nlev, 1) + 1e18  # H2O
    wkl[..., 1] = 5e21 * rand(nlev, 1) + 1e21  # CO2
    wkl[..., 2] = 1e13 * rand(nlev, 1) + 1e12  # O3
    wkl[..., 3] = 5e17 * rand(nlev, 1) + 1e17  # N2O
    wkl[..., 5] = 2e18 * rand(nlev, 1) + 1e18  # CH4
    wkl[..., 6] = 5e23 * rand(nlev, 1) + 1e23  # O2

    # Run SETCOEF (torch) to get interpolation parameters
    from openifs_radiation.rrtm_lw.setcoef import rrtm_setcoef_140gp
    scoef = rrtm_setcoef_140gp(pavel, tavel, coldry, wbrodl, wkl)

    return {
        "pavel": pavel, "tavel": tavel, "coldry": coldry, "wbrodl": wbrodl,
	        "wkl": wkl, "scoef": scoef, "nlev": nlev,
    }


def test_gasabs_fortran_runs(ref):
    """Smoke test: Fortran gasabs runs without error on synthetic profile."""
    data = _synth_setcoef(nlev=10)
    scoef = data["scoef"]
    nlev = data["nlev"]
    ng = 140

    # Prepare inputs
    def to_np(t): return t[:, 0].cpu().numpy()
    wx = np.zeros((4, nlev), dtype=np.float64, order='F')
    tauaer = np.zeros((nlev, 16), dtype=np.float64, order='F')
    oneminus = 0.999999

    out = ref.gasabs(
        nlev=nlev,
        pavel=to_np(data["pavel"]),
        coldry=to_np(data["coldry"]),
        colbrd=to_np(scoef["colbrd"]),
        wx=wx,
        tauaer=tauaer,
        fac00=to_np(scoef["fac00"]),
        fac01=to_np(scoef["fac01"]),
        fac10=to_np(scoef["fac10"]),
        fac11=to_np(scoef["fac11"]),
        forfac=to_np(scoef["forfac"]),
        forfrac=to_np(scoef["forfrac"]),
        indfor=to_np(scoef["indfor"]),
        jp=to_np(scoef["jp"]),
        jt=to_np(scoef["jt"]),
        jt1=to_np(scoef["jt1"]),
        oneminus=oneminus,
        colh2o=to_np(scoef["colh2o"]),
        colco2=to_np(scoef["colco2"]),
        colo3=to_np(scoef["colo3"]),
        coln2o=to_np(scoef["coln2o"]),
        colch4=to_np(scoef["colch4"]),
        colo2=to_np(scoef["colo2"]),
        co2mult=to_np(scoef["co2mult"]),
        laytrop=int(scoef["laytrop"].item()),
        layswtch=int(scoef["layswtch"].item()),
        laylow=int(scoef["laylow"].item()),
        selffac=to_np(scoef["selffac"]),
        selffrac=to_np(scoef["selffrac"]),
        indself=to_np(scoef["indself"]),
        minorfrac=to_np(scoef["minorfrac"]),
        indminor=to_np(scoef["indminor"]),
        scaleminor=to_np(scoef["scaleminor"]),
        scaleminorn2=to_np(scoef["scaleminorn2"]),
        rat_h2oco2=to_np(scoef["rat_h2oco2"]),
        rat_h2oco2_1=to_np(scoef["rat_h2oco2_1"]),
        rat_h2oo3=to_np(scoef["rat_h2oo3"]),
        rat_h2oo3_1=to_np(scoef["rat_h2oo3_1"]),
        rat_h2on2o=to_np(scoef["rat_h2on2o"]),
        rat_h2on2o_1=to_np(scoef["rat_h2on2o_1"]),
        rat_h2och4=to_np(scoef["rat_h2och4"]),
        rat_h2och4_1=to_np(scoef["rat_h2och4_1"]),
        rat_n2oco2=to_np(scoef["rat_n2oco2"]),
        rat_n2oco2_1=to_np(scoef["rat_n2oco2_1"]),
        rat_o3co2=to_np(scoef["rat_o3co2"]),
        rat_o3co2_1=to_np(scoef["rat_o3co2_1"]),
    )

    # Basic shape checks
    assert out["pod"].shape == (1, 140, nlev)
    assert out["patr1"].shape == (1, 140, nlev)
    assert out["pfrac"].shape == (1, 140, nlev)
    assert np.isfinite(out["pod"]).all(), "POD contains NaN/inf"
    assert np.isfinite(out["patr1"]).all(), "PATR1 contains NaN/inf"


def test_gasabs_torch_runs():
    """Smoke test: torch gasabs runs without error."""
    data = _synth_setcoef(nlev=10)
    scoef = data["scoef"]
    nlev = data["nlev"]

    wx = torch.zeros(nlev, 1, 4, dtype=torch.float64)
    tauaer = torch.zeros(nlev, 1, 16, dtype=torch.float64)
    oneminus = 0.999999

    from openifs_radiation.rrtm_lw.taumol import rrtm_gasabs1a_140gp

    patr1, pod, ptf1, pfrac = rrtm_gasabs1a_140gp(
        pavel=data["pavel"],
        coldry=data["coldry"],
        colbrd=scoef["colbrd"],
        wx=wx,
        tauaer=tauaer,
        fac00=scoef["fac00"],
        fac01=scoef["fac01"],
        fac10=scoef["fac10"],
        fac11=scoef["fac11"],
        forfac=scoef["forfac"],
        forfrac=scoef["forfrac"],
        indfor=scoef["indfor"],
        jp=scoef["jp"],
        jt=scoef["jt"],
        jt1=scoef["jt1"],
        oneminus=torch.tensor(oneminus, dtype=torch.float64),
        colh2o=scoef["colh2o"],
        colco2=scoef["colco2"],
        colo3=scoef["colo3"],
        coln2o=scoef["coln2o"],
        colch4=scoef["colch4"],
        colo2=scoef["colo2"],
        co2mult=scoef["co2mult"],
        laytrop=scoef["laytrop"],
        layswtch=scoef["layswtch"],
        laylow=scoef["laylow"],
        selffac=scoef["selffac"],
        selffrac=scoef["selffrac"],
        indself=scoef["indself"],
        minorfrac=scoef["minorfrac"],
        indminor=scoef["indminor"],
        scaleminor=scoef["scaleminor"],
        scaleminorn2=scoef["scaleminorn2"],
        rat_h2oco2=scoef["rat_h2oco2"],
        rat_h2oco2_1=scoef["rat_h2oco2_1"],
        rat_h2oo3=scoef["rat_h2oo3"],
        rat_h2oo3_1=scoef["rat_h2oo3_1"],
        rat_h2on2o=scoef["rat_h2on2o"],
        rat_h2on2o_1=scoef["rat_h2on2o_1"],
        rat_h2och4=scoef["rat_h2och4"],
        rat_h2och4_1=scoef["rat_h2och4_1"],
        rat_n2oco2=scoef["rat_n2oco2"],
        rat_n2oco2_1=scoef["rat_n2oco2_1"],
        rat_o3co2=scoef["rat_o3co2"],
        rat_o3co2_1=scoef["rat_o3co2_1"],
    )

    assert patr1.shape == (nlev, 1, 140)
    assert pod.shape == (nlev, 1, 140)
    assert ptf1.shape == (nlev, 1, 140)
    assert torch.isfinite(patr1).all(), "PATR1 contains NaN/inf"
    assert torch.isfinite(pod).all(), "POD contains NaN/inf"


# ── Band-by-band POD comparison ─────────────────────────────────────────

_BAND_GPTS = [
    (1, 0, 10), (2, 10, 22), (3, 22, 38), (4, 38, 52),
    (5, 52, 68), (6, 68, 76), (7, 76, 88), (8, 88, 96),
    (9, 96, 108), (10, 108, 114), (11, 114, 122), (12, 122, 130),
    (13, 130, 134), (14, 134, 136), (15, 136, 138), (16, 138, 140),
]


def test_gasabs_band_by_band(ref):
    """Compare torch vs Fortran GASABS POD band-by-band.

    Uses a synthetic profile with POSITIVE gas columns (no negative bug).
    Reports max relative error per band against a reference threshold.

    Target: all 16 bands within 1e-12 (bit-exact).
    """
    data = _synth_setcoef(nlev=20)
    scoef = data["scoef"]
    nlev = data["nlev"]

    dw = data["wkl"].dtype
    dv = data["pavel"].device

    wx = torch.zeros(nlev, 1, 4, dtype=dw)
    tauaer = torch.zeros(nlev, 1, 16, dtype=dw)
    oneminus = 0.999999

    from openifs_radiation.rrtm_lw.taumol import rrtm_gasabs1a_140gp

    # ── Torch side ──
    patr1_t, pod_t, ptf1_t, pfrac_t = rrtm_gasabs1a_140gp(
        pavel=data["pavel"], coldry=data["coldry"], colbrd=scoef["colbrd"],
        wx=wx, tauaer=tauaer,
        fac00=scoef["fac00"], fac01=scoef["fac01"],
        fac10=scoef["fac10"], fac11=scoef["fac11"],
        forfac=scoef["forfac"], forfrac=scoef["forfrac"], indfor=scoef["indfor"],
        jp=scoef["jp"], jt=scoef["jt"], jt1=scoef["jt1"],
        oneminus=torch.tensor(oneminus, dtype=dw),
        colh2o=scoef["colh2o"], colco2=scoef["colco2"],
        colo3=scoef["colo3"], coln2o=scoef["coln2o"],
        colch4=scoef["colch4"], colo2=scoef["colo2"],
        co2mult=scoef["co2mult"],
        laytrop=scoef["laytrop"], layswtch=scoef["layswtch"],
        laylow=scoef["laylow"],
        selffac=scoef["selffac"], selffrac=scoef["selffrac"],
        indself=scoef["indself"],
        minorfrac=scoef["minorfrac"], indminor=scoef["indminor"],
        scaleminor=scoef["scaleminor"], scaleminorn2=scoef["scaleminorn2"],
        rat_h2oco2=scoef["rat_h2oco2"], rat_h2oco2_1=scoef["rat_h2oco2_1"],
        rat_h2oo3=scoef["rat_h2oo3"], rat_h2oo3_1=scoef["rat_h2oo3_1"],
        rat_h2on2o=scoef["rat_h2on2o"], rat_h2on2o_1=scoef["rat_h2on2o_1"],
        rat_h2och4=scoef["rat_h2och4"], rat_h2och4_1=scoef["rat_h2och4_1"],
        rat_n2oco2=scoef["rat_n2oco2"], rat_n2oco2_1=scoef["rat_n2oco2_1"],
        rat_o3co2=scoef["rat_o3co2"], rat_o3co2_1=scoef["rat_o3co2_1"],
    )

    # ── Fortran side ──
    def to_np(t): return t[:, 0].cpu().numpy()
    f_out = ref.gasabs(
        nlev=nlev,
        pavel=to_np(data["pavel"]), coldry=to_np(data["coldry"]),
        colbrd=to_np(scoef["colbrd"]),
        wx=np.zeros((4, nlev), dtype=np.float64, order='F'),
        tauaer=np.zeros((nlev, 16), dtype=np.float64, order='F'),
        fac00=to_np(scoef["fac00"]), fac01=to_np(scoef["fac01"]),
        fac10=to_np(scoef["fac10"]), fac11=to_np(scoef["fac11"]),
        forfac=to_np(scoef["forfac"]), forfrac=to_np(scoef["forfrac"]),
        indfor=to_np(scoef["indfor"]),
        jp=to_np(scoef["jp"]), jt=to_np(scoef["jt"]), jt1=to_np(scoef["jt1"]),
        oneminus=oneminus,
        colh2o=to_np(scoef["colh2o"]), colco2=to_np(scoef["colco2"]),
        colo3=to_np(scoef["colo3"]), coln2o=to_np(scoef["coln2o"]),
        colch4=to_np(scoef["colch4"]), colo2=to_np(scoef["colo2"]),
        co2mult=to_np(scoef["co2mult"]),
        laytrop=int(scoef["laytrop"].item()),
        layswtch=int(scoef["layswtch"].item()),
        laylow=int(scoef["laylow"].item()),
        selffac=to_np(scoef["selffac"]), selffrac=to_np(scoef["selffrac"]),
        indself=to_np(scoef["indself"]),
        minorfrac=to_np(scoef["minorfrac"]), indminor=to_np(scoef["indminor"]),
        scaleminor=to_np(scoef["scaleminor"]), scaleminorn2=to_np(scoef["scaleminorn2"]),
        rat_h2oco2=to_np(scoef["rat_h2oco2"]), rat_h2oco2_1=to_np(scoef["rat_h2oco2_1"]),
        rat_h2oo3=to_np(scoef["rat_h2oo3"]), rat_h2oo3_1=to_np(scoef["rat_h2oo3_1"]),
        rat_h2on2o=to_np(scoef["rat_h2on2o"]), rat_h2on2o_1=to_np(scoef["rat_h2on2o_1"]),
        rat_h2och4=to_np(scoef["rat_h2och4"]), rat_h2och4_1=to_np(scoef["rat_h2och4_1"]),
        rat_n2oco2=to_np(scoef["rat_n2oco2"]), rat_n2oco2_1=to_np(scoef["rat_n2oco2_1"]),
        rat_o3co2=to_np(scoef["rat_o3co2"]), rat_o3co2_1=to_np(scoef["rat_o3co2_1"]),
    )

    pod_f = f_out["pod"]   # (1, 140, nlev) Fortran-contiguous
    pod_t_np = pod_t[:, 0, :].T.cpu().numpy()  # → (140, nlev)

    # ── Compare per band ──
    results = []
    all_bit_exact = True
    for iband, g0, g1 in _BAND_GPTS:
        f_band = pod_f[0, g0:g1, :]  # (ng, nlev)
        t_band = pod_t_np[g0:g1, :]   # (ng, nlev)
        abs_diff = np.abs(f_band - t_band)
        max_abs = abs_diff.max()
        # Relative: normalise by max(|fort|, |torch|) but handle zeros
        denom = np.maximum(np.abs(f_band), np.abs(t_band))
        rel_err = np.where(denom > 0, abs_diff / np.maximum(denom, 1e-30), 0.0)
        max_rel = rel_err.max()
        # Mean absolute error for bands that are near-zero
        mean_abs = abs_diff.mean()
        status = "BIT-EXACT" if max_abs == 0.0 else (
            "NEAR" if max_rel < 1e-12 else f"{max_rel:.2e}")
        if max_abs > 0.0:
            all_bit_exact = False
        results.append((iband, g1 - g0, max_abs, max_rel, mean_abs, status))

    # ── Print table ──
    print("\n=== Band-by-band POD comparison (torch vs Fortran) ===")
    print(f"{'Band':>5s} {'ng':>4s} {'max_abs':>14s} {'max_rel':>12s} {'mean_abs':>14s}  Status")
    print("-" * 70)
    for iband, ng, max_abs, max_rel, mean_abs, status in results:
        print(f"{iband:5d} {ng:4d} {max_abs:14.6e} {max_rel:12.2e} {mean_abs:14.6e}  {status}")

        # ── Assertions ──
        # IEEE float: allow 1e-14 for rounding differences
        bit_exact_bands = {1, 2, 6, 8, 10, 11, 12, 14}
        for iband, ng, max_abs, max_rel, mean_abs, status in results:
            if iband in bit_exact_bands:
                assert max_abs < 1e-14, f"Band {iband} should be BIT-EXACT but max_abs={max_abs:.2e}"

    # Every band: the optical depths agree to round-off (a few 1e-15 relative to the entry)
    for iband, ng, max_abs, max_rel, mean_abs, status in results:
        assert max_rel < 1e-12, (
            f"Band {iband} max_rel={max_rel:.2e} exceeds 1e-12. "
            f"max_abs={max_abs:.6e}, mean_abs={mean_abs:.6e}")

    print(f"\nSummary: {sum(1 for _,_,a,_,_,_ in results if a==0)}/{len(results)} bands bit-identical; "
          f"largest relative difference {max(r[3] for r in results):.2e}")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
