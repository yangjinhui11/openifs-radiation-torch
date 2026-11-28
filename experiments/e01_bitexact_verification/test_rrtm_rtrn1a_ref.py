"""M4: RRTM_RTRN1A_140GP torch vs Fortran reference (clear-sky smoke test)."""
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


def _synth_profile(nlev=20, dtype=torch.float64, seed=0):
    g = torch.Generator().manual_seed(seed)
    nlon = 1
    def r(*s): return torch.rand(*s, dtype=dtype, generator=g)

    tavel = 290. - 70. * torch.linspace(0, 1, nlev, dtype=dtype).unsqueeze(0)
    tz = torch.cat([tavel[:, :1] + 2., (tavel[:, :-1] + tavel[:, 1:]) / 2.,
                    tavel[:, -1:] - 2.], dim=1)
    tbound = tz[:, -1]
    od = 0.01 + 0.1 * r(1, 140, nlev)
    atr1 = 1. - torch.exp(-od)
    tf1 = od / (0.278 + od)
    pfrac = r(1, 140, nlev)
    pfrac = pfrac / pfrac.sum(dim=2, keepdim=True)
    icldlyr = torch.zeros(1, nlev, dtype=torch.int64)
    cldfrac = torch.zeros(1, nlev, dtype=dtype)
    taucld = torch.zeros(1, nlev, 16, dtype=dtype)
    semiss = 0.98 * torch.ones(1, 16, dtype=dtype)
    semiss[:, 5:8] = 0.95

    return {"nlev": nlev, "tavel": tavel, "tz": tz, "tbound": tbound,
            "od": od, "atr1": atr1, "tf1": tf1, "pfrac": pfrac,
            "icldlyr": icldlyr, "cldfrac": cldfrac, "taucld": taucld,
            "semiss": semiss}


def test_rtrn1a_torch_runs():
    """Torch RTRN1A runs on clear-sky synthetic profile."""
    p = _synth_profile(nlev=10)
    from openifs_radiation.rrtm_lw.rtrn1a import rrtm_rtrn1a_140gp
    out = rrtm_rtrn1a_140gp(
        nlev=p["nlev"], istart=1, iend=16,
        icldlyr=p["icldlyr"], cldfrac=p["cldfrac"], taucld=p["taucld"],
        atr1=p["atr1"], od=p["od"], tf1=p["tf1"],
        tavel=p["tavel"], tz=p["tz"], tbound=p["tbound"],
        pfrac=p["pfrac"], semiss=p["semiss"],
    )
    assert out["totufluc"].shape == (1, p["nlev"] + 1)
    assert out["totdfluc"].shape == (1, p["nlev"] + 1)
    assert torch.isfinite(out["totufluc"]).all()
    assert torch.isfinite(out["totdfluc"]).all()
    assert float(out["semislw"]) > 0.9


# ---------------------------------------------------------------------------
# Total-sky (cloudy) bit-exact comparison vs the offline Fortran reference.
# Requires librad_ref.so and RADRRTM data (built via build_ref.sh).
# ---------------------------------------------------------------------------
_SKIP_MSG = None
try:
    from offline_ref.rad_ref import RadRef as _RadRef
    from tools.generate_synthetic_dump import _midlatitude_summer_afgl as _afgl
    if not (Path(__file__).resolve().parent.parent / "offline_ref" / "librad_ref.so").exists():
        _SKIP_MSG = "librad_ref.so not built (run offline_ref/build_ref.sh)"
except Exception as _e:  # noqa: BLE001
    _SKIP_MSG = f"offline ref unavailable: {_e}"


_FLUX_SCALE = 3.141592653589793 * 2.0e4
_MMR = {
    "co2": 348.0e-6 * 44.0095 / 28.9644,
    "ch4": 1.65e-6 * 16.0425 / 28.9644,
    "n2o": 0.306e-6 * 44.0128 / 28.9644,
}


def _profile_afgl(nlev=20):
    p_h, p_f, dp, T_f, T_h, T_s, q, o3 = _afgl(nlev)
    n = nlev
    return {
        "nlev": n, "paph": p_h, "pap": p_f, "pdp": dp, "pth": T_h, "pt": T_f,
        "pts": float(T_s), "pq": q, "ozn": o3,
        "co2": np.full(n, _MMR["co2"]), "ch4": np.full(n, _MMR["ch4"]),
        "n2o": np.full(n, _MMR["n2o"]), "no2": np.zeros(n),
        "c11": np.zeros(n), "c12": np.zeros(n), "c22": np.zeros(n),
        "ccl4": np.zeros(n), "emis": np.array([0.98]), "emiw": np.array([0.95]),
    }


def _run_fortran_gasopt(ref, prof):
    """Run ECRT → SETCOEF → GASABS on the AFGL profile; return gas-optics dict."""
    n = prof["nlev"]

    def to11(a): return np.asfortranarray(np.asarray(a, dtype=np.float64).reshape(1, -1))
    def r1(a, s): return np.asfortranarray(np.asarray(a, dtype=np.float64).reshape(s))

    ecrt = ref.ecrt(
        nlev=n, novlp=1,
        paph=to11(prof["paph"]), pap=to11(prof["pap"]), pth=to11(prof["pth"]), pt=to11(prof["pt"]),
        pts=np.array([prof["pts"]], dtype=np.float64),
        pemis=prof["emis"].astype(np.float64), pemiw=prof["emiw"].astype(np.float64),
        pq=to11(prof["pq"]), pco2=to11(prof["co2"]), pch4=to11(prof["ch4"]), pn2o=to11(prof["n2o"]),
        pno2=to11(prof["no2"]), pc11=to11(prof["c11"]), pc12=to11(prof["c12"]),
        pc22=to11(prof["c22"]), pcl4=to11(prof["ccl4"]), pozn=to11(prof["ozn"]),
        pcldf=r1(np.zeros(n), (1, n)), ptaucld=r1(np.zeros((n, 16)), (1, n, 16)),
        praer=np.eye(6, dtype=np.float64) * 0.0,
    )
    setc = ref.setcoef(nlev=n, coldry=ecrt["coldry"], wbrodl=ecrt["wbrodl"],
                       wkl=ecrt["wkl"], pavel=ecrt["pavel"], tavel=ecrt["tavel"])
    gs = ref.gasabs(
        nlev=n, pavel=ecrt["pavel"], coldry=ecrt["coldry"], colbrd=setc["colbrd"],
        wx=ecrt["wx"], tauaer=ecrt["tauaer"],
        fac00=setc["fac00"], fac01=setc["fac01"], fac10=setc["fac10"], fac11=setc["fac11"],
        forfac=setc["forfac"], forfrac=setc["forfrac"], indfor=setc["indfor"],
        jp=setc["jp"], jt=setc["jt"], jt1=setc["jt1"], oneminus=1.0,
        colh2o=setc["colh2o"], colco2=setc["colco2"], colo3=setc["colo3"],
        coln2o=setc["coln2o"], colch4=setc["colch4"], colo2=setc["colo2"], co2mult=setc["co2mult"],
        laytrop=setc["laytrop"], layswtch=setc["layswtch"], laylow=setc["laylow"],
        selffac=setc["selffac"], selffrac=setc["selffrac"], indself=setc["indself"],
        minorfrac=setc["minorfrac"], indminor=setc["indminor"],
        scaleminor=setc["scaleminor"], scaleminorn2=setc["scaleminorn2"],
        rat_h2oco2=setc["rat_h2oco2"], rat_h2oco2_1=setc["rat_h2oco2_1"],
        rat_h2oo3=setc["rat_h2oo3"], rat_h2oo3_1=setc["rat_h2oo3_1"],
        rat_h2on2o=setc["rat_h2on2o"], rat_h2on2o_1=setc["rat_h2on2o_1"],
        rat_h2och4=setc["rat_h2och4"], rat_h2och4_1=setc["rat_h2och4_1"],
        rat_n2oco2=setc["rat_n2oco2"], rat_n2oco2_1=setc["rat_n2oco2_1"],
        rat_o3co2=setc["rat_o3co2"], rat_o3co2_1=setc["rat_o3co2_1"],
    )
    return ecrt, gs


@pytest.mark.skipif(_SKIP_MSG is not None, reason=_SKIP_MSG or "")
@pytest.mark.parametrize("cloud_layers,cldfracs", [
    # single cloud
    ([10], [0.5]),
    # two adjacent clouds (max-overlap stress)
    ([6, 7], [0.4, 0.4]),
    # three adjacent clouds, non-uniform fraction (ge→lt transition)
    ([5, 6, 7], [0.315, 0.390, 0.373]),
    # contiguous group + isolated cloud (random overlap between groups)
    ([5, 6, 7, 12], [0.315, 0.390, 0.373, 0.5]),
])
def test_rtrn1a_cloudy_bitexact(cloud_layers, cldfracs):
    """Total-sky (cloudy) RTRN1A matches the Fortran reference bit-exact.

    Feeds identical gas-optics + cloud inputs to both implementations and
    compares all-level up/down fluxes. The full max/random overlap logic
    (Phase A/B precompute + dual-stream RT with overlap switching) is
    exercised by the parametrized cloud layouts.
    """
    pkg = Path(__file__).resolve().parent.parent
    if "DATA" not in os.environ:
        os.environ["DATA"] = str(pkg)

    ref = _RadRef()
    assert ref.init() == 0, "rad_ref_init failed"

    prof = _profile_afgl(20)
    ecrt, gs = _run_fortran_gasopt(ref, prof)
    nlay = int(ecrt["nlayers"])

    # Build cloud fields (bottom-up indexing).
    icldlyr = np.zeros(nlay, dtype=np.int32)
    cldfrac = np.zeros(nlay, dtype=np.float64)
    taucld = np.zeros((1, nlay, 16), dtype=np.float64, order="F")
    rng = np.random.default_rng(7)
    for jk, cf in zip(cloud_layers, cldfracs):
        icldlyr[jk] = 1
        cldfrac[jk] = cf
        taucld[0, jk, :] = 1.0 + 2.0 * rng.random(16)

    semiss = ecrt["semiss"].reshape(16).copy()

    # ---- Fortran reference ----
    fort = ref.rtrn1a(
        nlev=nlay, istart=1, iend=16,
        icldlyr=icldlyr, cldfrac=cldfrac, taucld=taucld,
        atr1=gs["patr1"][:, :, :nlay], od=gs["pod"][:, :, :nlay], tf1=gs["ptf1"][:, :, :nlay],
        tavel=ecrt["tavel"].ravel()[:nlay], tz=ecrt["tz"].ravel()[:nlay + 1],
        tbound=float(ecrt["tbound"]), pfrac=gs["pfrac"][:, :, :nlay], semiss=semiss,
    )

    # ---- Torch port (identical inputs) ----
    from openifs_radiation.rrtm_lw.rtrn1a import rrtm_rtrn1a_140gp
    out = rrtm_rtrn1a_140gp(
        nlev=nlay, istart=1, iend=16,
        icldlyr=torch.from_numpy(icldlyr.astype(np.int64)).unsqueeze(0),
        cldfrac=torch.from_numpy(cldfrac).unsqueeze(0),
        taucld=torch.from_numpy(np.ascontiguousarray(taucld[0])).to(torch.float64).unsqueeze(0),
        atr1=torch.from_numpy(np.ascontiguousarray(gs["patr1"][:, :, :nlay])).to(torch.float64),
        od=torch.from_numpy(np.ascontiguousarray(gs["pod"][:, :, :nlay])).to(torch.float64),
        tf1=torch.from_numpy(np.ascontiguousarray(gs["ptf1"][:, :, :nlay])).to(torch.float64),
        tavel=torch.from_numpy(np.ascontiguousarray(ecrt["tavel"].ravel()[:nlay])).to(torch.float64).unsqueeze(0),
        tz=torch.from_numpy(np.ascontiguousarray(ecrt["tz"].ravel()[:nlay + 1])).to(torch.float64).unsqueeze(0),
        tbound=torch.tensor([float(ecrt["tbound"])], dtype=torch.float64),
        pfrac=torch.from_numpy(np.ascontiguousarray(gs["pfrac"][:, :, :nlay])).to(torch.float64),
        semiss=torch.from_numpy(semiss.copy()).to(torch.float64).unsqueeze(0),
    )

    # Fortran arrays are bottom-up (0=sfc); torch is TOA-first (0=TOA).
    f_up = fort["totuflux"] * _FLUX_SCALE
    f_dn = fort["totdflux"] * _FLUX_SCALE
    t_up = out["totuflux"][0].numpy() * _FLUX_SCALE
    t_dn = out["totdflux"][0].numpy() * _FLUX_SCALE

    max_du = float(np.max(np.abs(f_up[::-1] - t_up)))
    max_dd = float(np.max(np.abs(f_dn[::-1] - t_dn)))
    print(f"  clouds={cloud_layers} cf={cldfracs}")
    print(f"    max|Δ| up={max_du:.4e}  dn={max_dd:.4e} W/m²")

    # Round-off: the two implementations accumulate in a different order.
    assert max_du < 1e-10, f"upward flux deviation {max_du:.4e} exceeds 1e-10 W/m²"
    assert max_dd < 1e-10, f"downward flux deviation {max_dd:.4e} exceeds 1e-10 W/m²"

    # total-sky must differ from clear-sky when clouds are present
    f_cu = fort["totufluc"] * _FLUX_SCALE
    t_cu = out["totufluc"][0].numpy() * _FLUX_SCALE
    assert float(np.max(np.abs(f_up[::-1] - f_cu[::-1]))) > 1.0, (
        "total-sky upward flux should differ from clear-sky when clouds present")
    assert not np.allclose(t_up, t_cu, atol=0.5), (
        "torch total-sky should differ from clear-sky when clouds present")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
