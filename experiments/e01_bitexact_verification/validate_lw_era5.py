#!/usr/bin/env python3
"""Torch-versus-Fortran comparison of the longwave chain on ERA5 columns.

The unmodified OpenIFS 48r1 kernels (ECRT, SETCOEF, GASABS, RTRN1A) are run
through ``librad_ref.so`` column by column on the same inputs as the torch
chain (mass mixing ratios for the trace gases, ERA5 ozone and humidity), for
clear sky and for the ERA5 cloud fields with the scheme's cloud optical
thickness.  Every entry of the upward and downward flux profiles is compared
(W m-2, top of the atmosphere first), and for two clear columns the outputs of
each of the four stages are compared as well.  The whole chain is then run
for the 2,700-column subsample used in the manuscript (every level, clear sky
and ERA5 clouds); set LW_SKIP_SUBSAMPLE=1 to skip that part.

Output: ``$RAD_OUT/lw_validation_era5.json``.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE.parent / "fig4_global_gradients"))
sys.path.insert(0, str(_HERE))
from path_config import setup_paths  # noqa: E402

setup_paths()
from offline_ref.rad_ref import RadRef  # noqa: E402
from era5_common import ERA5_NC_DEFAULT, load_era5  # noqa: E402
from gen_cloudy_global import cloud_optics  # noqa: E402
from rad_runners import CH4_MMR, CO2_MMR, N2O_MMR, SURFACE_ALBEDO, run_lw  # noqa: E402
from openifs_radiation.rrtm_lw.driver import rrtm_rrtm_140gp  # noqa: E402
from openifs_radiation.rrtm_lw.ecrt import RadLSWInputs, prepare_rrtm_profile  # noqa: E402
from openifs_radiation.rrtm_lw.setcoef import rrtm_setcoef_140gp  # noqa: E402
from openifs_radiation.rrtm_lw.taumol import rrtm_gasabs1a_140gp  # noqa: E402

FLUX_SCALE = np.pi * 2.0e4            # RRTM radiance units -> W m-2
ONEMINUS = 1.0 - 1.0e-6               # as the OpenIFS driver passes it to the gas-absorption routine
COLUMNS = [("75N", 660), ("60N", 600), ("45N", 540), ("20N", 440), ("EQ", 360), ("20S", 280), ("60S", 120), ("75S", 60)]
STAGED = ("60N", "EQ")                 # clear-sky columns used for the per-stage comparison
SUBSAMPLE_LAT, SUBSAMPLE_LON = np.arange(0, 720, 12), np.arange(0, 360, 8)   # 2,700 columns, as in the manuscript
# SETCOEF quantities that the Fortran computes in one part of the column only
LOWER_ONLY = ("selffrac", "indself", "rat_h2oo3", "rat_h2oo3_1", "rat_h2on2o", "rat_h2on2o_1", "rat_h2och4", "rat_h2och4_1",
              "rat_n2oco2", "rat_n2oco2_1")
UPPER_ONLY = ("rat_o3co2", "rat_o3co2_1")


def _r(a, shape):
    return np.asfortranarray(np.asarray(a, dtype=np.float64).reshape(shape))


def diff(t, f):
    t, f = np.asarray(t, dtype=np.float64), np.asarray(f, dtype=np.float64)
    ok = np.isfinite(t) & np.isfinite(f)
    if not ok.any():
        return dict(max_abs=None, n_torch_nonfinite=int((~np.isfinite(t)).sum()), n_fortran_nonfinite=int((~np.isfinite(f)).sum()))
    d = np.abs(t[ok] - f[ok]); scale = np.abs(f[ok]).max()
    return dict(max_abs=float(d.max()), max_rel=float(d.max() / scale) if scale > 0 else None,
                n_torch_nonfinite=int((~np.isfinite(t)).sum()), n_fortran_nonfinite=int((~np.isfinite(f)).sum()),
                n_diff=int((d > 0).sum()), n=int(d.size))


def pair(t, f, nlev):
    """Bring a torch (nlev, 1, ...) and a Fortran (nlev, ...), (..., nlev) or (nlev,) array to the same order."""
    tn = np.squeeze(np.atleast_1d(t.detach().cpu().numpy()).astype(np.float64))
    fn = np.squeeze(np.atleast_1d(np.asarray(f)).astype(np.float64))
    if fn.ndim > 1 and fn.shape[-1] == nlev and fn.shape[0] != nlev:
        fn = fn.T
    if tn.ndim > 1 and tn.shape[-1] == nlev and tn.shape[0] != nlev:
        tn = tn.T
    return np.atleast_1d(tn), np.atleast_1d(fn)


def fortran_chain(ref, c):
    """Single top-down column ``c`` through the Fortran kernels; returns the stages and top-down fluxes in W m-2."""
    nlev = c["nlev"]
    ec = ref.ecrt(
        nlev=nlev, novlp=1, paph=_r(c["p_half"], (1, nlev + 1)), pap=_r(c["p_full"], (1, nlev)), pth=_r(c["pth"], (1, nlev + 1)),
        pt=_r(c["T"], (1, nlev)), pts=np.array([c["ts"]]), pemis=np.array([0.98]), pemiw=np.array([0.95]),
        pq=_r(c["Q"], (1, nlev)), pco2=_r(np.full(nlev, CO2_MMR), (1, nlev)), pch4=_r(np.full(nlev, CH4_MMR), (1, nlev)),
        pn2o=_r(np.full(nlev, N2O_MMR), (1, nlev)), pno2=_r(np.zeros(nlev), (1, nlev)), pc11=_r(np.zeros(nlev), (1, nlev)),
        pc12=_r(np.zeros(nlev), (1, nlev)), pc22=_r(np.zeros(nlev), (1, nlev)), pcl4=_r(np.zeros(nlev), (1, nlev)),
        pozn=_r(c["O3"], (1, nlev)),
        # ECRT returns the other profile arrays bottom-up, so the cloud arrays go in bottom-up as well
        pcldf=_r(c["cc"][::-1], (1, nlev)), ptaucld=_r(c["tau"][::-1], (1, nlev, 16)),
        praer=np.zeros((6, 6)))
    sc = ref.setcoef(nlev=nlev, coldry=ec["coldry"], wbrodl=ec["wbrodl"], wkl=ec["wkl"], pavel=ec["pavel"], tavel=ec["tavel"])
    ga = ref.gasabs(nlev=nlev, pavel=ec["pavel"], coldry=ec["coldry"], colbrd=sc["colbrd"], wx=ec["wx"], tauaer=ec["tauaer"],
                    fac00=sc["fac00"], fac01=sc["fac01"], fac10=sc["fac10"], fac11=sc["fac11"], forfac=sc["forfac"],
                    forfrac=sc["forfrac"], indfor=sc["indfor"], jp=sc["jp"], jt=sc["jt"], jt1=sc["jt1"], oneminus=ONEMINUS,
                    colh2o=sc["colh2o"], colco2=sc["colco2"], colo3=sc["colo3"], coln2o=sc["coln2o"], colch4=sc["colch4"],
                    colo2=sc["colo2"], co2mult=sc["co2mult"], laytrop=sc["laytrop"], layswtch=sc["layswtch"],
                    laylow=sc["laylow"], selffac=sc["selffac"], selffrac=sc["selffrac"], indself=sc["indself"],
                    minorfrac=sc["minorfrac"], indminor=sc["indminor"], scaleminor=sc["scaleminor"],
                    scaleminorn2=sc["scaleminorn2"], rat_h2oco2=sc["rat_h2oco2"], rat_h2oco2_1=sc["rat_h2oco2_1"],
                    rat_h2oo3=sc["rat_h2oo3"], rat_h2oo3_1=sc["rat_h2oo3_1"], rat_h2on2o=sc["rat_h2on2o"],
                    rat_h2on2o_1=sc["rat_h2on2o_1"], rat_h2och4=sc["rat_h2och4"], rat_h2och4_1=sc["rat_h2och4_1"],
                    rat_n2oco2=sc["rat_n2oco2"], rat_n2oco2_1=sc["rat_n2oco2_1"], rat_o3co2=sc["rat_o3co2"],
                    rat_o3co2_1=sc["rat_o3co2_1"])
    nlay = int(ec["nlayers"])
    # the cloud fraction and optical thickness after the ECRT overlap masking, as the torch driver uses them
    cldfrac = np.asarray(ec["cldfrac"]).reshape(-1)
    taucld = np.asarray(ec["taucld"]).reshape(nlay, 16)[None]
    rt = ref.rtrn1a(
        nlev=nlay, istart=1, iend=16, icldlyr=(cldfrac > 1e-6).astype(np.int32), cldfrac=cldfrac, taucld=taucld,
        atr1=ga["patr1"][:, :, :nlay], od=ga["pod"][:, :, :nlay], tf1=ga["ptf1"][:, :, :nlay],
        tavel=ec["tavel"].ravel()[:nlay], tz=ec["tz"].ravel()[:nlay + 1], tbound=float(ec["tbound"]),
        pfrac=ga["pfrac"][:, :, :nlay], semiss=ec["semiss"].reshape(16).copy())
    # the Fortran flux arrays start at the surface; reverse to top-of-atmosphere first
    fluxes = {k: np.asarray(rt[k])[::-1] * FLUX_SCALE for k in ("totuflux", "totdflux", "totufluc", "totdfluc")}
    return ec, sc, ga, fluxes, float(rt["semislw"])


def torch_column(e, i, cf, tau, dev, dt):
    """RadLSWInputs of column ``i`` and the three preparation stages of the torch chain."""
    T, Q, k = e["T"][i:i + 1], e["Q"][i:i + 1], e["nlev"]
    pth = np.empty((1, k + 1)); pth[:, 0] = T[:, 0] - 10.0; pth[:, 1:-1] = 0.5 * (T[:, :-1] + T[:, 1:]); pth[:, -1] = T[:, -1]
    ph = e["p_half"][i:i + 1]
    to = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dt).to(dev)
    inp = RadLSWInputs(
        emis=torch.full((1,), 0.98, dtype=dt, device=dev), emiw=torch.full((1,), 0.95, dtype=dt, device=dev),
        albd=torch.full((1,), SURFACE_ALBEDO, dtype=dt, device=dev), albp=torch.full((1,), SURFACE_ALBEDO, dtype=dt, device=dev),
        pts=to(T[:, -1]), cloud_fraction=to(cf[i:i + 1]).t().contiguous(),
        pap=to(e["p_full"][i:i + 1]).t().contiguous(), paph=to(ph).t().contiguous(),
        pdp=to(e["dp"][i:i + 1]).t().contiguous(), pt=to(T).t().contiguous(), pth=to(pth).t().contiguous(),
        pq=to(Q).t().contiguous(), co2=torch.full((k, 1), CO2_MMR, dtype=dt, device=dev), ch4=torch.full((k, 1), CH4_MMR, dtype=dt, device=dev),
        n2o=torch.full((k, 1), N2O_MMR, dtype=dt, device=dev), no2=torch.zeros((k, 1), dtype=dt, device=dev),
        cfc11=torch.zeros((k, 1), dtype=dt, device=dev), cfc12=torch.zeros((k, 1), dtype=dt, device=dev),
        cfc22=torch.zeros((k, 1), dtype=dt, device=dev), ccl4=torch.zeros((k, 1), dtype=dt, device=dev),
        o3_mmr=to(e["O3"][i:i + 1]).t().contiguous(), aer=None, tau_lw=to(tau[i:i + 1]).permute(1, 0, 2).contiguous(), sw_optics=None)
    prof = prepare_rrtm_profile(inp, novlp=1)
    sc = rrtm_setcoef_140gp(prof.pavel, prof.tavel, prof.coldry, prof.wbrodl, prof.wkl)
    patr1, pod, ptf1, pfrac = rrtm_gasabs1a_140gp(
        prof.pavel, prof.coldry, sc["colbrd"], prof.wx, prof.tauaer, sc["fac00"], sc["fac01"], sc["fac10"], sc["fac11"],
        sc["forfac"], sc["forfrac"], sc["indfor"], sc["jp"], sc["jt"], sc["jt1"], 0.999999,
        sc["colh2o"], sc["colco2"], sc["colo3"], sc["coln2o"], sc["colch4"], sc["colo2"], sc["co2mult"],
        sc["laytrop"], sc["layswtch"], sc["laylow"], sc["selffac"], sc["selffrac"], sc["indself"],
        sc["minorfrac"], sc["indminor"], sc["scaleminor"], sc["scaleminorn2"], sc["rat_h2oco2"], sc["rat_h2oco2_1"],
        sc["rat_h2oo3"], sc["rat_h2oo3_1"], sc["rat_h2on2o"], sc["rat_h2on2o_1"], sc["rat_h2och4"], sc["rat_h2och4_1"],
        sc["rat_n2oco2"], sc["rat_n2oco2_1"], sc["rat_o3co2"], sc["rat_o3co2_1"])
    return inp, prof, sc, dict(patr1=patr1, pod=pod, ptf1=ptf1, pfrac=pfrac)


def staged_diffs(prof, sc, gas, ec, fg, ga):
    nlev = prof.pavel.shape[0]
    out = {}
    for key in ("pavel", "tavel", "coldry", "wbrodl", "wkl", "wx", "tauaer", "pz", "tz", "semiss"):
        if key in ec and hasattr(prof, key):
            tn, fn = pair(getattr(prof, key), ec[key], nlev); out["ecrt." + key] = diff(tn, fn)
    out["ecrt.tbound"] = diff(np.atleast_1d(prof.tbound.detach().cpu().numpy()), np.atleast_1d(ec["tbound"]))
    lt = int(np.asarray(fg["laytrop"]).ravel()[0])          # layers 0..lt-1 (from the surface) belong to the lower atmosphere
    for key in sc:
        if key in fg:
            tn, fn = pair(sc[key], fg[key], nlev)
            if key in LOWER_ONLY or key in UPPER_ONLY:       # undefined in the Fortran outside its part of the column
                sel = slice(0, lt) if key in LOWER_ONLY else slice(lt, nlev)
                tn, fn = tn[sel], fn[sel]
            out["setcoef." + key] = dict(diff(tn, fn), dtype=str(sc[key].dtype).replace("torch.", ""))
    for key in ("patr1", "pod", "ptf1", "pfrac"):
        tn, fn = pair(gas[key], ga[key], nlev); out["gasabs." + key] = diff(tn, fn)
    return out


def subsample_check(ref, nc_path, dev, dt):
    """Whole chain on the 2,700-column subsample: largest difference per flux, and where."""
    e = load_era5(nc_path, i_lat=np.repeat(SUBSAMPLE_LAT, len(SUBSAMPLE_LON)), i_lon=np.tile(SUBSAMPLE_LON, len(SUBSAMPLE_LAT)))
    co = cloud_optics(e, slice(None), dev, dt)
    ncol, nlev = e["T"].shape
    pth = np.empty((ncol, nlev + 1)); pth[:, 0] = e["T"][:, 0] - 10.0
    pth[:, 1:-1] = 0.5 * (e["T"][:, :-1] + e["T"][:, 1:]); pth[:, -1] = e["T"][:, -1]
    out = dict(ncol=int(ncol), nlev=int(nlev))
    for label, cf, tau in (("clear", np.zeros((ncol, nlev)), np.zeros((ncol, nlev, 16))),
                           ("era5_clouds", e["CC"], co["lw_tau"])):
        t = run_lw(e, slice(None), dev=dev, cloud_fraction=cf, tau_lw=tau)
        worst = dict(olr=0.0, sfc_down=0.0, up=0.0, down=0.0); where = {}
        for i in range(ncol):
            c = dict(nlev=nlev, p_half=e["p_half"][i], p_full=e["p_full"][i], T=e["T"][i], ts=e["T"][i, -1], pth=pth[i],
                     Q=e["Q"][i], O3=e["O3"][i], cc=cf[i], tau=tau[i])
            _, _, _, f, _ = fortran_chain(ref, c)
            d = dict(olr=float(abs(t["olr"][i] - f["totuflux"][0])), sfc_down=float(abs(t["sfc_down"][i] - f["totdflux"][-1])),
                     up=float(np.abs(t["fu"][i] - f["totuflux"]).max()), down=float(np.abs(t["fd"][i] - f["totdflux"]).max()))
            for k, v in d.items():
                if v > worst[k]:
                    worst[k] = v; where[k] = [float(e["lat"][i]), float(e["lon"][i])]
            if (i + 1) % 500 == 0 or i + 1 == ncol:
                print("   subsample %-12s %5d of %d columns: max|d| so far OLR %.2e, sfc down %.2e, up %.2e, down %.2e W m-2" % (
                    label, i + 1, ncol, worst["olr"], worst["sfc_down"], worst["up"], worst["down"]), flush=True)
        out[label] = dict(max_abs_wm2=worst, worst_column_lat_lon=where)
    return out


def rtrn1a_identical_inputs(ref, ec, ga, nlay, dev):
    """RTRN1A in both implementations with the Fortran GASABS outputs as inputs."""
    from openifs_radiation.rrtm_lw.rtrn1a import rrtm_rtrn1a_140gp
    cldfrac = np.asarray(ec["cldfrac"]).reshape(-1)
    taucld = np.asarray(ec["taucld"]).reshape(nlay, 16)[None]
    icld = (cldfrac > 1e-6).astype(np.int32)
    atr1, od, tf1, pfrac = (ga[k][:, :, :nlay] for k in ("patr1", "pod", "ptf1", "pfrac"))
    tavel = ec["tavel"].ravel()[:nlay]; tz = ec["tz"].ravel()[:nlay + 1]
    semiss = ec["semiss"].reshape(16).copy()
    rt = ref.rtrn1a(nlev=nlay, istart=1, iend=16, icldlyr=icld, cldfrac=cldfrac, taucld=taucld, atr1=atr1, od=od, tf1=tf1,
                    tavel=tavel, tz=tz, tbound=float(ec["tbound"]), pfrac=pfrac, semiss=semiss)
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(torch.float64).to(dev)   # the module keeps its tables on the first device it was used with
    out = rrtm_rtrn1a_140gp(nlev=nlay, istart=1, iend=16, icldlyr=torch.from_numpy(icld[None].astype(np.int64)).to(dev),
                            cldfrac=t(cldfrac[None]), taucld=t(taucld), atr1=t(atr1), od=t(od), tf1=t(tf1),
                            tavel=t(tavel[None]), tz=t(tz[None]), tbound=t(np.array([float(ec["tbound"])])), pfrac=t(pfrac),
                            semiss=t(semiss[None]))
    res = {}
    for k in ("totuflux", "totdflux", "totufluc", "totdfluc"):
        f_ = np.asarray(rt[k])[::-1] * FLUX_SCALE          # Fortran arrays start at the surface
        u_ = out[k][0].cpu().numpy() * FLUX_SCALE
        res[k] = dict(max_abs=float(np.abs(f_ - u_).max()), max_rel=float(np.abs(f_ - u_).max() / np.abs(f_).max()),
                      largest=float(np.abs(f_).max()))
    return res


def main():
    nc_path = sys.argv[1] if len(sys.argv) > 1 else ERA5_NC_DEFAULT
    dev, dt = "cuda", torch.float64
    os.environ.setdefault("DATA", os.environ.get("RAD_ROOT", str(_HERE.parent.parent.parent / "radiation_solver")))
    ref = RadRef(); assert ref.init() == 0
    e = load_era5(nc_path, i_lat=np.array([c[1] for c in COLUMNS]), i_lon=np.full(len(COLUMNS), 180))
    co = cloud_optics(e, slice(None), dev, dt)
    nlev = e["nlev"]
    pth = np.empty((len(COLUMNS), nlev + 1)); pth[:, 0] = e["T"][:, 0] - 10.0
    pth[:, 1:-1] = 0.5 * (e["T"][:, :-1] + e["T"][:, 1:]); pth[:, -1] = e["T"][:, -1]
    report = dict(columns=[dict(name=c[0], lat=float(e["lat"][i]), t_sfc=float(e["T"][i, -1])) for i, c in enumerate(COLUMNS)],
                  unit="W m-2", cases={}, stages={}, rtrn1a_identical_inputs={})
    worst_all = 0.0
    for label, cf, tau in (("clear", np.zeros((len(COLUMNS), nlev)), np.zeros((len(COLUMNS), nlev, 16))),
                           ("era5_clouds", e["CC"], co["lw_tau"])):
        t = run_lw(e, slice(None), dev=dev, cloud_fraction=cf, tau_lw=tau)
        res = {}
        for i, (name, _) in enumerate(COLUMNS):
            c = dict(nlev=nlev, p_half=e["p_half"][i], p_full=e["p_full"][i], T=e["T"][i], ts=e["T"][i, -1], pth=pth[i],
                     Q=e["Q"][i], O3=e["O3"][i], cc=cf[i], tau=tau[i])
            ec, fg, ga, f, emis = fortran_chain(ref, c)
            r = dict(olr=diff(t["olr"][i], f["totuflux"][0]), sfc_down=diff(t["sfc_down"][i], f["totdflux"][-1]),
                     up=diff(t["fu"][i], f["totuflux"]), down=diff(t["fd"][i], f["totdflux"]),
                     olr_torch=float(t["olr"][i]), olr_fortran=float(f["totuflux"][0]),
                     sfc_down_torch=float(t["sfc_down"][i]), sfc_down_fortran=float(f["totdflux"][-1]), emissivity=emis)
            res[name] = r
            worst = max(v["max_abs"] or 0 for v in (r["olr"], r["sfc_down"], r["up"], r["down"]))
            worst_all = max(worst_all, worst)
            print("%-12s %-4s OLR torch %.6f fortran %.6f | sfc down torch %.6f fortran %.6f | max|d| over profiles %.3e" % (
                label, name, r["olr_torch"], r["olr_fortran"], r["sfc_down_torch"], r["sfc_down_fortran"], worst), flush=True)
            if label == "clear" and name in STAGED:
                inp, prof, sc, gas = torch_column(e, i, cf, tau, dev, dt)
                sd = staged_diffs(prof, sc, gas, ec, fg, ga)
                report["stages"][name] = sd
                r1 = rtrn1a_identical_inputs(ref, ec, ga, int(ec["nlayers"]), dev)
                report.setdefault("rtrn1a_identical_inputs", {})[name] = r1
                print("     RTRN1A with identical inputs: " + ", ".join("%s %.2e W m-2 (%.2e rel.)" % (k, v["max_abs"], v["max_rel"]) for k, v in r1.items()), flush=True)
                for k, v in sd.items():
                    print("     %-26s max_rel %s  n_diff %s / %s" % (k, "%.2e" % v["max_rel"] if v["max_rel"] is not None else None,
                                                                   v.get("n_diff"), v.get("n")), flush=True)
        report["cases"][label] = res
    if not os.environ.get("LW_SKIP_SUBSAMPLE"):
        report["subsample"] = subsample_check(ref, nc_path, dev, dt)
    out = Path(os.environ.get("RAD_OUT", _HERE)); out.mkdir(parents=True, exist_ok=True)
    (out / "lw_validation_era5.json").write_text(json.dumps(report, indent=1))
    print("max |torch - Fortran| over all columns and levels: %.3e W m-2" % worst_all)
    print("saved", out / "lw_validation_era5.json", flush=True)


if __name__ == "__main__":
    main()
