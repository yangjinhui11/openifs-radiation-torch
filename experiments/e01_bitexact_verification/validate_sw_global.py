#!/usr/bin/env python3
"""Torch-versus-Fortran comparison of the six shortwave band solvers on the 2,700-column ERA5 subsample.

The unmodified OpenIFS 48r1 band solvers SW1S (bands 1-3) and SWNI (bands
4-6) are called through ``libsw_ref.so`` for the whole subsample at once, with
the inputs the torch port produces (absorber amounts, overlap fractions), for
clear sky, for the ERA5 cloud fields with the optical properties of the
scheme, and for the same clouds with an albedo for parallel radiation
different from the albedo for diffuse radiation.  Every downward and upward
flux at every level of every band is compared, in units of the incident flux
in the band and in W m-2.  The cosine of the zenith angle is clipped at 0.05
so that the night columns, whose fluxes are zero by construction, are run
with a low sun instead.

Output: ``$RAD_OUT/sw_validation_global.json``.
"""
from __future__ import annotations

import ctypes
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
from offline_ref.sw_ref import SwRef  # noqa: E402
from era5_common import ERA5_NC_DEFAULT, load_era5, o3_cm_atm  # noqa: E402
from gen_cloudy_global import cloud_optics  # noqa: E402
from openifs_radiation.classic_sw.driver import _load, _swu, sw_solver  # noqa: E402

PSCT = 1361.0
CO2 = 348e-6
AEROSOL_OD = 1e-5
ALBEDO = 0.15
ALBEDO_DIFFUSE, ALBEDO_PARALLEL = 0.15, 0.30
MU0_FLOOR = 0.05
P = ctypes.POINTER(ctypes.c_double)
fp = lambda a: np.asfortranarray(a, dtype=np.float64).ctypes.data_as(P)
cp = lambda a: np.ascontiguousarray(a, dtype=np.float64).ctypes.data_as(P)


def saturation_specific_humidity(T, p):
    """Saturation specific humidity (kg/kg) as in the IFS routine SATUR_1D."""
    alfa = np.clip((T - 250.16) / 23.0, 0.0, 1.0)
    e_w = 611.21 * np.exp(17.502 * (T - 273.16) / (T - 32.19))
    e_i = 611.21 * np.exp(22.587 * (T - 273.16) / (T + 0.96))
    qs = np.minimum((alfa * e_w + (1.0 - alfa) * e_i) / p, 0.5)
    return qs / (1.0 - 0.6077687 * qs)


def finite(x):
    return None if not np.isfinite(x) else float(x)


def main():
    nc_path = sys.argv[1] if len(sys.argv) > 1 else ERA5_NC_DEFAULT
    dev, dt = "cuda", torch.float64
    _load()
    sw = SwRef(); assert sw.init() == 0
    lib = sw._lib
    lat_i, lon_i = np.arange(0, 720, 12), np.arange(0, 360, 8)
    e = load_era5(nc_path, i_lat=np.repeat(lat_i, len(lon_i)), i_lon=np.tile(lon_i, len(lat_i)), with_clouds=True)
    co = cloud_optics(e, slice(None), dev, dt)
    nlon, nlev = e["T"].shape
    ci = ctypes.c_int
    mu = np.clip(e["mu0"], MU0_FLOOR, 1.0)
    p_half, p_full, T, Q = (torch.from_numpy(np.ascontiguousarray(e[k])).to(dt).to(dev) for k in ("p_half", "p_full", "T", "Q"))
    co2, prmu = torch.full((nlon, nlev), CO2, dtype=dt, device=dev), torch.from_numpy(mu).to(dt).to(dev)
    poz = o3_cm_atm(e["O3"], e["p_half"])
    pqs = saturation_specific_humidity(e["T"], e["p_full"])
    inc = PSCT * mu                                               # incident flux in a band, per column
    cases = [("clear", np.zeros((nlon, nlev)), None, None, None, ALBEDO, ALBEDO),
             ("era5_clouds", e["CC"], co["sw_tau"], co["sw_omega"], co["sw_g"], ALBEDO, ALBEDO),
             ("era5_clouds_two_albedos", e["CC"], co["sw_tau"], co["sw_omega"], co["sw_g"], ALBEDO_DIFFUSE, ALBEDO_PARALLEL)]
    report = dict(ncol=int(nlon), nlev=int(nlev), unit="band units = incident flux in the band", cases={})
    for label, cf, tau, om, gg, a_d, a_p in cases:
        if tau is None:
            tau, om, gg = np.zeros((nlon, 6, nlev)), np.ones((nlon, 6, nlev)), np.zeros((nlon, 6, nlev))
        tau_t, om_t, gg_t = (torch.from_numpy(np.ascontiguousarray(a)).to(dt).to(dev) for a in (tau, om, gg))
        aer = torch.full((nlon, 6, nlev), AEROSOL_OD, dtype=dt, device=dev)
        palbd, palbp = (torch.full((nlon, 6), a, dtype=dt, device=dev) for a in (a_d, a_p))
        # torch: the whole solver
        inp = dict(p_half=p_half, temp=T, q_h2o=Q, q_co2_vmr=co2, mu0=prmu, albd=palbd, albp=palbp,
                   pcldsw=torch.from_numpy(np.ascontiguousarray(cf)).to(dt).to(dev), aer=aer,
                   poz=torch.from_numpy(np.ascontiguousarray(poz)).to(dt).to(dev), pcg=gg_t, pomega=om_t, ptau=tau_t,
                   pqs=torch.from_numpy(np.ascontiguousarray(pqs)).to(dt).to(dev))
        with torch.no_grad():
            out = sw_solver(**inp)
        fd, fu, fcd, fcu = (v.detach().cpu().numpy() for v in (out["fd_band"], out["fu_band"], out["fc_band"], out["fcu_band"]))
        # Fortran: the same inputs (torch SWU supplies the absorber amounts and the overlap fractions)
        with torch.no_grad():
            s = _swu(p_half, p_full, T, Q, co2, None, prmu, pcldsw=inp["pcldsw"])
        g = {k: v.detach().cpu().numpy() for k, v in s.items()}
        tau_n, om_n, gg_n = tau, om, gg                                 # top-down, as the torch solvers take them
        aer_n = aer.detach().cpu().numpy()
        a = dict(paer=fp(aer_n), palbp=fp(np.full((nlon, 6), a_p)), palbd=fp(np.full((nlon, 6), a_d)), paki=fp(g["paki"]),
                 pcg=fp(gg_n[:, :, ::-1]), pcld=fp(g["pcld"][:, ::-1]), pclear=cp(g["pclear"]), pdsig=fp(g["pdsig"][:, ::-1]),
                 pomega=fp(om_n[:, :, ::-1]), poz=fp(poz[:, ::-1]), prmu=cp(g["prmu"]), psec=cp(g["psec"]), ptau=fp(tau_n[:, :, ::-1]),
                 pud=fp(g["pud"][:, :, ::-1]), pwv=fp(np.ascontiguousarray(e["Q"])), pqs=fp(np.ascontiguousarray(pqs)))
        o = {k: np.zeros((nlon, nlev + 1), dtype=np.float64, order="F") for k in ("pfd", "pfu", "pcd", "pcu")}
        op = {k: v.ctypes.data_as(P) for k, v in o.items()}
        o1 = np.zeros(nlon).ctypes.data_as(P)
        res = dict(bands={}, albedo_diffuse=a_d, albedo_parallel=a_p)
        worst_u, worst_w = 0.0, 0.0
        colmax = np.zeros(nlon)                                     # largest difference of a column, band units
        for knu in range(1, 7):
            if knu <= 3:
                lib.rad_ref_sw1s(ci(nlon), ci(nlev), ci(knu), ci(1), a["paer"], a["palbd"], a["palbp"], a["pcg"], a["pcld"], a["pclear"],
                                a["pdsig"], a["pomega"], a["poz"], a["prmu"], a["psec"], a["ptau"], a["pud"],
                                op["pfd"], op["pfu"], op["pcd"], op["pcu"], o1)
            else:
                lib.rad_ref_swni(ci(nlon), ci(nlev), ci(knu), ci(1), a["paer"], a["paki"], a["palbd"], a["palbp"], a["pcg"], a["pcld"],
                                a["pclear"], a["pdsig"], a["pomega"], a["poz"], a["prmu"], a["psec"], a["ptau"], a["pud"],
                                a["pwv"], a["pqs"], op["pfd"], op["pfu"], op["pcd"], op["pcu"], o1)
            band = dict()
            for kt, kf in (("fd", "pfd"), ("fu", "pfu"), ("fcd", "pcd"), ("fcu", "pcu")):
                t = {"fd": fd, "fu": fu, "fcd": fcd, "fcu": fcu}[kt][knu - 1][:, ::-1]     # Fortran order (surface first), W m-2
                f = np.asarray(o[kf]) * inc[:, None]                                    # W m-2
                d = np.abs(t - f)
                band[kt] = dict(max_abs_wm2=finite(d.max()), max_abs_band_units=finite((d / inc[:, None]).max()),
                                largest_flux=finite(np.abs(f).max()))
                worst_w = max(worst_w, band[kt]["max_abs_wm2"]); worst_u = max(worst_u, band[kt]["max_abs_band_units"])
                if kt in ("fd", "fu"):
                    colmax = np.maximum(colmax, (np.abs(t - f) / inc[:, None]).max(axis=1))
            res["bands"][str(knu)] = band
            print("%-23s band %d: max|d| %s W m-2" % (label, knu, "  ".join("%s %.2e" % (k, band[k]["max_abs_wm2"]) for k in band)), flush=True)
        res["max_abs_wm2"], res["max_abs_band_units"] = worst_w, worst_u
        # the clear fraction of the column, below which the round-off of the overlap computation is amplified
        pc = g["pclear"]; i_worst = int(colmax.argmax())
        res["per_column"] = dict(worst_column_lat_lon=[float(e["lat"][i_worst]), float(e["lon"][i_worst])],
                                 worst_column_pclear=float(pc[i_worst]), worst_column_band_units=float(colmax[i_worst]),
                                 min_pclear=float(pc.min()), columns_pclear_below_1em4=int((pc < 1e-4).sum()))
        for thr in (1e-4, 1e-3, 1e-2, 1e-1):
            sel = pc >= thr
            res["per_column"]["max_band_units_pclear_above_%g" % thr] = float(colmax[sel].max()) if sel.any() else None
        print("%-23s worst column %s (clear fraction %.2e); columns with a clear fraction above 1e-4: %.2e band units" % (
            label, res["per_column"]["worst_column_lat_lon"], pc[i_worst], res["per_column"]["max_band_units_pclear_above_0.0001"]), flush=True)
        report["cases"][label] = res
        print("%-23s largest difference over bands, levels and columns: %.3e W m-2 = %.3e band units" % (label, worst_w, worst_u), flush=True)
        del out, inp, s
        torch.cuda.empty_cache()
    out_dir = Path(os.environ.get("RAD_OUT", _HERE)); out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sw_validation_global.json").write_text(json.dumps(report, indent=1))
    print("saved", out_dir / "sw_validation_global.json", flush=True)


if __name__ == "__main__":
    main()
