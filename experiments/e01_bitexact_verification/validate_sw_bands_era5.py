#!/usr/bin/env python3
"""Torch-versus-Fortran comparison of the shortwave kernels and band solvers on ERA5 columns.

The unmodified OpenIFS 48r1 routines are called through ``libsw_ref.so`` with
exactly the inputs the torch port produces, so that every difference isolates
one routine.  The vertical conventions are those of the Fortran call chain
``radlsw -> sw -> swu -> sw1s/swni -> swclr/swr/swde/swtt/swtt1/swuvo3``:
half-level pressures, temperatures, absorber amounts, sigma thicknesses, cloud
fraction, cloud optical properties, ozone amounts and all solver outputs are
bottom-up (index 0 = surface); aerosol optical thickness, specific humidity
and saturation specific humidity are top-down.  The reference library must be
built with the OpenIFS default Rayleigh formulation (``LRAYL = .TRUE.``, see
``rebuild_sw_ref_lrayl.sh``).

Four daylit ERA5 columns on the 180 degrees E meridian are used (60 N, 45 N,
equator, 60 S).  The kernels are compared on these columns; the band solvers
are compared for clear sky without and with an idealized aerosol layer, for an
overcast layer of optical depth 10, and for the ERA5 cloud fields with the
optical properties of the scheme; clear sky and ERA5 clouds are also run with
an albedo for parallel radiation different from the albedo for diffuse
radiation (0.30 against 0.15), because sw1s.F90 and swni.F90 use the two in
different places.

Output: ``$RAD_OUT/sw_validation_era5.json``.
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
from offline_ref.sw_ref import SwRef  # noqa: E402
from era5_common import ERA5_NC_DEFAULT, load_era5, o3_cm_atm  # noqa: E402
from gen_cloudy_global import cloud_optics  # noqa: E402
from openifs_radiation.classic_sw.driver import _get, _load, _swu, _swu_cumsum_topdown  # noqa: E402
from openifs_radiation.classic_sw.sw1s import sw1s  # noqa: E402
from openifs_radiation.classic_sw.swni import swni  # noqa: E402
from openifs_radiation.classic_sw.swclr import _prayl, swclr  # noqa: E402
from openifs_radiation.classic_sw.swr import swr  # noqa: E402
from openifs_radiation.classic_sw.swtt import swtt, swtt1, swuvo3  # noqa: E402

PSCT = 1361.0
CO2 = 348e-6
ALBEDO = 0.15                                                           # one albedo for diffuse and parallel radiation
ALBEDO_DIFFUSE, ALBEDO_PARALLEL = 0.15, 0.30                               # the two albedos of sw1s.F90 / swni.F90
COLUMNS = [("60N", 600), ("45N", 540), ("EQ", 360), ("60S", 120)]     # latitude indices at 0.25 deg, 180.5 E
AEROSOL_BOD = np.array([0.15, 0.11, 0.09, 0.06, 0.04, 0.03])         # idealized aerosol, band optical depths
AEROSOL_SCALE_PA = 20000.0                                            # exponential vertical distribution


def finite(x):
    return None if x is None or not np.isfinite(x) else float(x)


def diff(t, f):
    """Max absolute and relative (to the largest reference value) difference."""
    t, f = np.asarray(t, dtype=np.float64), np.asarray(f, dtype=np.float64)
    ok = np.isfinite(t) & np.isfinite(f)
    if not ok.any():
        return dict(max_abs=None, max_rel=None, n_torch_nonfinite=int((~np.isfinite(t)).sum()),
                    n_fortran_nonfinite=int((~np.isfinite(f)).sum()))
    d = np.abs(t[ok] - f[ok]); scale = np.abs(f[ok]).max()
    return dict(max_abs=finite(d.max()), max_rel=finite(d.max() / scale) if scale > 0 else None,
                n_torch_nonfinite=int((~np.isfinite(t)).sum()), n_fortran_nonfinite=int((~np.isfinite(f)).sum()))


def saturation_specific_humidity(T, p):
    """Saturation specific humidity (kg/kg) as in the IFS routine SATUR_1D."""
    alfa = np.clip((T - 250.16) / 23.0, 0.0, 1.0)
    e_w = 611.21 * np.exp(17.502 * (T - 273.16) / (T - 32.19))
    e_i = 611.21 * np.exp(22.587 * (T - 273.16) / (T + 0.96))
    qs = np.minimum((alfa * e_w + (1.0 - alfa) * e_i) / p, 0.5)
    return qs / (1.0 - 0.6077687 * qs)


def main():
    nc_path = sys.argv[1] if len(sys.argv) > 1 else ERA5_NC_DEFAULT
    dev, dt = "cuda", torch.float64
    _load()
    ref = SwRef(); assert ref.init() == 0
    rray, rsun = _get("rray", dev), _get("rsun", dev)
    e = load_era5(nc_path, i_lat=np.array([c[1] for c in COLUMNS]), i_lon=np.full(len(COLUMNS), 180))
    nlon, nlev = e["T"].shape
    to = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dt).to(dev)
    cpu = lambda t: t.detach().cpu().numpy()
    poz = o3_cm_atm(e["O3"], e["p_half"])
    pqs = saturation_specific_humidity(e["T"], e["p_full"])
    mu = np.clip(e["mu0"], 0.05, 1.0)
    p_half, p_full, T, Q = (to(e[k]) for k in ("p_half", "p_full", "T", "Q"))
    co2, prmu = torch.full((nlon, nlev), CO2, dtype=dt, device=dev), to(mu)
    palbp = torch.full((nlon, 6), ALBEDO, dtype=dt, device=dev)
    paer_aerosol = to(AEROSOL_BOD[None, :, None] * e["dp"][:, None, :] / AEROSOL_SCALE_PA
                      * np.exp(-(e["p_half"][:, -1:] - e["p_full"])[:, None, :] / AEROSOL_SCALE_PA))
    paer_aerosol = paer_aerosol / paer_aerosol.sum(dim=2, keepdim=True) * to(AEROSOL_BOD)[None, :, None]
    paer_clear = torch.full((nlon, 6, nlev), 1e-5, dtype=dt, device=dev)
    report = dict(columns=[dict(name=c[0], lat=float(e["lat"][i]), lon=float(e["lon"][i]), mu0=float(e["mu0"][i]),
                                t_sfc=float(e["T"][i, -1]), q_sfc=float(e["Q"][i, -1])) for i, c in enumerate(COLUMNS)],
                  kernels={}, solvers={})
    print("columns:", ", ".join("%s mu0 %.3f" % (c["name"], c["mu0"]) for c in report["columns"]), flush=True)

    # ------------------------------------------------------------------ kernels
    out = report["kernels"]
    zero_cf = torch.zeros(nlon, nlev, dtype=dt, device=dev)
    swu_t = _swu(p_half, p_full, T, Q, co2, None, prmu, pcldsw=zero_cf)
    g = {k: cpu(v) for k, v in swu_t.items()}
    swu_f = ref.swu(PSCT, CO2, (e["p_half"] / 100.0)[:, ::-1], e["p_half"][:, -1], mu, e["T"][:, ::-1], e["Q"])
    out["swu"] = dict(pud_h2o=diff(g["pud"][:, 0, 1:][:, ::-1], swu_f["pud"][:, 0, :nlev]),
                      pud_co2=diff(g["pud"][:, 1, 1:][:, ::-1], swu_f["pud"][:, 1, :nlev]),
                      pud_h2o_1=diff(g["pud"][:, 3, 1:][:, ::-1], swu_f["pud"][:, 3, :nlev]),
                      pud_h2o_2=diff(g["pud"][:, 4, 1:][:, ::-1], swu_f["pud"][:, 4, :nlev]),
                      pdsig=diff(g["pdsig"][:, ::-1], swu_f["pdsig"]), psec=diff(g["psec"], swu_f["psec"]),
                      paki=diff(g["paki"], swu_f["paki"]))
    print("swu   ", {k: v["max_abs"] for k, v in out["swu"].items()}, flush=True)

    # transmission functions on the absorber amounts of the four columns
    zud = cpu(_swu_cumsum_topdown(swu_t["pud"]))[:, :, 1:]          # cumulative from the TOA, top-down (nlon,5,nlev)
    flat = lambda a: np.asarray(a).reshape(-1)
    tt = {}
    for knu in range(1, 7):
        if knu <= 3:
            kk = [1, 2, 1, 2]
            pu = np.stack([flat(zud[:, 0] * mu[:, None]), flat(zud[:, 1] * mu[:, None]),
                           flat(zud[:, 0] * 1.66), flat(zud[:, 1] * 1.66)], axis=1)
            pu_o3 = flat(np.cumsum(poz[:, ::-1], axis=1)[:, ::-1] * 1.66)
            tt["swuvo3_band%d" % knu] = diff(cpu(swuvo3(knu, to(pu_o3))), ref.swuvo3(knu, pu_o3))
        else:
            kk = [1, 2, 3, 1, 2, 3]
            zoz = np.cumsum(poz, axis=1)
            pu = np.stack([flat(zud[:, 0] * mu[:, None]), flat(zud[:, 1] * mu[:, None]), flat(zoz * mu[:, None]),
                           flat(zud[:, 0] * 1.66), flat(zud[:, 1] * 1.66), flat(zoz * 1.66)], axis=1)
            zwo3 = flat(np.cumsum(poz[:, ::-1], axis=1)[:, ::-1] * 1.66)
            tt["swtt_o3_band%d" % knu] = diff(cpu(swtt(knu, 3, to(zwo3))), ref.swtt(knu, 3, zwo3))
            # grey-gas effective amounts of the inverse Laplace step, random in the range met in the solvers
            rng = np.random.default_rng(3)
            for jaj in (1, 2):
                pg = rng.uniform(0.0, 5.0, size=(nlon * nlev, 2))
                tt["swtt1_grey%d_band%d" % (jaj, knu)] = diff(cpu(swtt1(knu, 2, [jaj, jaj], to(pg))), ref.swtt1(knu, [jaj, jaj], pg))
        tt["swtt1_main_band%d" % knu] = diff(cpu(swtt1(knu, len(kk), kk, to(pu))), ref.swtt1(knu, kk, pu))
    out["transmission"] = tt
    print("trans  ", {k: v["max_abs"] for k, v in tt.items()}, flush=True)

    # clear-sky and cloudy adding for the six bands, with the idealized aerosol
    sec_t = swu_t["psec"]
    sc = {}
    for knu in range(1, 7):
        r = rray[knu - 1]
        pr1 = _prayl(r, prmu)                                    # polynomial in mu0 (sw1s)
        zm1 = 1.0 - prmu                                         # polynomial in 1 - mu0 (swni)
        pr2 = r[5] + torch.zeros_like(zm1)
        for k in range(4, -1, -1):
            pr2 = r[k] + zm1 * pr2
        pr2 = pr2.clamp(min=0.0)
        a_t = swclr(knu, 1, paer_aerosol, palbp, swu_t["pdsig"], pr1, sec_t, rray, prmu)
        b_t = swclr(knu, 1, paer_aerosol, palbp, swu_t["pdsig"], pr2, sec_t, rray, prmu)
        a_f = ref.swclr(knu, 1, cpu(paer_aerosol), np.full((nlon, 6), ALBEDO), g["pdsig"][:, ::-1], cpu(pr1), g["psec"])
        b_f = ref.swclr(knu, 1, cpu(paer_aerosol), np.full((nlon, 6), ALBEDO), g["pdsig"][:, ::-1], cpu(pr2), g["psec"])
        sc["band%d_mu" % knu] = {k: diff(cpu(a_t[k]), np.asarray(a_f[k])) for k in a_f}
        sc["band%d_1mmu" % knu] = {k: diff(cpu(b_t[k]), np.asarray(b_f[k])) for k in b_f}
    out["swclr"] = sc
    for form in ("mu", "1mmu"):
        worst = max((v["max_abs"], k) for b in range(1, 7) for k, v in sc["band%d_%s" % (b, form)].items())
        print("swclr %-5s worst max|d| %.3e (%s)" % (form, worst[0], worst[1]), flush=True)

    # ------------------------------------------------------------------ solvers
    cc = e["CC"]
    co = cloud_optics(e, slice(None), dev, dt)
    tau10 = np.zeros((nlon, 6, nlev)); tau10[:, :, 76] = 10.0
    om10 = np.ones((nlon, 6, nlev)); om10[:, :, 76] = 0.999
    gg10 = np.zeros((nlon, 6, nlev)); gg10[:, :, 76] = 0.85

    def solver(knu, cf, aer, tau, om, gg, label, albedo=(ALBEDO, ALBEDO)):
        """Run one band solver in torch and Fortran on identical inputs (all per-band arrays top-down here).

        albedo is (diffuse, parallel).  SWCLR and the clear part of the surface upward flux take the
        albedo for parallel radiation; SWR, the cloudy adding of SWNI and the cloudy part of the
        surface upward flux of SW1S take the albedo for diffuse radiation.
        """
        cf_t, tau_t = to(cf), to(tau)
        palbd, palbp = (torch.full((nlon, 6), a, dtype=dt, device=dev) for a in albedo)
        alb_f = [np.full((nlon, 6), a) for a in albedo]                # [diffuse, parallel]
        s = _swu(p_half, p_full, T, Q, co2, None, prmu, pcldsw=cf_t)
        gg_ = lambda k: cpu(s[k])
        if knu <= 3:
            o_t = sw1s(knu, aer, palbd, palbp, s["pdsig"], s["psec"], s["prmu"], s["pud"], to(poz), to(gg), to(om), tau_t,
                       s["pcld"], s["pclear"], None, rray, rsun)
            o_f = ref.sw1s(knu, 1, cpu(aer), alb_f[0], alb_f[1], gg[:, :, ::-1],
                          gg_("pcld")[:, ::-1], gg_("pclear"), gg_("pdsig")[:, ::-1], om[:, :, ::-1], poz[:, ::-1],
                          gg_("prmu"), gg_("psec"), tau[:, :, ::-1], gg_("pud")[:, :, ::-1])
            keys = ("pfd", "pfu", "pcd", "pcu")
        else:
            o_t = swni(knu, aer, s["paki"], palbd, palbp, to(gg), s["pcld"], s["pclear"], s["pdsig"], to(om), to(poz),
                       s["prmu"], s["psec"], tau_t, s["pud"], Q, to(pqs), rray, rsun)
            o_f = ref.swni(knu, 1, cpu(aer), gg_("paki"), alb_f[0], alb_f[1],
                           gg[:, :, ::-1], gg_("pcld")[:, ::-1], gg_("pclear"), gg_("pdsig")[:, ::-1], om[:, :, ::-1],
                           poz[:, ::-1], gg_("prmu"), gg_("psec"), tau[:, :, ::-1], gg_("pud")[:, :, ::-1], e["Q"], pqs)
            keys = ("pfdown", "pfup", "pcdown", "pcup")
        res = {k: diff(cpu(o_t[k]), np.asarray(o_f[k])) for k in keys}
        inc = (PSCT * mu)[:, None]                                   # incident flux in the band, per column
        fd, fu = cpu(o_t[keys[0]]) * inc, cpu(o_t[keys[1]]) * inc
        fd_f, fu_f = np.asarray(o_f[keys[0]]) * inc, np.asarray(o_f[keys[1]]) * inc
        res["flux_wm2"] = dict(sfc_down=diff(fd[:, 0], fd_f[:, 0]), toa_up=diff(fu[:, -1], fu_f[:, -1]),
                               # largest difference of any of the four fluxes at any level, in W m-2
                               all_levels=max(float(np.abs((cpu(o_t[k]) - np.asarray(o_f[k])) * inc).max()) for k in keys),
                               torch_sfc_down=[finite(x) for x in fd[:, 0]], torch_toa_up=[finite(x) for x in fu[:, -1]],
                               torch_toa_down=[finite(x) for x in fd[:, -1]])
        # clear-sky adding with the solver aerosol and Rayleigh inputs, then the
        # cloudy adding on identical inputs (isolates swr from the flux assembly)
        rray_k = rray[knu - 1]
        if knu <= 3:
            zrayl = _prayl(rray_k, s["prmu"])                      # polynomial in mu0 (sw1s)
        else:
            zm1 = 1.0 - s["prmu"]; zrayl = rray_k[5] + torch.zeros_like(zm1)
            for k in range(4, -1, -1):                             # polynomial in 1 - mu0 (swni)
                zrayl = rray_k[k] + zm1 * zrayl
            zrayl = zrayl.clamp(min=0.0)
        a_t = swclr(knu, 1, aer, palbp, s["pdsig"], zrayl, s["psec"], rray, s["prmu"])        # albedo for parallel radiation
        a_f = ref.swclr(knu, 1, cpu(aer), alb_f[1], gg_("pdsig")[:, ::-1], cpu(zrayl), gg_("psec"))
        res["swclr"] = {k: diff(cpu(a_t[k]), np.asarray(a_f[k])) for k in a_f}
        r_t = swr(knu, palbd, to(gg).flip(dims=[2]), s["pcld"].flip(dims=[1]), to(om).flip(dims=[2]), s["psec"],        # diffuse
                  tau_t.flip(dims=[2]), a_t["pcgaz"], a_t["ppizaz"], a_t["ptauz"])
        r_f = ref.swr(knu, alb_f[0], gg[:, :, ::-1], gg_("pcld")[:, ::-1], om[:, :, ::-1], gg_("psec"),
                      tau[:, :, ::-1], np.asarray(a_f["pcgaz"]), np.asarray(a_f["ppizaz"]), np.asarray(a_f["ptauz"]))
        res["swr"] = {k: diff(cpu(r_t[k]), np.asarray(r_f[k])) for k in r_f}
        report["solvers"].setdefault(label, {})[str(knu)] = res
        worst = max(res[k]["max_abs"] or 0.0 for k in keys)
        print("%-15s band %d: max|d| %s | swr %.2e swclr %.2e | sfc down torch %s (max|d| %.2e)" % (
            label, knu, " ".join("%.2e" % (res[k]["max_abs"] or 0) for k in keys),
            max(v["max_abs"] or 0 for v in res["swr"].values()), max(v["max_abs"] or 0 for v in res["swclr"].values()),
            ["%.3f" % x for x in res["flux_wm2"]["torch_sfc_down"]], res["flux_wm2"]["sfc_down"]["max_abs"] or 0), flush=True)

    zero = np.zeros((nlon, nlev))
    overcast = np.zeros((nlon, nlev)); overcast[:, 76] = 1.0           # overcast layer at model level 77
    no_cloud = (np.zeros((nlon, 6, nlev)), np.ones((nlon, 6, nlev)), np.zeros((nlon, 6, nlev)))
    one, two = (ALBEDO, ALBEDO), (ALBEDO_DIFFUSE, ALBEDO_PARALLEL)
    solver_cases = [("clear", zero, paer_clear, *no_cloud, one),
                   ("clear_aerosol", zero, paer_aerosol, *no_cloud, one),
                   ("clear_two_albedos", zero, paer_clear, *no_cloud, two),
                   ("era5_clouds", cc, paer_clear, co["sw_tau"], co["sw_omega"], co["sw_g"], one),
                   ("era5_clouds_two_albedos", cc, paer_clear, co["sw_tau"], co["sw_omega"], co["sw_g"], two),
                   ("overcast_tau10", overcast, paer_clear, tau10, om10, gg10, one)]
    for label, cf, aer, tau, om, gg, albedo in solver_cases:
        for knu in range(1, 7):
            solver(knu, cf, aer, tau, om, gg, label, albedo)

    out_dir = Path(os.environ.get("RAD_OUT", _HERE)); out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sw_validation_era5.json").write_text(json.dumps(report, indent=1))
    print("saved", out_dir / "sw_validation_era5.json", flush=True)


if __name__ == "__main__":
    main()
