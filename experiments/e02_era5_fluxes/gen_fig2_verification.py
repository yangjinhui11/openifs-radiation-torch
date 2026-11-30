#!/usr/bin/env python3
"""Shortwave flux profiles of the four Figure 1 columns from torch and Fortran (Figure 2).

The six band solvers are run with the unmodified OpenIFS 48r1 routines (through
``libsw_ref.so``, built with the default Rayleigh formulation) on the same
clear-sky inputs the torch solver receives, and the band fluxes are summed to
the broadband profile.  Output: ``$RAD_OUT/fig2_sw_profiles_v2.json``.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))
from path_config import setup_paths  # noqa: E402

setup_paths()
from offline_ref.sw_ref import SwRef  # noqa: E402
from era5_common import ERA5_NC_DEFAULT, load_era5, o3_cm_atm  # noqa: E402
from rad_runners import (AEROSOL_OD, CLEAR_CLOUD_FRACTION, CLEAR_CLOUD_G, CLEAR_CLOUD_OMEGA, CLEAR_CLOUD_TAU, CO2_MMR,  # noqa: E402
                         run_sw, solar_angle_model)
from openifs_radiation.classic_sw.driver import _get, _load, _swu  # noqa: E402
from openifs_radiation.classic_sw.sw1s import sw1s  # noqa: E402
from openifs_radiation.classic_sw.swni import swni  # noqa: E402

PSCT, CO2, ALBEDO = 1361.0, CO2_MMR, 0.15     # CO2 as radlsw.F90 passes it (kg/kg)
COLUMNS = [("60N", 600), ("45N", 540), ("EQ", 360), ("60S", 120)]     # latitude indices at 0.25 deg, 180.5 E


def main():
    nc_path = sys.argv[1] if len(sys.argv) > 1 else ERA5_NC_DEFAULT
    dev, dt = "cuda", torch.float64
    _load()
    ref = SwRef(); assert ref.init() == 0
    rray, rsun = _get("rray", dev), _get("rsun", dev)
    e = load_era5(nc_path, i_lat=np.array([c[1] for c in COLUMNS]), i_lon=np.full(len(COLUMNS), 180), with_clouds=False)
    nlon, nlev = e["T"].shape
    to = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dt).to(dev)
    cpu = lambda t: t.detach().cpu().numpy()
    poz = o3_cm_atm(e["O3"], e["p_half"])
    mu = e["mu0"]                                   # geometric cosine of the zenith angle
    zamu0, _ = solar_angle_model(mu)                # what the scheme receives, as the model's interface prepares it
    p_half, p_full, T, Q = (to(e[k]) for k in ("p_half", "p_full", "T", "Q"))
    co2, prmu = torch.full((nlon, nlev), CO2, dtype=dt, device=dev), to(zamu0)
    # one albedo for diffuse and parallel radiation, as in all experiments of the paper
    palbd, palbp = torch.full((nlon, 6), ALBEDO, dtype=dt, device=dev), torch.full((nlon, 6), ALBEDO, dtype=dt, device=dev)
    alb = np.full((nlon, 6), ALBEDO)
    aer = torch.full((nlon, 6, nlev), AEROSOL_OD, dtype=dt, device=dev)
    aer_f = np.full((nlon, 6, nlev), AEROSOL_OD)
    tau = np.full((nlon, 6, nlev), CLEAR_CLOUD_TAU); om = np.full((nlon, 6, nlev), CLEAR_CLOUD_OMEGA)
    gg = np.full((nlon, 6, nlev), CLEAR_CLOUD_G)
    tau_t, om_t, gg_t = to(tau), to(om), to(gg)
    cf = np.full((nlon, nlev), CLEAR_CLOUD_FRACTION)
    pqs = e["QS"]

    sw = run_sw(e, slice(None), dev=dev, o3_layer=poz)
    s = _swu(p_half, p_full, T, Q, co2, None, prmu, pcldsw=to(cf))
    g = lambda k: cpu(s[k])
    scale = (PSCT * mu)[None, :, None]                    # normalized band flux -> W m-2
    shape = (6, nlon, nlev + 1)
    t_dn, t_up, f_dn, f_up = np.zeros(shape), np.zeros(shape), np.zeros(shape), np.zeros(shape)
    for knu in range(1, 7):
        if knu <= 3:
            o_t = sw1s(knu, aer, palbd, palbp, s["pdsig"], s["psec"], s["prmu"], s["pud"], to(poz), gg_t, om_t, tau_t,
                       s["pcld"], s["pclear"], None, rray, rsun)
            o_f = ref.sw1s(knu, 1, aer_f, alb, alb, gg[:, :, ::-1], g("pcld")[:, ::-1], g("pclear"), g("pdsig")[:, ::-1],
                           om[:, :, ::-1], poz[:, ::-1], g("prmu"), g("psec"), tau[:, :, ::-1], g("pud")[:, :, ::-1])
            kd, ku = "pfd", "pfu"
        else:
            o_t = swni(knu, aer, s["paki"], palbd, palbp, gg_t, s["pcld"], s["pclear"], s["pdsig"], om_t, to(poz),
                       s["prmu"], s["psec"], tau_t, s["pud"], Q, to(pqs), rray, rsun)
            o_f = ref.swni(knu, 1, aer_f, g("paki"), alb, alb, gg[:, :, ::-1], g("pcld")[:, ::-1], g("pclear"),
                           g("pdsig")[:, ::-1], om[:, :, ::-1], poz[:, ::-1], g("prmu"), g("psec"), tau[:, :, ::-1],
                           g("pud")[:, :, ::-1], e["Q"], pqs)
            kd, ku = "pfdown", "pfup"
        # band-solver outputs are bottom-up (index 0 = surface); store top-down in W m-2
        t_dn[knu - 1] = cpu(o_t[kd])[:, ::-1] * scale; t_up[knu - 1] = cpu(o_t[ku])[:, ::-1] * scale
        f_dn[knu - 1] = np.asarray(o_f[kd])[:, ::-1] * scale; f_up[knu - 1] = np.asarray(o_f[ku])[:, ::-1] * scale
        print("band %d: max|torch - Fortran| down %.2e up %.2e W m-2" % (
            knu, np.abs(t_dn[knu - 1] - f_dn[knu - 1]).max(), np.abs(t_up[knu - 1] - f_up[knu - 1]).max()), flush=True)

    d_dn, d_up = np.abs(t_dn - f_dn), np.abs(t_up - f_up)
    out = dict(nlev=nlev, unit="W m-2", psct=PSCT,
               max_abs_diff_down=[float(d_dn[b].max()) for b in range(6)],
               max_abs_diff_up=[float(d_up[b].max()) for b in range(6)],
               driver_vs_sum_of_bands=float(max(np.abs(t_dn[:, i, :].sum(axis=0) - sw["fd"][i]).max()
                                                 for i in range(nlon))),
               columns=[])
    for i, (name, _) in enumerate(COLUMNS):
        out["columns"].append(dict(
            name=name, lat=float(e["lat"][i]), lon=float(e["lon"][i]), mu0=float(mu[i]),
            p_full_hpa=(e["p_full"][i] / 100.0).tolist(),
            sw_down=sw["fd"][i].tolist(), sw_up=sw["fu"][i].tolist(),
            sw_down_fortran=f_dn[:, i, :].sum(axis=0).tolist(), sw_up_fortran=f_up[:, i, :].sum(axis=0).tolist(),
            band_sfc_down=t_dn[:, i, -1].tolist(), band_sfc_down_fortran=f_dn[:, i, -1].tolist(),
            band_toa_up=t_up[:, i, 0].tolist(), band_toa_up_fortran=f_up[:, i, 0].tolist(),
            diff_down=d_dn[:, i, :].max(axis=0).tolist(), diff_up=d_up[:, i, :].max(axis=0).tolist()))
        print("  %-4s SW sfc down torch %.3f Fortran %.3f | TOA up torch %.3f Fortran %.3f | max|d| profile %.2e W m-2" % (
            name, sw["sfc_down"][i], f_dn[:, i, -1].sum(), sw["toa_up"][i], f_up[:, i, 0].sum(),
            max(d_dn[:, i, :].sum(axis=0).max(), d_up[:, i, :].sum(axis=0).max())), flush=True)
    path = Path(os.environ.get("RAD_OUT", _HERE)) / "fig2_sw_profiles_v2.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    print("max |torch - Fortran| over all bands, columns and levels: down %.2e up %.2e W m-2; driver vs sum of bands %.2e" % (
        max(out["max_abs_diff_down"]), max(out["max_abs_diff_up"]), out["driver_vs_sum_of_bands"]), flush=True)
    print("saved", path, flush=True)


if __name__ == "__main__":
    main()
