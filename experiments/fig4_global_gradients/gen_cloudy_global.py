#!/usr/bin/env python3
"""Clear-sky and cloudy-sky shortwave and longwave fluxes on ERA5 columns.

Drives both radiation schemes with the ERA5 cloud fields (fraction, liquid and
ice water content).  By default every column of the regular grid is used
(720 x 360 = 259 200 columns of 0.25 by 1 degree); ``CRE_LAT_STEP`` and
``CRE_LON_STEP`` select a subsample (12 and 8 give the 60 x 45 = 2 700
columns of about 3 by 8 degrees used for the comparisons with the Fortran
code).  The cloud optical properties are those of the scheme itself: the
Slingo (1989) and Fu (1996) shortwave parameterizations and the Lindner and
Li (2000) and Fu et al. (1998) longwave parameterizations, with effective
sizes from Martin et al. (1994) and Sun and Rikus (1999).

Outputs are the two-dimensional maps used for the longwave maps (Figure 4)
and the cloud radiative effect (Figure 5).  All effects are cloudy minus clear
fluxes with downward fluxes counted positive, so that at the top of the
atmosphere the net cloud radiative effect is the sum of its shortwave and
longwave components.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))
from path_config import setup_paths  # noqa: E402

setup_paths()
from era5_common import ERA5_NC_DEFAULT, load_era5, o3_cm_atm  # noqa: E402
from rad_runners import combine_cloud_sw_optics, run_lw, run_sw  # noqa: E402
from openifs_radiation.radlsw_cloud_lw_optics import cloud_lw_optical_thickness  # noqa: E402
from openifs_radiation.radlsw_sw_cloud_optics import sw_cloud_optical_properties  # noqa: E402

LAT_STEP, LON_STEP = int(os.environ.get("CRE_LAT_STEP", "1")), int(os.environ.get("CRE_LON_STEP", "1"))
BATCH = int(os.environ.get("CRE_BATCH", "16384"))
REPSC = 1e-12                        # cloud-fraction threshold of radlsw.F90


def cloud_optics(e, sl, dev, dt):
    """In-cloud optical properties of the scheme for the columns ``sl``.

    The cloud-optics kernels take (nlev, ncol) arrays with the vertical axis
    leading, and the ERA5 cloud water contents are grid-box means that the
    Fortran interface divides by the cloud fraction (radlsw.F90).
    """
    cc = e["CC"][sl]
    lev = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dt).to(dev).t().contiguous()  # (bs, nlev) -> (nlev, bs)
    frac = lev(np.where(cc > REPSC, cc, 1.0))
    q_liq = lev(e["CLWC"][sl]) / frac
    q_ice = lev(e["CIWC"][sl]) / frac
    clear = lev((cc <= REPSC).astype(np.float64))
    q_liq, q_ice = q_liq * (1.0 - clear), q_ice * (1.0 - clear)
    args = dict(pressure=lev(e["p_full"][sl]), temperature=lev(e["T"][sl]), dp=lev(e["dp"][sl]), dtype=dt)
    mask = torch.from_numpy(np.ascontiguousarray(e["LSM"][sl])).to(dt).to(dev)
    sw = sw_cloud_optical_properties(q_liq, q_ice, land_sea_mask=mask, **args)
    tau, om, g = combine_cloud_sw_optics(sw)                  # (nlev, bs, 6)
    tau_lw = cloud_lw_optical_thickness(q_liq, q_ice, land_sea_mask=mask, **args)   # (nlev, bs, 16)
    cpu = lambda t: t.detach().cpu().numpy()
    return dict(sw_tau=cpu(tau).transpose(1, 2, 0), sw_omega=cpu(om).transpose(1, 2, 0),
                sw_g=cpu(g).transpose(1, 2, 0), lw_tau=cpu(tau_lw).transpose(1, 0, 2))


def main():
    t0 = time.time()
    nc_path = sys.argv[1] if len(sys.argv) > 1 else ERA5_NC_DEFAULT
    dev = os.environ.get("RAD_DEVICE", "cuda")
    dt = torch.float64
    nlat, nlon = 720, 360
    li = np.arange(0, nlat, LAT_STEP); lj = np.arange(0, nlon, LON_STEP)
    i_lat = np.repeat(li, len(lj)); i_lon = np.tile(lj, len(li))
    e = load_era5(nc_path, i_lat=i_lat, i_lon=i_lon)
    poz = o3_cm_atm(e["O3"], e["p_half"])
    ncol, nlev = e["ncol"], e["nlev"]
    print(f"loaded {ncol} columns ({len(li)}x{len(lj)}), {time.time()-t0:.0f}s", flush=True)

    shp = (ncol,)
    o = {k: np.full(shp, np.nan) for k in
         ["sw_clr_sfc", "sw_clr_toa_up", "sw_cld_sfc", "sw_cld_toa_up",
          "lw_clr_olr", "lw_clr_sfc", "lw_cld_olr", "lw_cld_sfc",
          "tau_sw_vis", "lwp", "iwp"]}
    for i0 in range(0, ncol, BATCH):
        i1 = min(i0 + BATCH, ncol); sl = slice(i0, i1)
        co = cloud_optics(e, sl, dev, dt)
        cc = e["CC"][sl]
        a = run_sw(e, sl, dev=dev, o3_layer=poz[sl])
        b = run_sw(e, sl, dev=dev, o3_layer=poz[sl], cloud_fraction=cc,
                   cloud_tau=co["sw_tau"], cloud_omega=co["sw_omega"], cloud_g=co["sw_g"])
        c = run_lw(e, sl, dev=dev)
        d = run_lw(e, sl, dev=dev, cloud_fraction=cc, tau_lw=co["lw_tau"])
        o["sw_clr_sfc"][sl] = a["sfc_down"]; o["sw_clr_toa_up"][sl] = a["toa_up"]
        o["sw_cld_sfc"][sl] = b["sfc_down"]; o["sw_cld_toa_up"][sl] = b["toa_up"]
        o["lw_clr_olr"][sl] = c["olr"]; o["lw_clr_sfc"][sl] = c["sfc_down"]
        o["lw_cld_olr"][sl] = d["olr"]; o["lw_cld_sfc"][sl] = d["sfc_down"]
        # in-cloud shortwave optical depth of the visible band summed over the cloudy layers
        o["tau_sw_vis"][sl] = (co["sw_tau"][:, 2, :] * (cc > 0.01)).sum(axis=1)
        o["lwp"][sl] = (e["CLWC"][sl] * e["dp"][sl] / 9.80665).sum(axis=1)
        o["iwp"][sl] = (e["CIWC"][sl] * e["dp"][sl] / 9.80665).sum(axis=1)
        print(f"  {i1}/{ncol}, {time.time()-t0:.0f}s", flush=True)

    lats = e["lat_axis"][li]; lons = e["lon_axis"][lj]
    m2 = lambda a: a.reshape(len(li), len(lj))
    w = np.cos(np.deg2rad(e["lat"]))                      # area weights of the subsampled columns
    wmean = lambda a: float(np.nansum(np.asarray(a) * w) / np.nansum(w * ~np.isnan(np.asarray(a))))
    sunlit = e["mu0"] > 0.01
    wmean_sunlit = lambda a: float((np.asarray(a)[sunlit] * w[sunlit]).sum() / w[sunlit].sum())
    sw_cre_sfc = o["sw_cld_sfc"] - o["sw_clr_sfc"]
    sw_cre_toa = -(o["sw_cld_toa_up"] - o["sw_clr_toa_up"])        # more reflection = less net downward
    lw_cre_toa = -(o["lw_cld_olr"] - o["lw_clr_olr"])               # less emission to space = more net downward
    lw_cre_sfc = o["lw_cld_sfc"] - o["lw_clr_sfc"]
    net_cre_toa = sw_cre_toa + lw_cre_toa
    # shortwave effects: the means over all columns count the night columns, where the fluxes are zero
    summary = dict(
        ncol=int(ncol), grid=f"{len(li)}x{len(lj)} points, {LAT_STEP*0.25:g} deg lat x {LON_STEP:g} deg lon",
        n_sunlit=int(sunlit.sum()),
        sw_cre_sfc_mean=wmean(sw_cre_sfc), sw_cre_toa_mean=wmean(sw_cre_toa),
        sw_cre_sfc_mean_sunlit=wmean_sunlit(sw_cre_sfc), sw_cre_toa_mean_sunlit=wmean_sunlit(sw_cre_toa),
        sw_cre_sfc_min_sunlit=float(sw_cre_sfc[sunlit].min()), sw_cre_sfc_max_sunlit=float(sw_cre_sfc[sunlit].max()),
        lw_cre_toa_mean=wmean(lw_cre_toa), lw_cre_sfc_mean=wmean(lw_cre_sfc),
        net_cre_toa_mean=wmean(net_cre_toa),
        lw_cre_toa_min=float(lw_cre_toa.min()), lw_cre_toa_max=float(lw_cre_toa.max()),
        sw_cre_sfc_min=float(sw_cre_sfc.min()),
        olr_clear_min=float(np.nanmin(o["lw_clr_olr"])), olr_clear_max=float(np.nanmax(o["lw_clr_olr"])),
        olr_clear_mean=wmean(o["lw_clr_olr"]), olr_cloudy_mean=wmean(o["lw_cld_olr"]),
        lw_sfc_clear_min=float(np.nanmin(o["lw_clr_sfc"])), lw_sfc_clear_max=float(np.nanmax(o["lw_clr_sfc"])),
        lw_sfc_clear_mean=wmean(o["lw_clr_sfc"]),
        sw_sfc_clear_max=float(np.nanmax(o["sw_clr_sfc"])), sw_sfc_clear_mean=wmean(o["sw_clr_sfc"]),
        cloudy_fraction_of_columns=float((o["lwp"] + o["iwp"] > 1e-6).mean()),
        runtime_s=float(time.time() - t0))
    out_dir = Path(os.environ.get("RAD_OUT", _HERE)); out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "cloudy_lw_global.npz", lats=lats, lons=lons,
                        mu0=m2(e["mu0"]), weights=w.reshape(len(li), len(lj)), **{k: m2(v) for k, v in o.items()})
    (out_dir / "cloudy_lw_global_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
