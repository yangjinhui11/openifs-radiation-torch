#!/usr/bin/env python3
"""Global clear-sky shortwave fluxes on the full ERA5 grid (Figure 3).

Drives the shortwave scheme with every column of the ERA5 state at 00 UTC on
1 January 2024 (259 200 columns x 137 levels) and stores the surface downward
flux, the top-of-atmosphere upward and downward fluxes and the cosine of the
solar zenith angle as two-dimensional maps.  Night columns have zero flux.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))
from path_config import setup_paths  # noqa: E402

setup_paths()
from era5_common import ERA5_NC_DEFAULT, load_era5, o3_cm_atm, o3_column_dobson  # noqa: E402
from rad_runners import AEROSOL_OD, CO2_VMR, SURFACE_ALBEDO, run_sw  # noqa: E402

OUT_DIR = Path(os.environ.get("RAD_OUT", _HERE))
BATCH = int(os.environ.get("SW_BATCH", "32768"))


def main():
    t0 = time.time()
    nc_path = sys.argv[1] if len(sys.argv) > 1 else ERA5_NC_DEFAULT
    dev = os.environ.get("RAD_DEVICE", "cuda")
    e = load_era5(nc_path, with_clouds=False)
    ncol, nlev = e["ncol"], e["nlev"]
    nlat, nlon = len(e["lat_axis"]), len(e["lon_axis"])
    poz = o3_cm_atm(e["O3"], e["p_half"])
    print(f"loaded {ncol} columns x {nlev} levels on {nlat}x{nlon} grid, {time.time()-t0:.0f}s", flush=True)

    sfc = np.empty(ncol); toa_up = np.empty(ncol); toa_dn = np.empty(ncol)
    for i0 in range(0, ncol, BATCH):
        i1 = min(i0 + BATCH, ncol)
        r = run_sw(e, slice(i0, i1), dev=dev, o3_layer=poz[i0:i1])
        sfc[i0:i1] = r["sfc_down"]; toa_up[i0:i1] = r["toa_up"]; toa_dn[i0:i1] = r["toa_down"]
        print(f"  {i1}/{ncol} columns, {time.time()-t0:.0f}s", flush=True)

    mu0 = e["mu0"].reshape(nlat, nlon)
    fd_sfc = sfc.reshape(nlat, nlon); fu_toa = toa_up.reshape(nlat, nlon); fd_toa = toa_dn.reshape(nlat, nlon)
    day = mu0 > 0.01
    albedo = np.where(day, fu_toa / np.where(day, fd_toa, 1.0), np.nan)
    absorbed = fd_toa - fu_toa - (1.0 - SURFACE_ALBEDO) * fd_sfc          # net loss of the atmosphere
    transmittance = np.where(day, fd_sfc / np.where(day, fd_toa, 1.0), np.nan)
    w = np.sin(np.deg2rad(e["lat_axis"]))[:, None] - np.sin(np.deg2rad(e["lat_axis"] - 0.25))[:, None]
    wd = np.broadcast_to(w, (nlat, nlon))[day]
    summary = dict(
        ncol=int(ncol), nlev=int(nlev), grid="0.25 deg latitude x 1 deg longitude",
        date="2024-01-01 00 UTC", co2_vmr=CO2_VMR, surface_albedo=SURFACE_ALBEDO, aerosol_od=AEROSOL_OD,
        max_surface_down_wm2=float(fd_sfc.max()),
        max_surface_down_lat_lon=[float(e["lat_axis"][np.unravel_index(fd_sfc.argmax(), fd_sfc.shape)[0]]),
                                  float(e["lon_axis"][np.unravel_index(fd_sfc.argmax(), fd_sfc.shape)[1]])],
        toa_insolation_max_wm2=float(fd_toa.max()),
        daylit_fraction_of_columns=float(day.mean()),
        daylit_mean_albedo_unweighted=float(np.nanmean(albedo)),
        daylit_mean_albedo_insolation_weighted=float(toa_up[day.reshape(-1)].sum() / toa_dn[day.reshape(-1)].sum()),
        daylit_mean_albedo_area_insolation_weighted=float((fu_toa[day] * wd).sum() / (fd_toa[day] * wd).sum()),
        daylit_transmittance_min=float(np.nanmin(transmittance)), daylit_transmittance_max=float(np.nanmax(transmittance)),
        daylit_albedo_min=float(np.nanmin(albedo)), daylit_albedo_max=float(np.nanmax(albedo)),
        absorbed_max_wm2=float(absorbed[day].max()),
        absorbed_max_lat_lon=[float(e["lat_axis"][np.unravel_index(absorbed.argmax(), absorbed.shape)[0]]),
                              float(e["lon_axis"][np.unravel_index(absorbed.argmax(), absorbed.shape)[1]])],
        daylit_absorbed_fraction_mean=float((absorbed[day] * wd).sum() / (fd_toa[day] * wd).sum()),
        mean_ozone_column_dobson=float(o3_column_dobson(e["O3"], e["p_half"]).mean()),
        runtime_s=float(time.time() - t0))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_DIR / "global_sw_maps.npz", lats=e["lat_axis"], lons=e["lon_axis"],
                        mu0=mu0, fd_sfc=fd_sfc, fu_toa=fu_toa, fd_toa=fd_toa)
    (OUT_DIR / "global_sw_maps_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
