#!/usr/bin/env python3
"""Radiative flux and heating-rate profiles for four ERA5 columns (Figure 1).

The four columns stand on the 180 degrees E meridian (local noon at 00 UTC) at
60 N, 45 N, the equator and 60 S (137 levels), the same atmospheric states as
the kernel comparison of Figure 2 and the validation table, so that all three
refer to identical profiles.  Clear-sky shortwave and longwave fluxes and
heating rates are computed with the configuration stated in the paper (ozone
in the layer units the shortwave scheme expects).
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
from rad_runners import AEROSOL_OD, CO2_VMR, SURFACE_ALBEDO, run_lw, run_sw  # noqa: E402

COLUMNS = [("60N", 600), ("45N", 540), ("EQ", 360), ("60S", 120)]   # latitude indices (0.25 deg grid), 180.5 E


def main():
    nc_path = sys.argv[1] if len(sys.argv) > 1 else ERA5_NC_DEFAULT
    dev = os.environ.get("RAD_DEVICE", "cuda")
    t0 = time.time()
    e = load_era5(nc_path, i_lat=np.array([c[1] for c in COLUMNS]), i_lon=np.full(len(COLUMNS), 180), with_clouds=False)
    sw = run_sw(e, slice(None), dev=dev, o3_layer=o3_cm_atm(e["O3"], e["p_half"]))
    lw = run_lw(e, slice(None), dev=dev)
    du = o3_column_dobson(e["O3"], e["p_half"])
    regions = []
    for i, (name, _) in enumerate(COLUMNS):
        T, Q = e["T"][i], e["Q"][i]
        sw_heat, lw_heat = sw["heat"][i], lw["heat"][i]
        regions.append(dict(
            name=name, lat=float(e["lat"][i]), lon=float(e["lon"][i]), T_sfc=float(T[-1]),
            T=T.tolist(), Q=Q.tolist(), O3=e["O3"][i].tolist(), o3_dobson=float(du[i]),
            p_half_hpa=(e["p_half"][i] / 100.0).tolist(), p_full_hpa=(e["p_full"][i] / 100.0).tolist(),
            mu0=float(e["mu0"][i]),
            sw_down=sw["fd"][i].tolist(), sw_up=sw["fu"][i].tolist(),
            sw_sfc_down=float(sw["sfc_down"][i]), sw_toa_down=float(sw["toa_down"][i]), sw_toa_up=float(sw["toa_up"][i]),
            sw_heat=sw_heat.tolist(),
            lw_down=lw["fd"][i].tolist(), lw_up=lw["fu"][i].tolist(),
            olr=float(lw["olr"][i]), lw_sfc_down=float(lw["sfc_down"][i]), lw_heat=lw_heat.tolist(),
            net_heat=(sw_heat + lw_heat).tolist()))
        print("  %-4s lat %7.3f mu0 %.3f T_sfc %.1f O3 %.0f DU | SW sfc %.1f up %.1f max heat %.2f K/d | OLR %.1f LW sfc %.1f max LW heat %.2f K/d" % (
            name, e["lat"][i], e["mu0"][i], T[-1], du[i], sw["sfc_down"][i], sw["toa_up"][i], sw_heat.max(),
            lw["olr"][i], lw["sfc_down"][i], lw_heat.max()), flush=True)
    out = dict(nlev=e["nlev"], date="2024-01-01 00 UTC", co2_vmr=CO2_VMR,
               surface_albedo=SURFACE_ALBEDO, aerosol_od=AEROSOL_OD, regions=regions)
    out_path = Path(os.environ.get("RAD_OUT", _HERE)) / "multi_region_fluxes_v2.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out))
    print(f"saved {out_path} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
