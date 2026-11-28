#!/usr/bin/env python3
"""Quantify the effect of the ozone unit on the shortwave result of one column.

Compares ``sw_solver`` driven with the ERA5 ozone mass mixing ratio passed
unchanged as ``poz`` (the erroneous convention used by earlier experiment
scripts) against the correct layer ozone amount in cm-atm.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))
from path_config import setup_paths  # noqa: E402

setup_paths()
from era5_common import ERA5_NC_DEFAULT, load_era5, o3_cm_atm, o3_column_dobson  # noqa: E402
from openifs_radiation.classic_sw.driver import sw_solver  # noqa: E402


def run(e, poz, dev="cuda"):
    dt = torch.float64
    bs, nlev = e["T"].shape
    to = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dt).to(dev)
    out = sw_solver(
        p_half=to(e["p_half"]), temp=to(e["T"]), q_h2o=to(e["Q"]),
        q_co2_vmr=torch.full((bs, nlev), 348e-6, dtype=dt, device=dev),
        mu0=to(np.clip(e["mu0"], 0.01, 1.0)),
        albd=torch.full((bs, 6), 0.15, dtype=dt, device=dev),
        albp=torch.full((bs, 6), 0.15, dtype=dt, device=dev),
        pcldsw=torch.full((bs, nlev), 1e-6, dtype=dt, device=dev),
        aer=torch.full((bs, 6, nlev), 1e-5, dtype=dt, device=dev),
        poz=to(poz),
        pcg=torch.full((bs, 6, nlev), 0.85, dtype=dt, device=dev),
        pomega=torch.full((bs, 6, nlev), 0.99, dtype=dt, device=dev),
        ptau=torch.full((bs, 6, nlev), 1e-3, dtype=dt, device=dev),
        pqs=torch.full((bs, nlev), 1e-3, dtype=dt, device=dev))
    g = 9.80665; cp = 1004.7
    fd = out["fd_total"].cpu().numpy(); fu = out["fu_total"].cpu().numpy()
    net = fd - fu
    heat = -(net[:, 1:] - net[:, :-1]) * g / (cp * e["dp"]) * 86400.0
    return dict(sfc_down=fd[:, -1], toa_down=fd[:, 0], toa_up=fu[:, 0], heat=heat)


if __name__ == "__main__":
    nc_path = sys.argv[1] if len(sys.argv) > 1 else ERA5_NC_DEFAULT
    # one equatorial daylit column (lat 0, lon 180) and one at 45 N
    e = load_era5(nc_path, i_lat=np.array([360, 180]), i_lon=np.array([180, 180]))
    poz_wrong = e["O3"]
    poz_right = o3_cm_atm(e["O3"], e["p_half"])
    du = o3_column_dobson(e["O3"], e["p_half"])
    a = run(e, poz_wrong); b = run(e, poz_right)
    res = {}
    for k, (lat, lon) in enumerate(zip(e["lat"], e["lon"])):
        pf = e["p_full"][k] / 100.0
        res["lat%g_lon%g" % (lat, lon)] = dict(
            mu0=float(e["mu0"][k]), o3_dobson=float(du[k]),
            sfc_down_no_ozone=float(a["sfc_down"][k]), sfc_down_with_ozone=float(b["sfc_down"][k]),
            toa_up_no_ozone=float(a["toa_up"][k]), toa_up_with_ozone=float(b["toa_up"][k]),
            sw_heat_max_no_ozone=float(a["heat"][k].max()), sw_heat_max_with_ozone=float(b["heat"][k].max()),
            sw_heat_max_pressure_hpa_with_ozone=float(pf[b["heat"][k].argmax()]),
            poz_wrong_max=float(poz_wrong[k].max()), poz_right_max=float(poz_right[k].max()))
        print(json.dumps(res["lat%g_lon%g" % (lat, lon)], indent=1))
    print(json.dumps(res))
