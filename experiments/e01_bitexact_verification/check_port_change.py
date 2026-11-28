#!/usr/bin/env python3
"""Shortwave and longwave fluxes of the manuscript's configuration, saved for a
before/after comparison of a port change.

Columns: the 2,700-column ERA5 subsample of the manuscript (every 12th
latitude, every 8th longitude), clear sky and with the ERA5 clouds; one
albedo (0.15) for diffuse and parallel radiation.  Usage::

    python3 check_port_change.py out.npz            # compute and save
    python3 check_port_change.py a.npz b.npz        # compare two files
"""
from __future__ import annotations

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
from era5_common import ERA5_NC_DEFAULT, load_era5  # noqa: E402
from gen_cloudy_global import cloud_optics  # noqa: E402
from rad_runners import run_sw, run_lw  # noqa: E402


def compute(with_lw=True):
    dev, dt = "cuda", torch.float64
    lat_i, lon_i = np.arange(0, 720, 12), np.arange(0, 360, 8)
    e = load_era5(ERA5_NC_DEFAULT, i_lat=np.repeat(lat_i, len(lon_i)), i_lon=np.tile(lon_i, len(lat_i)), with_clouds=True)
    co = cloud_optics(e, slice(None), dev, dt)
    out = {"sw_clear": run_sw(e, slice(None), dev=dev),
           "sw_clouds": run_sw(e, slice(None), dev=dev, cloud_fraction=e["CC"], cloud_tau=co["sw_tau"],
                               cloud_g=co["sw_g"], cloud_omega=co["sw_omega"])}
    if with_lw:
        out["lw_clear"] = run_lw(e, slice(None), dev=dev)
        out["lw_clouds"] = run_lw(e, slice(None), dev=dev, cloud_fraction=e["CC"], tau_lw=co["lw_tau"])
    flat = {}
    for case, r in out.items():
        for k, v in r.items():
            flat[case + "_" + k] = np.asarray(v)
    return flat


def compare(fa, fb):
    a, b = np.load(fa), np.load(fb)
    for group in ("sw", "lw"):
        worst, where, identical = 0.0, "", True
        for k in a.files:
            if not k.startswith(group):
                continue
            x, y = a[k], b[k]
            if np.array_equal(x, y):
                continue
            identical = False
            d = float(np.nanmax(np.abs(x - y)))
            if d > worst:
                worst, where = d, k
        if group == "lw" and not any(k.startswith("lw") for k in a.files):
            continue
        print("%s: %s" % (group, "bitwise identical" if identical else "largest change %.3e (%s)" % (worst, where)))


def main():
    if len(sys.argv) == 3:
        compare(sys.argv[1], sys.argv[2])
        return
    flat = compute()
    np.savez(sys.argv[1], **flat)
    print("saved %d arrays to %s" % (len(flat), sys.argv[1]))


if __name__ == "__main__":
    main()
