#!/usr/bin/env python3
"""Inspect the ERA5 input file built by prepare_era5.sh (dims, coords, ranges)."""
import sys
import netCDF4 as nc
import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else "era5_20240101_00_r360x720.nc"
ds = nc.Dataset(path)
print("dims:", {k: len(v) for k, v in ds.dimensions.items()})
for name, v in ds.variables.items():
    print("  %-6s %-28s %-18s %s" % (name, v.dimensions, v.shape, getattr(v, "units", "")))
lat = ds.variables["lat"][:]; lon = ds.variables["lon"][:]
print("lat: n=%d from %.3f to %.3f step %.4f" % (len(lat), lat[0], lat[-1], lat[1] - lat[0]))
print("lon: n=%d from %.3f to %.3f step %.4f" % (len(lon), lon[0], lon[-1], lon[1] - lon[0]))
for k in ("hyai", "hybi"):
    if k in ds.variables:
        a = ds.variables[k][:]
        print(k, "n=", len(a), "first", np.asarray(a[:3]), "last", np.asarray(a[-3:]))
T = np.asarray(ds.variables["t"][:])
print("t shape", T.shape, "range %.1f..%.1f" % (T.min(), T.max()))
print("lnsp dims", ds.variables["lnsp"].dimensions, ds.variables["lnsp"].shape)
for k in ("q", "o3", "cc", "clwc", "ciwc"):
    v = ds.variables[k]; a = np.asarray(v[:])
    print(k, v.dimensions, a.shape, "max %.3e" % a.max())
ds.close()
