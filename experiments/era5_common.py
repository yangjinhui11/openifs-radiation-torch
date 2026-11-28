"""Shared input preparation for the ERA5-driven experiments.

All experiment drivers use these helpers so that one definition of the input
data serves the whole paper:

* ERA5 fields are read from the regular grid built by ``prepare_era5.sh``
  (0.25 degree latitude x 1 degree longitude, 137 model levels, one time).
* The cosine of the solar zenith angle is computed for a stated date and UTC
  time with an explicit day-of-year and equation of time, so that the local
  solar time follows from the longitude (00 UTC: local noon at 180 degrees E).
* Ozone is converted from a mass mixing ratio to the layer amount in cm-atm
  that the shortwave scheme expects (see ``openifs_radiation.ozone``).

Arrays follow the OpenIFS convention used throughout the package: level index
0 is the top of the atmosphere and the last level is the surface.
"""
from __future__ import annotations

import math

import netCDF4 as nc
import numpy as np

from openifs_radiation.ozone import RCMO3, RG, o3_layer_amount_cm_atm

ERA5_NC_DEFAULT = "/data/yangjinhui/era5_rad_cache/era5_20240101_00_r360x720.nc"
DU_KG_M2 = 2.1415e-5   # kg of ozone per m^2 in one Dobson unit
P_REF_HPA = 1013.25
RETV = 0.6077687       # RV/RD - 1 (yomcst)


def saturation_specific_humidity(T, p):
    """Saturation specific humidity (kg/kg) as in the IFS routine SATUR_1D.

    The saturation vapour pressure is blended linearly between the water and
    ice forms between 250.16 K and 273.16 K; ``p`` is the full-level pressure
    in Pa.  The shortwave scheme uses this quantity, which the model passes as
    PQS, to split the water vapour of a partly cloudy layer between its clear
    and cloudy parts.
    """
    T, p = np.asarray(T, dtype=np.float64), np.asarray(p, dtype=np.float64)
    alfa = np.clip((T - 250.16) / 23.0, 0.0, 1.0)
    e_w = 611.21 * np.exp(17.502 * (T - 273.16) / (T - 32.19))
    e_i = 611.21 * np.exp(22.587 * (T - 273.16) / (T + 0.96))
    qs = np.minimum((alfa * e_w + (1.0 - alfa) * e_i) / p, 0.5)
    return qs / (1.0 - RETV * qs)


def solar_zenith_cosine(lats, lons, doy=1, utc_hour=0.0):
    """Cosine of the solar zenith angle on a regular grid or for paired points.

    Declination follows Cooper (1969) and the equation of time follows
    Spencer (1971); both are accurate to a fraction of a degree.  ``lats`` and
    ``lons`` are in degrees; arrays broadcast against each other.
    """
    B = 2.0 * np.pi * (doy - 81.0) / 364.0
    eot_min = 9.87 * np.sin(2.0 * B) - 7.53 * np.cos(B) - 1.5 * np.sin(B)
    decl = np.deg2rad(23.45) * np.sin(2.0 * np.pi * (284.0 + doy) / 365.0)
    solar_time = utc_hour + np.asarray(lons, dtype=np.float64) / 15.0 + eot_min / 60.0
    hour_angle = np.deg2rad(15.0 * (solar_time - 12.0))
    lat = np.deg2rad(np.asarray(lats, dtype=np.float64))
    mu0 = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(hour_angle)
    return np.clip(mu0, 0.0, 1.0)


def load_era5(path=ERA5_NC_DEFAULT, i_lat=None, i_lon=None, with_clouds=True):
    """Read the ERA5 state as flat arrays of atmospheric columns.

    With ``i_lat``/``i_lon`` (integer arrays) a set of grid points is selected;
    otherwise all columns are returned in latitude-major order
    (column index = i_lat * nlon + i_lon).

    Returns a dict with (ncol, nlev) arrays ``T``, ``Q``, ``O3`` (mass mixing
    ratios), optional ``CC``, ``CLWC``, ``CIWC``, the saturation specific
    humidity ``QS``, the (ncol, nlev+1) half-level pressure ``p_half`` in Pa,
    the surface pressure ``SP``, the 1-D coordinates, the hybrid coefficients
    and the per-column latitude/longitude.
    """
    ds = nc.Dataset(path)
    lat = np.asarray(ds.variables["lat"][:], dtype=np.float64)
    lon = np.asarray(ds.variables["lon"][:], dtype=np.float64)
    hyai = np.asarray(ds.variables["hyai"][:], dtype=np.float64)
    hybi = np.asarray(ds.variables["hybi"][:], dtype=np.float64)
    nlev = len(ds.dimensions["lev"])
    nlat, nlon = len(lat), len(lon)

    if i_lat is None or i_lon is None:
        sel_lat = np.repeat(np.arange(nlat), nlon)
        sel_lon = np.tile(np.arange(nlon), nlat)
    else:
        sel_lat = np.asarray(i_lat, dtype=int)
        sel_lon = np.asarray(i_lon, dtype=int)

    def field(name):
        a = np.asarray(ds.variables[name][0], dtype=np.float64)   # (nlev, nlat, nlon)
        return a[:, sel_lat, sel_lon].T.copy()                     # (ncol, nlev)

    out = dict(T=field("t"), Q=field("q"), O3=field("o3"))
    if with_clouds:
        out["CC"] = field("cc")
        out["CLWC"] = field("clwc")
        out["CIWC"] = field("ciwc")
    lnsp = np.asarray(ds.variables["lnsp"][0, 0], dtype=np.float64)[sel_lat, sel_lon]
    ncol = len(sel_lat)
    if "lsm" in ds.variables:                      # land-sea mask (1 = land), optional
        lsm = np.squeeze(np.asarray(ds.variables["lsm"][:], dtype=np.float64))[sel_lat, sel_lon]
    else:
        lsm = np.zeros(ncol, dtype=np.float64)
    ds.close()

    sp = np.exp(lnsp)
    p_half = hyai[None, :] + hybi[None, :] * sp[:, None]
    out.update(
        p_half=p_half, SP=sp, ncol=ncol, nlev=nlev, nlev_half=nlev + 1,
        lat=lat[sel_lat], lon=lon[sel_lon], lat_axis=lat, lon_axis=lon,
        hyai=hyai, hybi=hybi, LSM=lsm,
    )
    out["p_full"] = 0.5 * (p_half[:, :-1] + p_half[:, 1:])
    out["dp"] = p_half[:, 1:] - p_half[:, :-1]
    out["p_half_hpa"] = p_half / 100.0
    out["QS"] = saturation_specific_humidity(out["T"], out["p_full"])
    out["mu0"] = solar_zenith_cosine(out["lat"], out["lon"])
    return out


def o3_column_dobson(o3_mmr, p_half):
    """Total ozone column in Dobson units from a mass mixing ratio."""
    return (np.asarray(o3_mmr) * (np.asarray(p_half)[:, 1:] - np.asarray(p_half)[:, :-1]) / RG).sum(axis=1) / DU_KG_M2


def o3_cm_atm(o3_mmr, p_half):
    """Layer ozone amount in cm-atm (the ``poz`` argument of ``sw_solver``)."""
    return np.asarray(o3_mmr) * (np.asarray(p_half)[:, 1:] - np.asarray(p_half)[:, :-1]) / RG * RCMO3


__all__ = ["ERA5_NC_DEFAULT", "DU_KG_M2", "RETV", "solar_zenith_cosine", "load_era5",
           "o3_column_dobson", "o3_cm_atm", "o3_layer_amount_cm_atm", "saturation_specific_humidity"]
