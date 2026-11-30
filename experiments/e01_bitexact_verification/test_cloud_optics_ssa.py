#!/usr/bin/env python3
"""Regression test for the single-scattering albedo of the cloud optics.

``radlsw.F90`` mixes liquid and ice cloud properties with
``ZOMGMX = ZTOL*ZOL + ZTOI*ZOI + ...``, so ``ZOL`` (Slingo liquid) and ``ZOI``
(``1 - ZOMGI``, Fu ice) are single-scattering albedas and must be returned as
such by ``sw_cloud_optical_properties``.  A cloudy cell must therefore have
single-scattering albedas close to one; returning ``1 - omega`` would make the
clouds absorb almost everything.
"""
from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))     # experiments/path_config.py
sys.path.insert(0, str(_HERE))
from path_config import setup_paths  # noqa: E402

setup_paths()
import torch  # noqa: E402

from openifs_radiation.radlsw_sw_cloud_optics import (  # noqa: E402
    combine_cloud_sw_optics, sw_cloud_optical_properties)


def test_cloud_optical_properties_single_scattering_albedo():
    nlev, nlon = 6, 2
    dt = torch.float64
    q_liq = torch.zeros(nlev, nlon, dtype=dt); q_liq[3, 0] = 5e-4     # in-cloud content, kg/kg
    q_ice = torch.zeros(nlev, nlon, dtype=dt); q_ice[1, 0] = 4e-5
    q_liq[:, 1] = 1e-4 * torch.linspace(0.2, 1.0, nlev, dtype=dt)      # ice-free column
    pressure = torch.full((nlev, nlon), 70000.0, dtype=dt)
    temperature = torch.full((nlev, nlon), 263.0, dtype=dt)
    dp = torch.full((nlev, nlon), 5000.0, dtype=dt)
    land = torch.zeros(nlon, dtype=dt)

    p = sw_cloud_optical_properties(q_liq, q_ice, pressure, temperature, dp, land, dtype=dt)

    assert p["tau_l"].shape == (nlev, nlon, 6)
    assert (p["tau_l"][3, 0] > 0).all() and (p["tau_i"][1, 0] > 0).all()
    # Slingo: close to one in bands 1-5, about 0.75 in band 6 (2.38-4.0 um), where droplets absorb
    assert ((p["omega_l"][..., :5] > 0.98) & (p["omega_l"][..., :5] <= 1.0)).all(), p["omega_l"]
    liq = q_liq > 0                                        # cells with liquid water (the others keep omega = 1)
    assert ((p["omega_l"][liq][:, 5] > 0.5) & (p["omega_l"][liq][:, 5] < 0.9)).all(), p["omega_l"]
    # ice absorbs strongly in the near-infrared bands (band 6: omega about 0.7)
    assert ((p["omega_i"] > 0.50) & (p["omega_i"] <= 1.0)).all(), p["omega_i"]
    assert (p["g_l"] >= 0).all() and (p["g_l"] <= 1).all()
    # cloud-free cells keep the clear-sky defaults of radlsw.F90: tau = 0, omega = 1, g = 0;
    # a cell without ice has tau_i = 0 (its ice omega and g are formed but carry no weight in the mix)
    assert (p["tau_l"][0, 0] == 0).all() and (p["g_i"][0, 0] == 0).all()
    assert (p["omega_i"][0, 0] == 1).all() and (p["omega_l"][0, 0] == 1).all()
    assert (p["tau_i"][3, 0] == 0).all() and (p["tau_i"][:, 1] == 0).all()

    # liquid/ice mix: cloud-free cells keep the defaults, cloudy cells are weighted means
    tau, omega, g = combine_cloud_sw_optics(p)
    assert (tau[0, 0] == 0).all() and (omega[0, 0] == 1).all() and (g[0, 0] == 0).all()
    assert (omega[3, 0, :5] > 0.98).all() and (omega[3, 0] <= 1).all() and (g[3, 0] > 0.5).all()
    assert (omega[1, 0] > 0.5).all() and (omega[1, 0] <= 1).all()
    print(f"cloud optics OK: omega_l[min,max]=({p['omega_l'].min():.5f},{p['omega_l'].max():.5f}) "
          f"omega_i[min,max]=({p['omega_i'].min():.5f},{p['omega_i'].max():.5f})")


if __name__ == "__main__":
    test_cloud_optical_properties_single_scattering_albedo()
