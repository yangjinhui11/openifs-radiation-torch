"""Forward runners shared by the ERA5-driven experiments.

Each runner takes the column dict produced by ``era5_common.load_era5`` and a
slice of columns, and returns numpy diagnostics.  The physical configuration
is the one stated in the paper: CO2 of 348 ppmv, uniform surface albedo of
0.15, negligible aerosol optical depth of 1e-5, and for the longwave the
present-day mass mixing ratios of methane and nitrous oxide.
"""
from __future__ import annotations

import numpy as np
import torch

from openifs_radiation.classic_sw.driver import sw_solver
from openifs_radiation.radlsw_sw_cloud_optics import combine_cloud_sw_optics
from openifs_radiation.rrtm_lw.driver import rrtm_rrtm_140gp
from openifs_radiation.rrtm_lw.ecrt import RadLSWInputs

CO2_VMR = 348e-6                 # the stated 348 ppmv
M_AIR = 28.9644
M_CO2 = 44.0095
CO2_MMR = CO2_VMR * M_CO2 / M_AIR   # what radlsw.F90 receives as PCCO2 (kg/kg) and passes on to both schemes
CH4_MMR = 1.65e-6 * 16.0425 / M_AIR
N2O_MMR = 0.306e-6 * 44.0128 / M_AIR
SURFACE_ALBEDO = 0.15
AEROSOL_OD = 1e-5
# Clear sky: no cloud at all.  The cloud optical properties are the defaults
# radlsw.F90 gives to cloud-free cells (tau = 0, omega = 1, g = 0).
CLEAR_CLOUD_FRACTION = 0.0
CLEAR_CLOUD_TAU = 0.0
CLEAR_CLOUD_OMEGA = 1.0
CLEAR_CLOUD_G = 0.0
MU0_FLOOR = 0.01                # columns below it count as night in the maps and the statistics
RRAE = 1.277e-3                 # surdi.F90: scale height over Earth radius, curvature correction of the zenith angle
G = 9.80665
CP_D = 1004.7
SEC_PER_DAY = 86400.0


def solar_angle_model(mu0):
    """Solar zenith angle as the model's radiation interface handles it (radina.F90, radheat.F90).

    The shortwave scheme is run with the cosine of the zenith angle corrected for the
    Earth's curvature, ``zamu0 = RRAE / (sqrt(mu0**2 + RRAE (RRAE + 2)) - mu0)``, which makes
    the slant path of a spherical shell; the fluxes are then multiplied by ``mu0 / zamu0``,
    so that the insolation keeps the geometric cosine and the correction enters the path
    length only.  Returns ``(zamu0, scale)``; night (``mu0 <= 1e-10``) has ``scale`` 0.
    """
    mu0 = np.asarray(mu0, dtype=np.float64)
    zcrae = RRAE * (RRAE + 2.0)
    # 1/(s - m) = (s + m)/(s^2 - m^2) with s^2 - m^2 = zcrae: no cancellation near mu0 = 1
    zamu0 = np.where(mu0 > 1e-10, (np.sqrt(mu0 ** 2 + zcrae) + mu0) / (RRAE + 2.0), RRAE / np.sqrt(zcrae))
    scale = np.where(mu0 > 1e-10, mu0 / zamu0, 0.0)
    return zamu0, scale


def solar_angle_model_torch(mu0):
    """``solar_angle_model`` for tensors, differentiable with respect to ``mu0`` (day columns)."""
    zcrae = RRAE * (RRAE + 2.0)
    zamu0 = (torch.sqrt(mu0 ** 2 + zcrae) + mu0) / (RRAE + 2.0)
    return zamu0, mu0 / zamu0


def heating_rate(net_down, dp, q=None):
    """Radiative heating rate (K/day) from the divergence of the net downward flux.

    The model converts the flux divergence into a temperature tendency with the heat
    capacity of dry air (radheat.F90: RG / RCPD); ``q`` is accepted and not used."""
    return -(net_down[:, 1:] - net_down[:, :-1]) * G / (CP_D * dp) * SEC_PER_DAY


def _to(a, dt, dev):
    return torch.from_numpy(np.ascontiguousarray(a)).to(dt).to(dev)


def run_sw(e, sl, dev="cuda", mu0=None, cloud_fraction=None, cloud_tau=None,
           cloud_g=None, cloud_omega=None, o3_layer=None, albedo=SURFACE_ALBEDO,
           aerosol_od=AEROSOL_OD, pqs=None, dt=torch.float64):
    """Shortwave fluxes for columns ``e[...][sl]``.

    ``cloud_tau/g/omega`` are in-cloud optical properties with shape
    (ncol, 6, nlev); with ``None`` the clear-sky configuration is used.
    ``pqs`` is the saturation specific humidity (default: from the column
    state).  The scheme receives the inputs the model's interface prepares:
    CO2 as the mass mixing ratio and the curvature-corrected zenith angle with
    the geometric insolation (``solar_angle_model``).  Returns surface
    downward, TOA downward/upward fluxes, the full profiles and the heating
    rate.  Night columns (cosine of the zenith angle zero) have zero flux.
    """
    bs, nlev = e["T"][sl].shape
    mu = e["mu0"][sl] if mu0 is None else np.asarray(mu0)
    zamu0, scale = solar_angle_model(mu)
    cf = np.full((bs, nlev), CLEAR_CLOUD_FRACTION) if cloud_fraction is None else cloud_fraction
    tau = np.full((bs, 6, nlev), CLEAR_CLOUD_TAU) if cloud_tau is None else cloud_tau
    cg = np.full((bs, 6, nlev), CLEAR_CLOUD_G) if cloud_g is None else cloud_g
    com = np.full((bs, 6, nlev), CLEAR_CLOUD_OMEGA) if cloud_omega is None else cloud_omega
    poz = e["O3"][sl] if o3_layer is None else o3_layer
    qs = e["QS"][sl] if pqs is None else pqs
    out = sw_solver(
        p_half=_to(e["p_half"][sl], dt, dev), temp=_to(e["T"][sl], dt, dev),
        q_h2o=_to(e["Q"][sl], dt, dev),
        q_co2_vmr=torch.full((bs, nlev), CO2_MMR, dtype=dt, device=dev),
        mu0=_to(zamu0, dt, dev),
        albd=torch.full((bs, 6), albedo, dtype=dt, device=dev),
        albp=torch.full((bs, 6), albedo, dtype=dt, device=dev),
        pcldsw=_to(cf, dt, dev),
        aer=torch.full((bs, 6, nlev), aerosol_od, dtype=dt, device=dev),
        poz=_to(poz, dt, dev),
        pcg=_to(cg, dt, dev), pomega=_to(com, dt, dev), ptau=_to(tau, dt, dev),
        pqs=_to(qs, dt, dev))
    fd = out["fd_total"].detach().cpu().numpy() * scale[:, None]
    fu = out["fu_total"].detach().cpu().numpy() * scale[:, None]
    day = (mu > 0.0)[:, None]
    fd = np.where(day, fd, 0.0)
    fu = np.where(day, fu, 0.0)
    heat = np.where(day, heating_rate(fd - fu, e["dp"][sl], e["Q"][sl]), 0.0)
    return dict(fd=fd, fu=fu, sfc_down=fd[:, -1], toa_down=fd[:, 0], toa_up=fu[:, 0], heat=heat)


def run_lw(e, sl, dev="cuda", cloud_fraction=None, tau_lw=None, ts=None, dt=torch.float64):
    """Longwave fluxes (clear sky unless cloud properties are given) for columns ``e[...][sl]``.

    ``cloud_fraction`` is (ncol, nlev) and ``tau_lw`` the in-cloud optical
    thickness (ncol, nlev, 16).  Returns OLR, surface downward flux, the full
    profiles and the heating rate.
    """
    T = e["T"][sl]; Q = e["Q"][sl]; bs, nlev = T.shape
    ph = e["p_half"][sl]; dp = e["dp"][sl]
    ts = T[:, -1] if ts is None else np.asarray(ts)
    cf = np.zeros((bs, nlev)) if cloud_fraction is None else cloud_fraction
    tl = np.zeros((bs, nlev, 16)) if tau_lw is None else tau_lw
    pth = np.empty((bs, nlev + 1))
    pth[:, 0] = T[:, 0] - 10.0
    pth[:, 1:-1] = 0.5 * (T[:, :-1] + T[:, 1:])
    pth[:, -1] = ts
    col = lambda a: _to(a, dt, dev).t().contiguous()        # (bs, nlev) -> (nlev, bs)
    inp = RadLSWInputs(
        emis=torch.full((bs,), 0.98, dtype=dt, device=dev),
        emiw=torch.full((bs,), 0.95, dtype=dt, device=dev),
        albd=torch.full((bs,), SURFACE_ALBEDO, dtype=dt, device=dev),
        albp=torch.full((bs,), SURFACE_ALBEDO, dtype=dt, device=dev),
        pts=_to(ts, dt, dev),
        cloud_fraction=col(cf), pap=col(e["p_full"][sl]), paph=col(ph), pdp=col(dp),
        pt=col(T), pth=_to(pth, dt, dev).t().contiguous(), pq=col(Q),
        co2=torch.full((nlev, bs), CO2_MMR, dtype=dt, device=dev),
        ch4=torch.full((nlev, bs), CH4_MMR, dtype=dt, device=dev),
        n2o=torch.full((nlev, bs), N2O_MMR, dtype=dt, device=dev),
        no2=torch.zeros((nlev, bs), dtype=dt, device=dev),
        cfc11=torch.zeros((nlev, bs), dtype=dt, device=dev),
        cfc12=torch.zeros((nlev, bs), dtype=dt, device=dev),
        cfc22=torch.zeros((nlev, bs), dtype=dt, device=dev),
        ccl4=torch.zeros((nlev, bs), dtype=dt, device=dev),
        o3_mmr=col(e["O3"][sl]), aer=None,
        tau_lw=_to(tl, dt, dev).permute(1, 0, 2).contiguous(), sw_optics=None)
    out = rrtm_rrtm_140gp(inp, novlp=1)
    fu = out["flux_up"].detach().cpu().numpy()
    fd = out["flux_down"].detach().cpu().numpy()
    return dict(fd=fd, fu=fu, olr=fu[:, 0], sfc_down=fd[:, -1],
                heat=heating_rate(fd - fu, dp, Q))


__all__ = ["run_sw", "run_lw", "heating_rate", "combine_cloud_sw_optics", "solar_angle_model", "solar_angle_model_torch",
           "CO2_VMR", "CO2_MMR", "SURFACE_ALBEDO", "AEROSOL_OD", "CLEAR_CLOUD_FRACTION", "CLEAR_CLOUD_TAU",
           "CLEAR_CLOUD_OMEGA", "CLEAR_CLOUD_G", "MU0_FLOOR", "RRAE"]
