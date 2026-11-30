"""RADINA — radiation interface from callpar to LW + SW schemes.

Fortran reference: radina.F90 (424 lines) and the input preparation of radlsw.F90.

Orchestrates:
  1. Half-level temperature interpolation (pressure-weighted, radina.F90)
  2. Solar zenith angle: curvature-corrected cosine for the path length,
     geometric cosine for the insolation (radina.F90, radheat.F90)
  3. Humidity / cloud safety clamps; in-cloud condensate (radlsw.F90)
  4. Ozone (given, or radozc) and aerosols (a small background; radaca is not ported)
  5. LW chain: ECRT → SETCOEF → GASABS → RTRN1A, with the cloud optical thickness of radlsw.F90
  6. SW chain: the six-band scheme with the cloud optics of radlsw.F90
  7. Fluxes in the convention of the model

Units follow the model.  ``RadinaState`` takes the gases as volume mixing ratios
as the model's configuration does (``RCCO2`` &c.); ``surdi.F90`` forms ``RCARDI =
RCCO2 RMCO2 / RMD`` and ``radina.F90`` passes it to ``radlsw.F90`` as ``PCCO2``
(kg/kg), which ``radlsw.F90`` hands to both schemes.  So both schemes receive
the mass mixing ratio.  The shortwave scheme is run with ``ZAMU0 = RRAE /
(sqrt(mu0**2 + RRAE (RRAE + 2)) - mu0)`` (``RRAE = 0.1277E-02``, ``surdi.F90``),
the secant of a spherical shell; the model keeps the transmissivity from this
call and multiplies it by the geometric cosine (``radheat.F90``), which is what
``radina`` returns: the fluxes carry the geometric insolation.

All arrays are TOA→surface (vertical axis first), matching OpenIFS convention.
"""
from __future__ import annotations

import math
import torch
from dataclasses import dataclass

from .radlsw_inputs import RadLSWInputs
from .rrtm_lw.driver import rrtm_rrtm_140gp
from .classic_sw.driver import sw_solver
from .radlsw_cloud_lw_optics import cloud_lw_optical_thickness


@dataclass
class RadinaState:
    """All inputs to RADINA, matching the Fortran argument list.

    All 2-D state arrays are (nlon, nlev) TOA→surface.
    Half-level arrays are (nlon, nlev+1).  Cloud water contents are grid-box means.
    """
    # ── Grid ──
    nlev: int
    nlon: int
    pgemu: torch.Tensor          # (nlon,) sine of latitude
    pslm: torch.Tensor           # (nlon,) land-sea mask [0=sea, 1=land]

    # ── Pressure ──
    paprs: torch.Tensor          # (nlon, nlev+1) half-level pressure [Pa]
    paprsf: torch.Tensor         # (nlon, nlev)   full-level pressure [Pa]
    pdp: torch.Tensor            # (nlon, nlev)   layer thickness [Pa]

    # ── Thermodynamics ──
    pt: torch.Tensor             # (nlon, nlev) full-level T [K]
    pts: torch.Tensor            # (nlon,)       surface T [K]
    pq: torch.Tensor             # (nlon, nlev) specific humidity [kg/kg]
    pqs: torch.Tensor            # (nlon, nlev) saturation q [kg/kg]

    # ── Cloud condensate (grid-box means) ──
    pclfr: torch.Tensor          # (nlon, nlev) cloud fraction
    pqiwp: torch.Tensor          # (nlon, nlev) ice water [kg/kg]
    pqlwp: torch.Tensor          # (nlon, nlev) liquid water [kg/kg]
    pqrwp: torch.Tensor          # (nlon, nlev) rain water [kg/kg]
    pqswp: torch.Tensor          # (nlon, nlev) snow water [kg/kg]

    # ── Surface ──
    palbd: torch.Tensor          # (nlon, 6) diffuse albedo per SW band
    palbp: torch.Tensor          # (nlon, 6) direct albedo per SW band
    pemir: torch.Tensor          # (nlon,) LW emissivity (non-window)
    pemiw: torch.Tensor          # (nlon,) LW emissivity (window)
    pmu0: torch.Tensor           # (nlon,) geometric cosine of the solar zenith angle

    # ── CCN ──
    pccnl: torch.Tensor          # (nlon,) CCN over land
    pccno: torch.Tensor          # (nlon,) CCN over ocean

    # ── Well-mixed gases, volume mixing ratios (nlon, nlev) or None for the defaults ──
    co2_vmr: torch.Tensor | None = None
    ch4_vmr: torch.Tensor | None = None
    n2o_vmr: torch.Tensor | None = None

    # ── Ozone mass mixing ratio (nlon, nlev); if None, the radozc climatology ──
    o3_mmr: torch.Tensor | None = None


@dataclass
class RadinaOutput:
    """RADINA outputs: fluxes in W/m2, TOA→surface, with the geometric insolation."""
    # LW fluxes (nlon, nlev+1)
    pemtd: torch.Tensor          # total downward LW flux
    pemtc: torch.Tensor          # clear-sky downward LW flux
    pemtu: torch.Tensor          # total upward LW flux (pemtu[:, 0] is the OLR)
    # SW fluxes (nlon, nlev+1)
    ptrso: torch.Tensor          # total downward SW flux
    ptrsoc: torch.Tensor         # clear-sky downward SW flux
    # Scalars
    pemit: torch.Tensor          # (nlon,) surface broadband LW emissivity
    pdsrp: torch.Tensor          # (nlon,) direct SW at surface
    pfrted: torch.Tensor         # (nlon,) surface downwelling LW flux
    ptrsod: torch.Tensor         # (nlon,) surface SW transmissivity (as the model stores it)
    pth: torch.Tensor            # (nlon, nlev+1) half-level temperature
    # Heating rates (K/day from the flux divergence)
    heat_lw: torch.Tensor        # (nlon, nlev)
    heat_sw: torch.Tensor        # (nlon, nlev)


# ── Constants of the model ──────────────────────────────────────────────
_RRAE = 1.277e-3    # surdi.F90: RRAE, atmosphere scale height over Earth radius
_RII0 = 1361.0      # solar constant W/m2
_REPH2O = 1e-12     # surdi.F90
_REPCLC = 1e-12     # surdi.F90: cloud fraction for the rain/snow division of radina.F90
_REPSC = 1e-4       # suecrad.F90 (YOERDU%REPSC): cloud fraction above which radlsw.F90
                    # divides the grid-box condensate by the cloud fraction
_M_AIR, _M_CO2, _M_CH4, _M_N2O = 28.9644, 44.0095, 16.0425, 44.0128
_RCCARDI = 348e-6   # default volume mixing ratios (configuration values)
_RCH4 = 1.65e-6
_RN2O = 0.306e-6


def _interp_half_level_temp(
    pt: torch.Tensor,       # (nlon, nlev) full-level T
    paprsf: torch.Tensor,   # (nlon, nlev) full-level pressure
    paprs: torch.Tensor,    # (nlon, nlev+1) half-level pressure
    pts: torch.Tensor,      # (nlon,) surface T
) -> torch.Tensor:
    """Half-level temperatures of radina.F90 (section 2), top-down (nlon, nlev+1)."""
    nlon, nlev = pt.shape
    dt = pt.dtype
    dev = pt.device
    pth = torch.zeros(nlon, nlev + 1, dtype=dt, device=dev)

    for jk in range(1, nlev):
        z1s = paprsf[:, jk - 1] * (paprsf[:, jk] - paprs[:, jk])
        z2s = paprsf[:, jk] * (paprs[:, jk] - paprsf[:, jk - 1])
        z3s = paprs[:, jk] * (paprsf[:, jk] - paprsf[:, jk - 1])
        pth[:, jk] = (pt[:, jk - 1] * z1s + pt[:, jk] * z2s) / z3s

    # Top: linear extrapolation from the first full level through the first half-level;
    # the denominator paprsf[:, 0] - paprs[:, 1] is negative by construction and must not
    # be clamped (a clamp to a positive floor produced temperatures of 1e11 K).
    pth[:, 0] = pt[:, 0] - paprsf[:, 0] * (pt[:, 0] - pth[:, 1]) / (paprsf[:, 0] - paprs[:, 1])

    pth[:, nlev] = pts
    return pth


def _earth_curvature_mu0(pmu0: torch.Tensor) -> torch.Tensor:
    """Curvature-corrected cosine of the zenith angle, radina.F90 section 3 (differentiable)."""
    zcrae = _RRAE * (_RRAE + 2.0)
    # 1/(s-m) = (s+m)/(s^2-m^2) with s^2-m^2 = zcrae: no cancellation near pmu0 = 1;
    # for pmu0 = 0 this gives RRAE/sqrt(zcrae), the value radina.F90 uses for night
    return (torch.sqrt(pmu0 ** 2 + zcrae) + pmu0) / (_RRAE + 2.0)


def _safety_clamps(state: RadinaState) -> dict:
    """Security computations of radina.F90 section 3.3."""
    zqs = state.pqs.clamp(min=2.0 * _REPH2O)
    zq = state.pq.clamp(min=2.0 * _REPH2O)
    zq = torch.where(state.pq > state.pqs * (1.0 - _REPH2O), state.pqs * (1.0 - _REPH2O), zq)
    zclfr = state.pclfr.clamp(0.0, 1.0)
    zqlwp = state.pqlwp.clamp(min=_REPH2O)
    zqiwp = state.pqiwp.clamp(min=_REPH2O)
    # rain and snow in cloud: the test and the division use the cloud fraction as given
    zqrwp = torch.where(state.pclfr > _REPCLC, state.pqrwp / state.pclfr.clamp(min=_REPCLC),
                        torch.zeros_like(state.pqrwp))
    zqswp = torch.where(state.pclfr > _REPCLC, state.pqswp / state.pclfr.clamp(min=_REPCLC),
                        torch.zeros_like(state.pqswp))
    return dict(q=zq, qs=zqs, clfr=zclfr, qiwp=zqiwp, qlwp=zqlwp, qrwp=zqrwp, qswp=zqswp)


def _in_cloud_water(clfr: torch.Tensor, qlwp: torch.Tensor, qiwp: torch.Tensor) -> tuple:
    """In-cloud liquid and ice water content (kg/kg) of radlsw.F90 section 2.2: the grid-box
    content divided by the cloud fraction where it exceeds REPSC, else zero.  radlsw.F90 uses
    the cloud fraction after the clamps of radina.F90 and the water content as given."""
    cloudy = clfr > _REPSC
    frac = clfr.clamp(min=_REPSC)
    q_liq = torch.where(cloudy, qlwp.clamp(min=0.0) / frac, torch.zeros_like(qlwp))
    q_ice = torch.where(cloudy, qiwp.clamp(min=0.0) / frac, torch.zeros_like(qiwp))
    return q_liq, q_ice


def _build_sw_inputs(state: "RadinaState", clamped: dict, o3_mmr: torch.Tensor,
                     zamu0: torch.Tensor, co2_mmr: torch.Tensor, q_liq: torch.Tensor, q_ice: torch.Tensor,
                     cloud_optics: bool = True) -> dict:
    """Keyword arguments of ``sw_solver``: the inputs radlsw.F90 gives the shortwave scheme."""
    nlev, nlon = state.nlev, state.nlon
    dt, dev = state.pt.dtype, state.pt.device
    nsw = 6

    pcldsw = clamped["clfr"]
    if not cloud_optics:
        pcldsw = torch.zeros_like(pcldsw)

    # POZON is the ozone content of the layer (kg/kg Pa); radlsw.F90: ZOZ = POZON 46.6968 / RG
    poz = (o3_mmr * state.pdp) * 46.6968 / 9.80665          # (nlon, nlev) cm atm

    # Tegen aerosol: not ported (radaca); a small background as for NAER = 0
    aer = torch.full((nlon, 6, nlev), 1e-30, dtype=dt, device=dev)

    if cloud_optics:
        from .radlsw_sw_cloud_optics import sw_cloud_optical_properties, combine_cloud_sw_optics
        sw_opt = sw_cloud_optical_properties(
            q_liquid=q_liq.t(), q_ice=q_ice.t(), pressure=state.paprsf.t(), temperature=state.pt.t(),
            dp=state.pdp.t(), land_sea_mask=state.pslm, dtype=dt)
        # (nlev, nlon, nsw) -> (nlon, nsw, nlev); cloud-free cells keep tau = 0, omega = 1, g = 0
        ztau, zomega, zcg = (t.permute(1, 2, 0) for t in combine_cloud_sw_optics(sw_opt))
        pcg, pomega, ptau = zcg.contiguous(), zomega.contiguous(), ztau.contiguous()
    else:
        pcg = torch.zeros(nlon, nsw, nlev, dtype=dt, device=dev)
        pomega = torch.zeros(nlon, nsw, nlev, dtype=dt, device=dev)
        ptau = torch.zeros(nlon, nsw, nlev, dtype=dt, device=dev)

    return dict(
        p_half=state.paprs, temp=state.pt, q_h2o=clamped["q"],
        q_co2_vmr=co2_mmr,                      # PCARDI of swu.F90: the mass mixing ratio
        mu0=zamu0, albd=state.palbd, albp=state.palbp,
        pcldsw=pcldsw, aer=aer, poz=poz,
        pcg=pcg, pomega=pomega, ptau=ptau, pqs=clamped["qs"],
    )


def radina(state: RadinaState, novlp: int = 1) -> RadinaOutput:
    """Main radiation interface — from model state to LW + SW fluxes.

    Args:
        state: RadinaState with all model fields (TOA→surface ordering).
        novlp: cloud overlap scheme of the longwave chain (1 = maximum-random).

    Returns:
        RadinaOutput with LW/SW fluxes at half-levels in the convention of the model.
    """
    nlev, nlon = state.nlev, state.nlon
    dt, dev = state.pt.dtype, state.pt.device

    # ── 1. Half-level temperature ──
    pth = _interp_half_level_temp(state.pt, state.paprsf, state.paprs, state.pts)

    # ── 2. Solar zenith angle: corrected for the path, geometric for the insolation ──
    zamu0 = _earth_curvature_mu0(state.pmu0)
    day = state.pmu0 > 1e-10
    scale = torch.where(day, state.pmu0 / zamu0, torch.zeros_like(zamu0))   # (nlon,)

    # ── 3. Security computations ──
    clamped = _safety_clamps(state)

    # ── 4. Ozone ──
    if state.o3_mmr is not None:
        o3_mmr = state.o3_mmr                                  # (nlon, nlev)
    else:
        from .radozc import radozc
        o3_layer = radozc(state.paprs, state.pgemu)            # (nlon, nlev) Pa·kg/kg
        o3_mmr = o3_layer / state.pdp.clamp(min=1.0)           # → kg/kg

    # ── 5. Gases: volume mixing ratios in, mass mixing ratios to the schemes (surdi.F90) ──
    def mmr(vmr, default, m):
        v = vmr if vmr is not None else torch.full((nlon, nlev), default, dtype=dt, device=dev)
        return v * (m / _M_AIR)

    co2, ch4, n2o = mmr(state.co2_vmr, _RCCARDI, _M_CO2), mmr(state.ch4_vmr, _RCH4, _M_CH4), mmr(state.n2o_vmr, _RN2O, _M_N2O)

    # ── 6. Cloud water in cloud and the longwave cloud optical thickness (radlsw.F90) ──
    q_liq, q_ice = _in_cloud_water(clamped["clfr"], state.pqlwp, state.pqiwp)
    tau_lw = cloud_lw_optical_thickness(q_liq.t(), q_ice.t(), pressure=state.paprsf.t(), temperature=state.pt.t(),
                                        dp=state.pdp.t(), land_sea_mask=state.pslm, dtype=dt, diffc=False)  # (nlev, nlon, 16)

    # ── 7. LW chain ──
    inputs = RadLSWInputs(
        emis=state.pemir, emiw=state.pemiw,
        albd=state.palbd, albp=state.palbp,
        pts=state.pts,
        cloud_fraction=clamped["clfr"].t(),           # (nlev, nlon)
        pap=state.paprsf.t(),                          # (nlev, nlon)
        paph=state.paprs.t(),                          # (nlev+1, nlon)
        pdp=state.pdp.t(),                             # (nlev, nlon)
        pt=state.pt.t(),                               # (nlev, nlon)
        pth=pth.t(),                                   # (nlev+1, nlon)
        pq=clamped["q"].t(),                           # (nlev, nlon)
        co2=co2.t(), ch4=ch4.t(), n2o=n2o.t(),
        no2=torch.zeros(nlev, nlon, dtype=dt, device=dev),
        cfc11=torch.zeros(nlev, nlon, dtype=dt, device=dev),
        cfc12=torch.zeros(nlev, nlon, dtype=dt, device=dev),
        cfc22=torch.zeros(nlev, nlon, dtype=dt, device=dev),
        ccl4=torch.zeros(nlev, nlon, dtype=dt, device=dev),
        o3_mmr=o3_mmr.t(),                            # (nlev, nlon)
        aer=torch.full((nlev, nlon, 6), 1e-30, dtype=dt, device=dev),
        tau_lw=tau_lw,
        sw_optics=None,
    )
    lw_out = rrtm_rrtm_140gp(inputs, novlp=novlp)

    pemtd = lw_out["flux_down"]                     # total downward LW (nlon, nlev+1)
    pemtu = lw_out["flux_up"]                       # total upward LW
    pemtc = lw_out["flux_down_clear"]               # clear-sky downward LW
    pemit = lw_out["emissivity"]
    pfrted = pemtd[:, -1]                           # surface downwelling LW

    # ── 8. SW chain: scheme run with ZAMU0, fluxes with the geometric insolation ──
    sw_kwargs = _build_sw_inputs(state, clamped, o3_mmr, zamu0, co2, q_liq, q_ice, cloud_optics=True)
    sw_out = sw_solver(**sw_kwargs)
    s2 = scale[:, None]
    ptrso = sw_out["fd_total"] * s2                 # total downward SW (nlon, nlev+1)
    ptrsoc = sw_out["fc_band"].sum(dim=0) * s2      # clear-sky downward SW
    ptrsod = sw_out["fd_total"][:, -1] / (_RII0 * zamu0)   # transmissivity, as radina.F90 stores it
    pdsrp = sw_out["fd_band"].sum(dim=0)[:, -1] * s2      # direct at surface

    # ── 9. Heating rates (K/day) from the flux divergence ──
    g, cp, sec_per_day = 9.80665, 1004.7, 86400.0
    dp_3d = torch.clamp(state.pdp, min=1.0)          # (nlon, nlev)

    lw_net = lw_out["flux_down"] - lw_out["flux_up"]          # downward positive
    sw_net = (sw_out["fd_total"] - sw_out["fu_total"]) * s2
    div_lw = lw_net[:, :-1] - lw_net[:, 1:]           # energy absorbed in the layer
    div_sw = sw_net[:, :-1] - sw_net[:, 1:]
    heat_lw = g / cp * div_lw / dp_3d * sec_per_day
    heat_sw = g / cp * div_sw / dp_3d * sec_per_day

    return RadinaOutput(
        pemtd=pemtd, pemtc=pemtc, pemtu=pemtu,
        ptrso=ptrso, ptrsoc=ptrsoc,
        pemit=pemit, pdsrp=pdsrp,
        pfrted=pfrted, ptrsod=ptrsod,
        pth=pth,
        heat_lw=heat_lw, heat_sw=heat_sw,
    )
