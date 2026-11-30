"""Driver-level check of ``radina`` (the interface the coupled model uses) against the
schemes run through the paper's runner with the inputs that radina.F90 and radlsw.F90
prepare.

Checked separately: the half-level temperature and the curvature-corrected zenith
angle of radina.F90 (against the formulas written out in numpy), the in-cloud
condensate of radlsw.F90, and then the whole driver: shortwave fluxes against
``rad_runners.run_sw`` (which follows the same conventions) and longwave fluxes
against the longwave chain fed with the driver's own half-level temperatures and
the longwave cloud optical thickness.  Also: gradients through the driver are
finite for the state variables and the zenith angle, by night as well as by day.
"""
from __future__ import annotations
import os
import sys
from pathlib import Path
import numpy as np
import pytest
import torch

_HERE = Path(__file__).resolve().parent
_PKG_ROOT = Path(next(p for p in (os.environ.get("RAD_ROOT"), _HERE.parent, _HERE.parent.parent / "radiation_solver")
                     if p and (Path(p) / "openifs_radiation").is_dir()))
sys.path[:0] = [str(_PKG_ROOT / "offline_ref"), str(_PKG_ROOT), str(_HERE.parent)]

from openifs_radiation import radina as R  # noqa: E402
from openifs_radiation.radina import RadinaState, radina  # noqa: E402
from openifs_radiation.rrtm_lw.driver import rrtm_rrtm_140gp  # noqa: E402
from openifs_radiation.rrtm_lw.ecrt import RadLSWInputs  # noqa: E402
from openifs_radiation.radlsw_cloud_lw_optics import cloud_lw_optical_thickness  # noqa: E402
from rad_runners import (run_sw, heating_rate, solar_angle_model, CO2_MMR, CH4_MMR, N2O_MMR, SURFACE_ALBEDO,  # noqa: E402
                         CLEAR_CLOUD_FRACTION, CLEAR_CLOUD_G, CLEAR_CLOUD_OMEGA, CLEAR_CLOUD_TAU)

RRAE, REPSC = 1.277e-3, 1e-4
M_CO2, M_CH4, M_N2O, M_AIR = 44.0095, 16.0425, 44.0128, 28.9644


def _state(nlev=30, nlon=4, seed=3, dev="cpu", dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.rand(*s, dtype=dtype, generator=g)
    paprs = 100.0 + 100025.0 * torch.linspace(0.0, 1.0, nlev + 1, dtype=dtype)[:, None].expand(-1, nlon).clone()
    paprsf = 0.5 * (paprs[:-1] + paprs[1:]); pdp = paprs[1:] - paprs[:-1]
    pt = 220.0 + 70.0 * torch.linspace(0.0, 1.0, nlev, dtype=dtype)[:, None].expand(-1, nlon).clone() + r(nlon, nlev).t() * 3
    pq = (1e-5 + 1e-2 * torch.linspace(0.0, 1.0, nlev, dtype=dtype)[:, None]) * (0.5 + r(nlon, nlev).t())
    pqs = pq * (1.5 + r(nlon, nlev).t())                    # the column is unsaturated
    cc = r(nlon, nlev).t() * (r(nlon, nlev).t() > 0.4)     # some cloudy layers, different in every column
    st = dict(nlev=nlev, nlon=nlon, pgemu=torch.linspace(-0.8, 0.8, nlon, dtype=dtype), pslm=(r(nlon) > 0.5).to(dtype),
              paprs=paprs.T.contiguous(), paprsf=paprsf.T.contiguous(), pdp=pdp.T.contiguous(), pt=pt.T.contiguous(),
              pts=pt.T[:, -1] + 1.0, pq=pq.T.contiguous(), pqs=pqs.T.contiguous(),
              pclfr=cc.T.contiguous(), pqiwp=(cc * 2e-5 * (r(nlon, nlev).t() + 0.2)).T.contiguous(),
              pqlwp=(cc * 2e-4 * (r(nlon, nlev).t() + 0.2)).T.contiguous(),
              pqrwp=torch.zeros(nlon, nlev, dtype=dtype), pqswp=torch.zeros(nlon, nlev, dtype=dtype),
              palbd=torch.full((nlon, 6), SURFACE_ALBEDO, dtype=dtype), palbp=torch.full((nlon, 6), SURFACE_ALBEDO, dtype=dtype),
              pemir=torch.full((nlon,), 0.98, dtype=dtype), pemiw=torch.full((nlon,), 0.95, dtype=dtype),
              pmu0=torch.tensor([0.0, 0.119, 0.62, 1.0][:nlon], dtype=dtype), pccnl=torch.full((nlon,), 900.0, dtype=dtype),
              pccno=torch.full((nlon,), 50.0, dtype=dtype),
              co2_vmr=torch.full((nlon, nlev), 348e-6, dtype=dtype), ch4_vmr=torch.full((nlon, nlev), 1.65e-6, dtype=dtype),
              n2o_vmr=torch.full((nlon, nlev), 0.306e-6, dtype=dtype),
              o3_mmr=(1e-8 + 2e-6 * torch.linspace(0, 1, nlev, dtype=dtype)[:, None] * (0.5 + r(nlon, nlev).t())).T.contiguous())
    return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in st.items()}


def _pth_fortran(pf, ph, T, ts):
    """radina.F90 section 2, numpy, one column (top-down)."""
    nlev = T.shape[0]; pth = np.empty(nlev + 1)
    for k in range(1, nlev):
        z1s = pf[k - 1] * (pf[k] - ph[k]); z2s = pf[k] * (ph[k] - pf[k - 1]); z3s = ph[k] * (pf[k] - pf[k - 1])
        pth[k] = (T[k - 1] * z1s + T[k] * z2s) / z3s
    pth[0] = T[0] - pf[0] * (T[0] - pth[1]) / (pf[0] - ph[1]); pth[nlev] = ts
    return pth


def test_half_level_temperature_is_that_of_radina():
    st = _state()
    pth = R._interp_half_level_temp(st["pt"], st["paprsf"], st["paprs"], st["pts"]).numpy()
    ref = np.stack([_pth_fortran(st["paprsf"][i].numpy(), st["paprs"][i].numpy(), st["pt"][i].numpy(), st["pts"][i].numpy())
                    for i in range(st["nlon"])])
    assert np.allclose(pth, ref, rtol=0, atol=1e-12)
    assert np.abs(pth[:, 0] - st["pt"].numpy()[:, 0]).max() < 50.0        # no extrapolation blow-up at the top
    assert np.isfinite(pth).all() and pth.min() > 100.0


def test_curvature_corrected_zenith_angle():
    mu0 = torch.tensor([0.0, 1e-11, 1e-4, 0.01, 0.119, 0.5, 0.9, 1.0], dtype=torch.float64)
    z = R._earth_curvature_mu0(mu0).numpy()
    zcrae = RRAE * (RRAE + 2.0)
    direct = np.where(mu0.numpy() > 1e-10, RRAE / (np.sqrt(mu0.numpy() ** 2 + zcrae) - mu0.numpy()), RRAE / np.sqrt(zcrae))
    assert np.allclose(z, direct, rtol=1e-8, atol=0)                  # the direct form loses digits near mu0 = 1
    assert abs(z[-1] - 1.0) < 1e-14                       # overhead sun is unchanged
    assert abs(z[0] - RRAE / np.sqrt(zcrae)) < 1e-15      # night: RRAE / sqrt(ZCRAE), about 0.025
    assert (np.diff(z) > -1e-15).all()                    # the corrected sun is never lower than the geometric one
    assert (np.diff(z[2:]) > 0).all()
    assert 1.0 / z[0] > 30.0                              # the slant path at the horizon is finite, about 40 air masses


def test_in_cloud_water_and_security():
    st = _state()
    clamped = R._safety_clamps(RadinaState(**st))
    q_liq, q_ice = R._in_cloud_water(clamped["clfr"], st["pqlwp"], st["pqiwp"])
    cf, lwp = st["pclfr"].numpy(), st["pqlwp"].numpy()
    ref = np.where(cf > REPSC, lwp / np.maximum(cf, REPSC), 0.0)
    assert np.allclose(q_liq.numpy(), ref, rtol=1e-15, atol=0)
    assert (q_liq.numpy()[cf <= REPSC] == 0).all()
    assert ((clamped["q"] <= st["pqs"] * (1.0 - 1e-12) + 1e-20).all() and (clamped["q"] >= 2e-12).all())
    assert (clamped["clfr"] >= 0).all() and (clamped["clfr"] <= 1).all()


def test_driver_against_the_runners_with_the_inputs_of_the_model():
    """Shortwave: the driver against ``run_sw`` with the same cloud optics and aerosol; longwave:
    the driver against the longwave chain fed with its own half-level temperatures."""
    st = _state(nlon=4, seed=5)
    nlon, nlev, dt = st["nlon"], st["nlev"], torch.float64
    state = RadinaState(**st)
    with torch.no_grad():
        out = radina(state, novlp=1)
    # ── shortwave ──
    cf = st["pclfr"]; clfr = cf.clamp(0.0, 1.0)
    cloudy = clfr > REPSC
    frac = clfr.clamp(min=REPSC)
    q_liq = torch.where(cloudy, st["pqlwp"].clamp(min=0) / frac, torch.zeros_like(cf))
    q_ice = torch.where(cloudy, st["pqiwp"].clamp(min=0) / frac, torch.zeros_like(cf))
    from openifs_radiation.radlsw_sw_cloud_optics import sw_cloud_optical_properties, combine_cloud_sw_optics
    sw_opt = sw_cloud_optical_properties(q_liquid=q_liq.t(), q_ice=q_ice.t(), pressure=st["paprsf"].t(), temperature=st["pt"].t(),
                                         dp=st["pdp"].t(), land_sea_mask=st["pslm"], dtype=dt)
    tau, om, cg = (t.permute(1, 2, 0).contiguous() for t in combine_cloud_sw_optics(sw_opt))
    tau_lw = cloud_lw_optical_thickness(q_liq.t(), q_ice.t(), pressure=st["paprsf"].t(), temperature=st["pt"].t(), dp=st["pdp"].t(),
                                        land_sea_mask=st["pslm"], dtype=dt, diffc=False)
    e = dict(T=st["pt"].numpy(), Q=st["pq"].numpy(), QS=st["pqs"].numpy(), O3=st["o3_mmr"].numpy(), p_half=st["paprs"].numpy(),
             dp=st["pdp"].numpy(), mu0=st["pmu0"].numpy(), ncol=nlon, nlev=nlev)
    poz = st["o3_mmr"] * st["pdp"] * 46.6968 / 9.80665
    swr = run_sw(e, slice(None), dev="cpu", mu0=st["pmu0"].numpy(), o3_layer=poz.numpy(), cloud_fraction=cf.numpy(),
                 cloud_tau=tau.numpy(), cloud_omega=om.numpy(), cloud_g=cg.numpy(), aerosol_od=1e-30)
    assert np.abs(out.ptrso.numpy() - swr["fd"]).max() < 1e-9
    assert np.abs(out.ptrso[:, -1].numpy() - swr["sfc_down"]).max() < 1e-9
    assert np.abs(out.heat_sw.numpy() - swr["heat"]).max() < 1e-9
    assert out.ptrso[0].abs().max().item() == 0.0                      # night (mu0 = 0): no shortwave flux
    _, scale = solar_angle_model(st["pmu0"].numpy())
    assert scale[0] == 0.0 and np.all(scale[1:] > 0.95) and np.all(scale[1:] <= 1.0)   # geometric insolation, corrected path
    # ── longwave ──
    pth = R._interp_half_level_temp(st["pt"], st["paprsf"], st["paprs"], st["pts"])
    full = lambda v: torch.full((nlev, nlon), v, dtype=dt)
    zero = lambda: torch.zeros((nlev, nlon), dtype=dt)
    inp = RadLSWInputs(emis=st["pemir"], emiw=st["pemiw"], albd=st["palbd"], albp=st["palbp"], pts=st["pts"],
                       cloud_fraction=clfr.t().contiguous(), pap=st["paprsf"].t().contiguous(), paph=st["paprs"].t().contiguous(),
                       pdp=st["pdp"].t().contiguous(), pt=st["pt"].t().contiguous(), pth=pth.t().contiguous(),
                       pq=st["pq"].t().contiguous(), co2=full(CO2_MMR), ch4=full(CH4_MMR), n2o=full(N2O_MMR),
                       no2=zero(), cfc11=zero(), cfc12=zero(), cfc22=zero(), ccl4=zero(),
                       o3_mmr=st["o3_mmr"].t().contiguous(), aer=None, tau_lw=tau_lw, sw_optics=None)
    lw = rrtm_rrtm_140gp(inp, novlp=1)
    assert np.abs(out.pemtd.numpy() - lw["flux_down"].numpy()).max() < 1e-9
    assert np.abs(out.pemtu.numpy() - lw["flux_up"].numpy()).max() < 1e-9
    # the clouds act in both schemes
    clear = RadLSWInputs(**{**inp.__dict__, "tau_lw": torch.zeros_like(tau_lw),
                            "cloud_fraction": torch.zeros_like(clfr).t().contiguous()})
    lw_clear = rrtm_rrtm_140gp(clear, novlp=1)["flux_up"][:, 0]
    assert (out.pemtu[:, 0] < lw_clear - 1.0).any()                     # clouds lower the OLR of the cloudy columns
    assert (out.ptrso[:, -1] < out.ptrsoc[:, -1] - 1.0).any()           # and the surface shortwave flux


def test_gradients_through_the_driver_are_finite():
    st = _state(nlon=3, seed=9)
    for k in ("pt", "pq", "pmu0", "pqlwp", "pclfr"):
        st[k] = st[k].clone().requires_grad_(True)
    out = radina(RadinaState(**st), novlp=1)
    for y in (out.ptrso[:, -1].sum(), out.pemtu[:, 0].sum(), out.pemtd[:, -1].sum()):
        for k in ("pt", "pq", "pmu0", "pqlwp", "pclfr"):
            st[k].grad = None
        y.backward(retain_graph=True)
        for k in ("pt", "pq", "pqlwp", "pclfr"):
            assert st[k].grad is not None and torch.isfinite(st[k].grad).all(), (k, y)
    assert st["pmu0"].grad is None or torch.isfinite(st["pmu0"].grad).all()
    out.ptrso[:, -1].sum().backward()
    assert st["pmu0"].grad[0].abs().item() == 0.0                      # night: the flux does not depend on the zenith angle
    assert st["pmu0"].grad[2].abs().item() > 0.0 and st["pqlwp"].grad[2].abs().sum().item() > 0.0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
