#!/usr/bin/env python3
"""Global shortwave and longwave radiative sensitivities on ERA5 columns.

Computes, by default for every column of the ERA5 state (720 x 360 = 259 200
columns of 0.25 by 1 degree; ``GRAD_LAT_STEP`` and ``GRAD_LON_STEP`` select a
subsample), the surface downward shortwave flux, the outgoing longwave
radiation, the column water vapour and the first derivatives of the two fluxes
with respect to the surface-level temperature, the surface-level specific
humidity and the cosine of the solar zenith angle (shortwave) and to the
surface skin temperature (longwave).  The derivatives come from one backward
pass per batch of columns.  An independent central finite-difference
cross-check is made at one daylit column.

Shortwave quantities are defined on the daylit columns only; night columns are
left as NaN.  Output (``$RAD_OUT``): ``global_gradients_v2.npz`` (maps) and
``global_gradients_v2_summary.json``.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))
from path_config import setup_paths  # noqa: E402

setup_paths()
from era5_common import ERA5_NC_DEFAULT, load_era5, o3_cm_atm  # noqa: E402
from rad_runners import (AEROSOL_OD, CH4_MMR, CLEAR_CLOUD_FRACTION, CLEAR_CLOUD_G, CLEAR_CLOUD_OMEGA,  # noqa: E402
                         CLEAR_CLOUD_TAU, CO2_MMR, N2O_MMR, SURFACE_ALBEDO, MU0_FLOOR, solar_angle_model_torch)
from openifs_radiation.classic_sw.driver import sw_solver  # noqa: E402
from openifs_radiation.rrtm_lw.driver import rrtm_rrtm_140gp  # noqa: E402
from openifs_radiation.rrtm_lw.ecrt import RadLSWInputs  # noqa: E402

LAT_STEP, LON_STEP = int(os.environ.get("GRAD_LAT_STEP", "1")), int(os.environ.get("GRAD_LON_STEP", "1"))
BATCH = int(os.environ.get("GRAD_BATCH", "4096"))
FD_COLUMN = (-22.0, 180.0)          # daylit column used for the finite-difference check


def to(a, dt, dev):
    return torch.from_numpy(np.ascontiguousarray(a)).to(dt).to(dev)


def sw_batch(e, sl, poz, dt, dev, grad=True, mu0=None):
    """Surface SW flux and its derivatives with respect to the geometric cosine of the
    zenith angle and to temperature and humidity at the surface level.  The scheme runs
    with the curvature-corrected angle and the flux keeps the geometric insolation, as the
    model's interface does (``solar_angle_model_torch``)."""
    n, k = e["T"][sl].shape
    mu = e["mu0"][sl] if mu0 is None else np.asarray(mu0)
    T = to(e["T"][sl], dt, dev); Q = to(e["Q"][sl], dt, dev); M = to(mu, dt, dev)
    if grad:
        T.requires_grad_(True); Q.requires_grad_(True); M.requires_grad_(True)
    zamu0, scale = solar_angle_model_torch(M)
    out = sw_solver(
        p_half=to(e["p_half"][sl], dt, dev), temp=T, q_h2o=Q,
        q_co2_vmr=torch.full((n, k), CO2_MMR, dtype=dt, device=dev), mu0=zamu0,
        albd=torch.full((n, 6), SURFACE_ALBEDO, dtype=dt, device=dev),
        albp=torch.full((n, 6), SURFACE_ALBEDO, dtype=dt, device=dev),
        pcldsw=torch.full((n, k), CLEAR_CLOUD_FRACTION, dtype=dt, device=dev),
        aer=torch.full((n, 6, k), AEROSOL_OD, dtype=dt, device=dev), poz=to(poz, dt, dev),
        pcg=torch.full((n, 6, k), CLEAR_CLOUD_G, dtype=dt, device=dev),
        pomega=torch.full((n, 6, k), CLEAR_CLOUD_OMEGA, dtype=dt, device=dev),
        ptau=torch.full((n, 6, k), CLEAR_CLOUD_TAU, dtype=dt, device=dev),
        pqs=to(e["QS"][sl], dt, dev))
    return out["fd_total"][:, -1] * scale, (T, Q, M)


def lw_batch(e, sl, dt, dev, grad=True, ts=None):
    """OLR and its derivative with respect to the surface skin temperature."""
    T, Q, n, k = e["T"][sl], e["Q"][sl], e["T"][sl].shape[0], e["nlev"]
    ts = T[:, -1] if ts is None else np.asarray(ts)
    pth = np.empty((n, k + 1)); pth[:, 0] = T[:, 0] - 10.0
    pth[:, 1:-1] = 0.5 * (T[:, :-1] + T[:, 1:]); pth[:, -1] = ts
    col = lambda a: to(a, dt, dev).t().contiguous()
    full = lambda v: torch.full((k, n), v, dtype=dt, device=dev)
    ts_t = to(ts, dt, dev)
    if grad:
        ts_t.requires_grad_(True)
    inp = RadLSWInputs(
        emis=torch.full((n,), 0.98, dtype=dt, device=dev), emiw=torch.full((n,), 0.95, dtype=dt, device=dev),
        albd=torch.full((n,), SURFACE_ALBEDO, dtype=dt, device=dev), albp=torch.full((n,), SURFACE_ALBEDO, dtype=dt, device=dev),
        pts=ts_t, cloud_fraction=torch.zeros((k, n), dtype=dt, device=dev),
        pap=col(e["p_full"][sl]), paph=col(e["p_half"][sl]), pdp=col(e["dp"][sl]), pt=col(T), pth=col(pth), pq=col(Q),
        co2=full(CO2_MMR), ch4=full(CH4_MMR), n2o=full(N2O_MMR),
        no2=torch.zeros((k, n), dtype=dt, device=dev), cfc11=torch.zeros((k, n), dtype=dt, device=dev),
        cfc12=torch.zeros((k, n), dtype=dt, device=dev), cfc22=torch.zeros((k, n), dtype=dt, device=dev),
        ccl4=torch.zeros((k, n), dtype=dt, device=dev), o3_mmr=col(e["O3"][sl]), aer=None,
        tau_lw=torch.zeros((k, n, 16), dtype=dt, device=dev), sw_optics=None)
    out = rrtm_rrtm_140gp(inp, novlp=1)
    return out["flux_up"][:, 0], ts_t


def fd_check(e, poz, c, dt, dev):
    """Central finite differences of the four derivatives at column ``c``."""
    e1 = {k: (v[c:c + 1] if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == e["ncol"] else v)
          for k, v in e.items()}
    e1["ncol"] = 1
    sl1, fd = slice(0, 1), {}
    cases = [("T", "T", (0, -1), 1e-3), ("Q", "Q", (0, -1), 1e-5), ("mu0", "mu0", (0,), 1e-5)]
    with torch.no_grad():
        for name, key, idx, eps in cases:
            vals = []
            for s in (1.0, -1.0):
                ep = dict(e1); a = e1[key].copy(); a[idx] += s * eps
                ep[key] = a
                f, _ = sw_batch(ep, sl1, poz[c:c + 1], dt, dev, grad=False)
                vals.append(f.item())
            fd[name] = (vals[0] - vals[1]) / (2 * eps)
        vals = []
        for s in (1.0, -1.0):
            o, _ = lw_batch(e1, sl1, dt, dev, grad=False, ts=np.array([e1["T"][0, -1] + s * 1e-3]))
            vals.append(o.item())
        fd["Ts"] = (vals[0] - vals[1]) / 2e-3
    return fd


def main():
    t0 = time.time()
    nc_path = sys.argv[1] if len(sys.argv) > 1 else ERA5_NC_DEFAULT
    dev, dt = os.environ.get("RAD_DEVICE", "cuda"), torch.float64
    nlat, nlon = 720, 360
    li, lj = np.arange(0, nlat, LAT_STEP), np.arange(0, nlon, LON_STEP)
    if len(li) == nlat and len(lj) == nlon:
        e = load_era5(nc_path, with_clouds=False)                 # every column, latitude-major
    else:
        e = load_era5(nc_path, i_lat=np.repeat(li, len(lj)), i_lon=np.tile(lj, len(li)), with_clouds=False)
    poz = o3_cm_atm(e["O3"], e["p_half"])
    ncol = e["ncol"]
    print(f"{ncol} columns ({len(li)}x{len(lj)}), loaded in {time.time()-t0:.0f}s", flush=True)
    t1 = time.time()                                  # the gradients are timed without the loading of the input

    keys = ("sw_sfc", "lw_olr", "grad_T", "grad_Q", "grad_mu0", "lw_grad_Ts", "pw", "q_sfc")
    res = {k: np.full(ncol, np.nan) for k in keys}
    res["pw"][...] = (e["Q"] * e["dp"] / 9.80665).sum(axis=1)          # column water vapour (kg m-2)
    res["q_sfc"][...] = e["Q"][:, -1]
    for i0 in range(0, ncol, BATCH):
        sl = slice(i0, min(i0 + BATCH, ncol))
        f, (T, Q, M) = sw_batch(e, sl, poz[sl], dt, dev)
        f.sum().backward()
        res["sw_sfc"][sl] = f.detach().cpu().numpy()
        res["grad_T"][sl] = T.grad[:, -1].cpu().numpy(); res["grad_Q"][sl] = Q.grad[:, -1].cpu().numpy()
        res["grad_mu0"][sl] = M.grad.cpu().numpy()
        o, ts = lw_batch(e, sl, dt, dev)
        o.sum().backward()
        res["lw_olr"][sl] = o.detach().cpu().numpy(); res["lw_grad_Ts"][sl] = ts.grad.cpu().numpy()
        print(f"  {min(i0+BATCH, ncol)}/{ncol}  {time.time()-t0:.0f}s", flush=True)
    t_grad = time.time() - t1

    night = e["mu0"] <= MU0_FLOOR
    for k in ("sw_sfc", "grad_T", "grad_Q", "grad_mu0"):
        res[k][night] = np.nan

    c = int(np.argmin((e["lat"] - FD_COLUMN[0]) ** 2 + (e["lon"] - FD_COLUMN[1]) ** 2))
    fd = fd_check(e, poz, c, dt, dev)
    ag = {"T": float(res["grad_T"][c]), "Q": float(res["grad_Q"][c]), "mu0": float(res["grad_mu0"][c]),
          "Ts": float(res["lw_grad_Ts"][c])}
    rel = {k: abs(fd[k] - ag[k]) / abs(ag[k]) for k in fd}
    print("FD cross-check at lat %.3f lon %.1f (mu0 %.3f): " % (e["lat"][c], e["lon"][c], e["mu0"][c]) +
          "; ".join("%s fd %.6e autograd %.6e rel %.1e" % (k, fd[k], ag[k], rel[k]) for k in fd), flush=True)

    shape = (len(li), len(lj))
    m2 = lambda a: a.reshape(shape)
    lats, lons = e["lat_axis"][li], e["lon_axis"][lj]
    out = Path(os.environ.get("RAD_OUT", _HERE)); out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "global_gradients_v2.npz", lats=lats, lons=lons, mu0=m2(e["mu0"]),
                        **{k: m2(v) for k, v in res.items()})
    day = ~night
    w = np.cos(np.deg2rad(e["lat"]))
    stats = lambda a, msk=day: dict(min=float(np.nanmin(a[msk])), max=float(np.nanmax(a[msk])),
                                    mean=float(np.sum(a[msk] * w[msk]) / np.sum(w[msk])), n=int(msk.sum()))
    summary = dict(ncol=int(ncol), grid=f"{len(li)}x{len(lj)} points, {LAT_STEP * 0.25:g} deg lat x {LON_STEP:g} deg lon",
                   batch=BATCH,
                   mu0=[float(e["mu0"].min()), float(e["mu0"].max())], daylit_fraction=float(day.mean()),
                   sw_sfc=stats(res["sw_sfc"]), lw_olr=stats(res["lw_olr"], np.ones(ncol, bool)),
                   grad_mu0=stats(res["grad_mu0"]), grad_Q=stats(res["grad_Q"]), grad_T=stats(res["grad_T"]),
                   lw_grad_Ts=stats(res["lw_grad_Ts"], np.ones(ncol, bool)), lw_grad_Ts_day=stats(res["lw_grad_Ts"]),
                   lw_grad_Ts_night=stats(res["lw_grad_Ts"], night),
                   fd_check=dict(lat=float(e["lat"][c]), lon=float(e["lon"][c]), mu0=float(e["mu0"][c]), fd=fd,
                                 autograd=ag, rel_err=rel),
                   time_gradients_s=t_grad, time_load_s=t1 - t0, runtime_s=time.time() - t0)
    (out / "global_gradients_v2_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
