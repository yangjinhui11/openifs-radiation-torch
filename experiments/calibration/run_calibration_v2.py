#!/usr/bin/env python3
"""Controlled-recovery calibration experiments with the differentiable shortwave scheme.

Usage:  python3 run_calibration_v2.py {1,2,3}

The atmospheric columns come from the ERA5 state (``era5_common``), spread at
evenly spaced indices over the daylit belt, and the ozone is passed in the
layer units the scheme expects.  The experiments:

  1  surface albedo only, 32 clear-sky columns, truth 0.30, start 0.10
  2  surface albedo and a column-uniform cloud fraction, 16 columns with a
     fixed random cloud optical thickness (2-8, seed 7, levels 30-95),
     truth (0.25, 0.60), start (0.15, 0.20)
  3  six per-band scaling factors of a fixed cloud optical thickness profile,
     16 columns with cloud fraction 0.5, truth (1.3, 0.8, 1.1, 0.9, 1.2, 0.85)

Results are written to ``$RAD_OUT/calibration{,2d,6d}_results_v2.json``; the
two-dimensional run also writes the per-column flux residuals.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import netCDF4 as nc
import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))
from path_config import setup_paths  # noqa: E402

setup_paths()
from era5_common import ERA5_NC_DEFAULT, load_era5, o3_cm_atm, solar_zenith_cosine  # noqa: E402
from rad_runners import CLEAR_CLOUD_FRACTION, CLEAR_CLOUD_G, CLEAR_CLOUD_OMEGA, CLEAR_CLOUD_TAU, CO2_MMR, solar_angle_model  # noqa: E402
from openifs_radiation.classic_sw.driver import sw_solver  # noqa: E402


def daylit_columns(nc_path, ncol, mu_min):
    """Grid indices of ``ncol`` columns spread evenly over the daylit belt."""
    ds = nc.Dataset(nc_path)
    lat = np.asarray(ds.variables["lat"][:], dtype=np.float64)
    lon = np.asarray(ds.variables["lon"][:], dtype=np.float64)
    ds.close()
    mu = solar_zenith_cosine(lat[:, None], lon[None, :]).ravel()
    day = np.where(mu > mu_min)[0]
    pick = day[np.linspace(0, len(day) - 1, ncol).astype(int)]
    return pick // len(lon), pick % len(lon)


class Columns:
    def __init__(self, nc_path, ncol, mu_min, dev, dt):
        i_lat, i_lon = daylit_columns(nc_path, ncol, mu_min)
        e = load_era5(nc_path, i_lat=i_lat, i_lon=i_lon)
        self.ncol, self.nlev = e["ncol"], e["nlev"]
        to = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dt).to(dev)
        self.p_half, self.T, self.Q = to(e["p_half"]), to(e["T"]), to(e["Q"])
        self.poz = to(o3_cm_atm(e["O3"], e["p_half"]))
        self.pqs = to(e["QS"])                     # saturation specific humidity (IFS formula)
        # the scheme gets the inputs the model's interface prepares: CO2 as the mass mixing
        # ratio and the curvature-corrected zenith angle; the flux keeps the geometric insolation
        zamu0, scale = solar_angle_model(np.clip(e["mu0"], 0.05, 1.0))
        self.mu0, self.co2 = to(zamu0), torch.full((self.ncol, self.nlev), CO2_MMR, dtype=dt, device=dev)
        self.scale = to(scale)
        self.dev, self.dt, self.lat, self.lon, self.mu = dev, dt, e["lat"], e["lon"], e["mu0"]
        self.t_sfc = e["T"][:, -1]

    def flux(self, albedo, pcld, aer, pcg, pomega, ptau):
        """Surface flux (ncol,) and per-band surface flux (6, ncol) for one parameter setting."""
        out = sw_solver(p_half=self.p_half, temp=self.T, q_h2o=self.Q, q_co2_vmr=self.co2, mu0=self.mu0,
                        albd=albedo, albp=albedo, pcldsw=pcld, aer=aer, poz=self.poz,
                        pcg=pcg, pomega=pomega, ptau=ptau, pqs=self.pqs)
        return out["fd_total"][:, -1] * self.scale, out["fd_band"][:, :, -1] * self.scale[None, :]

    def const(self, *shape, v=0.0):
        return torch.full(shape, v, dtype=self.dt, device=self.dev)


def experiment1(c, dev):
    n, k = c.ncol, c.nlev
    const = lambda *s, v=0.0: c.const(*s, v=v)
    args = dict(pcld=const(n, k, v=CLEAR_CLOUD_FRACTION), aer=const(n, 6, k, v=1e-3), pcg=const(n, 6, k, v=CLEAR_CLOUD_G),
                pomega=const(n, 6, k, v=CLEAR_CLOUD_OMEGA), ptau=const(n, 6, k, v=CLEAR_CLOUD_TAU))
    run = lambda a: c.flux(a.expand(n, 6), **args)[0]
    truth, start = 0.30, 0.10
    with torch.no_grad():
        f_obs = run(torch.tensor(truth, dtype=c.dt, device=dev))
    alpha = torch.tensor(start, dtype=c.dt, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([alpha], lr=0.1, max_iter=20, line_search_fn="strong_wolfe")
    hist, n_eval, t0 = [], [0], time.time()

    def closure():
        n_eval[0] += 1
        opt.zero_grad()
        loss = ((run(alpha) - f_obs) ** 2).mean()
        loss.backward()
        hist.append(dict(eval=n_eval[0], alpha=alpha.item(), loss=loss.item(), grad=alpha.grad.item()))
        return loss

    for _ in range(8):
        opt.step(closure)
        print("  eval %d: alpha=%.6f loss=%.3e" % (n_eval[0], alpha.item(), hist[-1]["loss"]), flush=True)
        if hist[-1]["loss"] < 1e-8:
            break
    t_ag = time.time() - t0
    grid = np.linspace(0.05, 0.50, 19); losses = []
    t0 = time.time()
    with torch.no_grad():
        for a in grid:
            losses.append(((run(torch.tensor(a, dtype=c.dt, device=dev)) - f_obs) ** 2).mean().item())
    t_gs = time.time() - t0
    res = dict(nlev=k, ncol=n, mu0=[float(c.mu.min()), float(c.mu.max())], t_sfc=[float(c.t_sfc.min()), float(c.t_sfc.max())],
               alpha_true=truth, alpha_init=start,
               autograd=dict(alpha_recovered=alpha.item(), final_loss=hist[-1]["loss"], time_s=t_ag,
                             n_evals=n_eval[0], history=hist),
               grid_search=dict(alpha_recovered=float(grid[int(np.argmin(losses))]), final_loss=float(min(losses)),
                                time_s=t_gs, n_evals=len(grid), alphas=grid.tolist(), losses=losses))
    path = Path(os.environ.get("RAD_OUT", _HERE)) / "calibration_results_v2.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res))
    print("DONE exp1: alpha=%.6f in %d evals (%.0fs); grid %.4f in %d evals (%.0fs)"
          % (alpha.item(), n_eval[0], t_ag, res["grid_search"]["alpha_recovered"], len(grid), t_gs), flush=True)


def experiment2(c, dev):
    n, k = c.ncol, c.nlev
    const = lambda *s, v=0.0: c.const(*s, v=v)
    rng = np.random.default_rng(7)
    tau = torch.from_numpy(rng.uniform(2.0, 8.0, size=(n, k, 6)).astype(np.float64)).to(c.dt).to(dev)
    tau[:, :30, :] = 0.0; tau[:, 96:, :] = 0.0        # cloud-free outside levels 30-95 (top-down)
    tau = tau.permute(0, 2, 1).contiguous()        # (ncol, 6, nlev)
    fixed = dict(aer=const(n, 6, k, v=1e-3), pcg=const(n, 6, k, v=0.85), pomega=const(n, 6, k, v=0.9999),
                 ptau=tau)

    def run(theta):
        return c.flux(theta[0].expand(n, 6), theta[1].expand(n, k), **fixed)[0]

    truth = torch.tensor([0.25, 0.60], dtype=c.dt, device=dev)
    start = torch.tensor([0.15, 0.20], dtype=c.dt, device=dev)
    with torch.no_grad():
        f_obs = run(truth)
        f_init = run(start)
        sens = {}
        for name, i, h in (("alpha", 0, 0.01), ("cf", 1, 0.05)):
            d = torch.zeros(2, dtype=c.dt, device=dev); d[i] = h
            sens[name] = float(((run(start + d) - run(start - d)) / (2 * h)).mean())
    theta = start.clone().requires_grad_()
    opt = torch.optim.LBFGS([theta], lr=0.05, max_iter=20, line_search_fn="strong_wolfe")
    hist, n_eval, t0 = [], [0], time.time()

    def closure():
        n_eval[0] += 1
        opt.zero_grad()
        loss = ((run(theta) - f_obs) ** 2).mean()
        loss.backward()
        hist.append(dict(eval=n_eval[0], loss=loss.item(), theta=theta.detach().tolist(), grad=theta.grad.tolist(),
                         s_rel_err=float((theta.detach() - truth).norm() / truth.norm())))
        return loss

    for _ in range(10):
        opt.step(closure)
        h = hist[-1]
        print("  eval %d: theta=[%.5f, %.5f] loss=%.3e s_err=%.2e" % (n_eval[0], h["theta"][0], h["theta"][1], h["loss"], h["s_rel_err"]), flush=True)
        if h["loss"] < 1e-9:
            break
    t_ag = time.time() - t0
    with torch.no_grad():
        f_rec = run(theta)
        t1 = time.time(); run(start); dev0 = torch.cuda.synchronize() if dev == "cuda" else None
        t_fwd = time.time() - t1
    resid_init = (f_init - f_obs).abs().cpu().numpy(); resid_rec = (f_rec - f_obs).abs().cpu().numpy()
    s_rel = float((theta.detach() - truth).norm() / truth.norm())
    out = Path(os.environ.get("RAD_OUT", _HERE))
    res = dict(nlev=k, ncol=n, mu0=[float(c.mu.min()), float(c.mu.max())], t_sfc=[float(c.t_sfc.min()), float(c.t_sfc.max())],
               theta_true=truth.tolist(), theta_init=start.tolist(), flux_sensitivity_at_init=sens,
               autograd=dict(theta_recovered=theta.detach().tolist(), s_rel_err=s_rel, final_loss=hist[-1]["loss"],
                             time_s=t_ag, n_evals=n_eval[0], history=hist),
               grid_cost=dict(t_fwd_s=t_fwd, evals={str(nn): nn * nn for nn in (5, 10, 15)},
                              time_s={str(nn): nn * nn * t_fwd for nn in (5, 10, 15)}))
    (out / "calibration2d_results_v2.json").write_text(json.dumps(res))
    (out / "flux_residual_v2.json").write_text(json.dumps(dict(
        resid_init=resid_init.tolist(), resid_rec=resid_rec.tolist(),
        rmse_init=float(np.sqrt((resid_init ** 2).mean())), rmse_rec=float(np.sqrt((resid_rec ** 2).mean())))))
    print("DONE exp2: theta=%s rel_err=%.2e in %d evals (%.0fs); t_fwd %.2fs; rmse %.3g -> %.3g"
          % ([round(x, 5) for x in theta.detach().tolist()], s_rel, n_eval[0], t_ag, t_fwd,
             float(np.sqrt((resid_init ** 2).mean())), float(np.sqrt((resid_rec ** 2).mean()))), flush=True)


def experiment3(c, dev):
    n, k = c.ncol, c.nlev
    const = lambda *s, v=0.0: c.const(*s, v=v)
    rng = np.random.default_rng(42)
    levels = np.arange(k, dtype=np.float64)
    tau = np.zeros((n, k, 6))
    profiles = [(50, 25, 2.0), (60, 20, 3.5), (45, 30, 4.5), (75, 15, 6.0), (40, 35, 5.0), (65, 25, 4.0)]
    for col in range(n):
        for b, (peak, hw, amp) in enumerate(profiles):
            tau[col, :, b] = amp * rng.uniform(0.5, 1.5) * np.exp(-((levels - peak - rng.uniform(-15, 15)) ** 2) / (2 * hw ** 2))
    tau_t = torch.from_numpy(tau).to(c.dt).to(dev).permute(0, 2, 1).contiguous()
    pcg, pomega = const(n, 6, k, v=0.85), const(n, 6, k, v=0.9999)
    albedo, aer = const(n, 6, v=0.15), const(n, 6, k, v=1e-3)

    def forcing(s):
        cloudy = c.flux(albedo, const(n, k, v=0.5), aer, pcg, pomega, tau_t * s.view(1, 6, 1))[1]
        clear = c.flux(albedo, const(n, k, v=CLEAR_CLOUD_FRACTION), aer, const(n, 6, k, v=CLEAR_CLOUD_G),
                       const(n, 6, k, v=CLEAR_CLOUD_OMEGA), const(n, 6, k, v=CLEAR_CLOUD_TAU))[1]
        return cloudy - clear

    truth = torch.tensor([1.3, 0.8, 1.1, 0.9, 1.2, 0.85], dtype=c.dt, device=dev)
    with torch.no_grad():
        f_obs = forcing(truth)
    s = torch.ones(6, dtype=c.dt, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([s], lr=0.05, max_iter=20, line_search_fn="strong_wolfe")
    hist, n_eval, t0 = [], [0], time.time()

    def closure():
        n_eval[0] += 1
        opt.zero_grad()
        loss = ((forcing(s) - f_obs) ** 2).mean()
        loss.backward()
        hist.append(dict(eval=n_eval[0], loss=loss.item(), s=s.detach().tolist(), grad_norm=s.grad.norm().item(),
                         s_rel_err=float((s.detach() - truth).norm() / truth.norm())))
        return loss

    for _ in range(12):
        opt.step(closure)
        h = hist[-1]
        print("  eval %d: loss=%.3e |grad|=%.2e s_err=%.3e s=%s" % (n_eval[0], h["loss"], h["grad_norm"], h["s_rel_err"], [round(x, 3) for x in h["s"]]), flush=True)
        if h["loss"] < 1e-9:
            break
    t_ag = time.time() - t0
    with torch.no_grad():
        t1 = time.time(); forcing(torch.ones(6, dtype=c.dt, device=dev)); dev0 = torch.cuda.synchronize() if dev == "cuda" else None
        t_fwd = time.time() - t1
    s_rel = float((s.detach() - truth).norm() / truth.norm())
    res = dict(nlev=k, ncol=n, mu0=[float(c.mu.min()), float(c.mu.max())], ndim=6, s_true=truth.tolist(), s_init=[1.0] * 6,
               autograd=dict(s_recovered=s.detach().tolist(), s_rel_err=s_rel, final_loss=hist[-1]["loss"], time_s=t_ag,
                             n_evals=n_eval[0], history=hist),
               grid_cost=dict(t_fwd_s=t_fwd, full_grid_hours={str(nn): nn ** 6 * t_fwd / 3600 for nn in (3, 5, 6)}))
    Path(os.environ.get("RAD_OUT", _HERE)).joinpath("calibration6d_results_v2.json").write_text(json.dumps(res))
    print("DONE exp3: s=%s rel_err=%.3e in %d evals (%.0fs); t_fwd %.2fs"
          % ([round(x, 3) for x in s.detach().tolist()], s_rel, n_eval[0], t_ag, t_fwd), flush=True)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "1"
    nc_path = os.environ.get("ERA5_NC", ERA5_NC_DEFAULT)
    dev = os.environ.get("RAD_DEVICE", "cuda")
    dt = torch.float64
    t0 = time.time()
    ncol, mu_min = {"1": (32, 0.1), "2": (16, 0.2), "3": (16, 0.2)}[which]
    c = Columns(nc_path, ncol, mu_min, dev, dt)
    print("experiment %s: %d columns, mu0 %.3f-%.3f, T_sfc %.1f-%.1f K (%.0fs)" % (
        which, c.ncol, c.mu.min(), c.mu.max(), c.t_sfc.min(), c.t_sfc.max(), time.time() - t0), flush=True)
    {"1": experiment1, "2": experiment2, "3": experiment3}[which](c, dev)
