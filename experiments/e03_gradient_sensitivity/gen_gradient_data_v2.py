#!/usr/bin/env python3
"""Single-column verification of the automatic shortwave gradients.

The column is the ERA5 state at the equator on the 180 degrees E meridian
(local noon at 00 UTC) with the cosine of the solar zenith angle prescribed as
0.5.  The derivatives of the surface downward shortwave flux with respect to
temperature and specific humidity at every level and with respect to the solar
zenith angle are obtained from one backward pass.  Central finite differences
of the temperature derivative at an upper-tropospheric level and of the solar
zenith-angle derivative are evaluated for perturbations from 1e-1 to 1e-7,
and the temperature and humidity derivatives are compared at every fifth
level.  All finite-difference evaluations are independent columns and run in
one batch.

Output: ``$RAD_OUT/gradient_verification_v2.json``.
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
from era5_common import ERA5_NC_DEFAULT, load_era5, o3_cm_atm, o3_column_dobson  # noqa: E402
from rad_runners import (AEROSOL_OD, CLEAR_CLOUD_FRACTION, CLEAR_CLOUD_G, CLEAR_CLOUD_OMEGA, CLEAR_CLOUD_TAU,  # noqa: E402
                         CO2_MMR, SURFACE_ALBEDO, solar_angle_model_torch)
from openifs_radiation.classic_sw.driver import sw_solver  # noqa: E402

MU0 = 0.5
I_LAT, I_LON = 360, 180             # 0.125 N, 180.5 E on the 0.25 x 1 degree grid
EPSILONS = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7]
EPS_BEST = 1e-4
EPS_Q = 1e-6                 # humidity perturbation of the profile check (kg/kg)
STRIDE = 5


def main():
    t0 = time.time()
    dev, dt = os.environ.get("RAD_DEVICE", "cuda"), torch.float64
    e = load_era5(sys.argv[1] if len(sys.argv) > 1 else ERA5_NC_DEFAULT, i_lat=[I_LAT], i_lon=[I_LON], with_clouds=False)
    T1, Q1 = e["T"][0], e["Q"][0]
    nlev = e["nlev"]
    poz1 = o3_cm_atm(e["O3"], e["p_half"])[0]
    qs1 = e["QS"][0]
    to = lambda a: a if torch.is_tensor(a) else torch.from_numpy(np.ascontiguousarray(a)).to(dt).to(dev)

    def run(T, Q, mu):
        """Surface downward flux for a batch of columns (numpy in, numpy out); ``mu`` is the
        geometric cosine of the zenith angle, which the scheme sees corrected for the Earth's
        curvature, with the insolation kept at the geometric value (as the model does)."""
        n = T.shape[0]
        zamu0, scale = solar_angle_model_torch(to(mu))
        out = sw_solver(
            p_half=to(np.repeat(e["p_half"], n, axis=0)), temp=to(T), q_h2o=to(Q),
            q_co2_vmr=torch.full((n, nlev), CO2_MMR, dtype=dt, device=dev), mu0=zamu0,
            albd=torch.full((n, 6), SURFACE_ALBEDO, dtype=dt, device=dev),
            albp=torch.full((n, 6), SURFACE_ALBEDO, dtype=dt, device=dev),
            pcldsw=torch.full((n, nlev), CLEAR_CLOUD_FRACTION, dtype=dt, device=dev),
            aer=torch.full((n, 6, nlev), AEROSOL_OD, dtype=dt, device=dev), poz=to(np.repeat(poz1[None], n, axis=0)),
            pcg=torch.full((n, 6, nlev), CLEAR_CLOUD_G, dtype=dt, device=dev),
            pomega=torch.full((n, 6, nlev), CLEAR_CLOUD_OMEGA, dtype=dt, device=dev),
            ptau=torch.full((n, 6, nlev), CLEAR_CLOUD_TAU, dtype=dt, device=dev),
            pqs=to(np.repeat(qs1[None], n, axis=0)))
        return out, out["fd_total"][:, -1] * scale

    T = to(T1[None]).requires_grad_(True); Q = to(Q1[None]).requires_grad_(True)
    M = torch.tensor([MU0], dtype=dt, device=dev, requires_grad=True)
    _, f = run(T, Q, M)
    f.backward()
    grad_T = T.grad[0].cpu().numpy(); grad_Q = Q.grad[0].cpu().numpy(); grad_mu0 = float(M.grad.item())
    t_ag = time.time() - t0
    print(f"T_sfc {T1[-1]:.1f} K, F_sfc {f.item():.2f} W m-2, |dF/dT| max {np.abs(grad_T).max():.3e} at level {np.abs(grad_T).argmax()}, "
          f"|dF/dq| max {np.abs(grad_Q).max():.3e} at level {np.abs(grad_Q).argmax()}, dF/dmu0 {grad_mu0:.4f} ({t_ag:.0f}s)", flush=True)

    # finite differences: every perturbed column is one member of a single batch
    sample_levels = list(range(0, nlev, STRIDE))
    test_level = nlev // 2
    jobs = []
    for eps in EPSILONS:
        for s in (1.0, -1.0):
            jobs.append(("convT", eps, s, test_level, "T"))
            jobs.append(("convMu", eps, s, None, "mu0"))
    for k in sample_levels:
        for s in (1.0, -1.0):
            jobs.append(("prof", EPS_BEST, s, k, "T"))
            jobs.append(("profQ", EPS_Q, s, k, "Q"))
    nb = len(jobs)
    Tb = np.repeat(T1[None], nb, axis=0); Qb = np.repeat(Q1[None], nb, axis=0); Mb = np.full(nb, MU0)
    for i, (_, eps, s, k, what) in enumerate(jobs):
        if what == "T":
            Tb[i, k] += s * eps
        elif what == "Q":
            Qb[i, k] += s * eps
        else:
            Mb[i] += s * eps
    with torch.no_grad():
        _, fb = run(Tb, Qb, Mb)
    fb = fb.cpu().numpy()
    val = {(name, eps, s): fb[i] for i, (name, eps, s, _, _) in enumerate(jobs) if name.startswith("conv")}
    pos = {(name, k, s): fb[i] for i, (name, eps, s, k, _) in enumerate(jobs) if name.startswith("prof")}
    central = lambda name, eps: (val[(name, eps, 1.0)] - val[(name, eps, -1.0)]) / (2 * eps)

    rel = lambda fd, ag: abs(fd - ag) / abs(ag)
    convergence_T = [dict(eps=eps, fd=central("convT", eps), autograd=float(grad_T[test_level]),
                          rel_err=rel(central("convT", eps), grad_T[test_level])) for eps in EPSILONS]
    convergence_mu0 = [dict(eps=eps, fd=central("convMu", eps), autograd=grad_mu0,
                            rel_err=rel(central("convMu", eps), grad_mu0)) for eps in EPSILONS]
    fd_profile = {k: (pos[("prof", k, 1.0)] - pos[("prof", k, -1.0)]) / (2 * EPS_BEST) for k in sample_levels}
    rel_sampled = {k: rel(fd_profile[k], grad_T[k]) for k in sample_levels}
    fd_profile_Q = {k: (pos[("profQ", k, 1.0)] - pos[("profQ", k, -1.0)]) / (2 * EPS_Q) for k in sample_levels}
    rel_sampled_Q = {k: rel(fd_profile_Q[k], grad_Q[k]) for k in sample_levels}
    err_T = [c["rel_err"] for c in convergence_T]; err_mu = [c["rel_err"] for c in convergence_mu0]
    print("dF/dT(level %d, %.1f hPa): autograd %.6e; min rel err %.2e at eps %.0e" % (
        test_level, e["p_full"][0, test_level] / 100, grad_T[test_level], min(err_T), EPSILONS[int(np.argmin(err_T))]))
    for c in convergence_T:
        print("  eps %.0e fd %.8e rel %.2e" % (c["eps"], c["fd"], c["rel_err"]))
    print("dF/dmu0: autograd %.6f; min rel err %.2e" % (grad_mu0, min(err_mu)))
    for c in convergence_mu0:
        print("  eps %.0e fd %.6f rel %.2e" % (c["eps"], c["fd"], c["rel_err"]))
    e_s = np.array(list(rel_sampled.values()))
    print("profile (%d levels, eps %.0e): max rel err %.2e at level %d, median %.2e" % (
        len(sample_levels), EPS_BEST, e_s.max(), sample_levels[int(e_s.argmax())], np.median(e_s)), flush=True)

    e_q = np.array(list(rel_sampled_Q.values()))
    print("humidity profile (%d levels, eps %.0e): max rel err %.2e at level %d, median %.2e; |dF/dq| max %.3e" % (
        len(sample_levels), EPS_Q, e_q.max(), sample_levels[int(e_q.argmax())], np.median(e_q), np.abs(grad_Q).max()), flush=True)

    res = dict(column=dict(lat=float(e["lat"][0]), lon=float(e["lon"][0]), geometric_mu0=float(e["mu0"][0])),
                p_full_hpa=(e["p_full"][0] / 100.0).tolist(), nlev=nlev, fd_surf=float(f.item()), mu0=MU0,
                t_sfc=float(T1[-1]), o3_dobson=float(o3_column_dobson(e["O3"], e["p_half"])[0]),
                autograd=dict(grad_T=grad_T.tolist(), grad_Q=grad_Q.tolist(), grad_mu0=grad_mu0, time_s=t_ag),
                finite_diff=dict(grad_T_sampled={str(k): v for k, v in fd_profile.items()}, sample_levels=sample_levels,
                                 eps_best=EPS_BEST, grad_Q_sampled={str(k): v for k, v in fd_profile_Q.items()},
                                 rel_err_Q_sampled={str(k): v for k, v in rel_sampled_Q.items()}, eps_q=EPS_Q, n_eval_columns=nb),
                convergence_T=convergence_T, convergence_mu0=convergence_mu0,
                rel_err_sampled={str(k): v for k, v in rel_sampled.items()},
                profile_max_rel_err=float(e_s.max()), profile_median_rel_err=float(np.median(e_s)),
                conv_T_min_rel_err=float(min(err_T)), conv_mu0_min_rel_err=float(min(err_mu)),
                profile_Q_max_rel_err=float(e_q.max()), profile_Q_median_rel_err=float(np.median(e_q)),
                min_abs_grad_Q=float(np.abs(grad_Q).min()), max_abs_grad_Q=float(np.abs(grad_Q).max()),
                runtime_s=time.time() - t0)
    out = Path(os.environ.get("RAD_OUT", _HERE)); out.mkdir(parents=True, exist_ok=True)
    (out / "gradient_verification_v2.json").write_text(json.dumps(res))
    print("DONE gradient verification in %.0fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
