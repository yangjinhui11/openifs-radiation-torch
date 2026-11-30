#!/usr/bin/env python3
"""Longwave gradient verification on eight ERA5 columns (Figure 7).

One backward pass through the RRTM-G chain gives the derivatives of the
outgoing longwave radiation with respect to the skin temperature and, at every
level, with respect to the air temperature and the specific humidity.  The
half-level temperatures follow the air temperatures as the model interface
forms them (mean of the adjacent layers, skin temperature at the ground), so
the level derivatives include their effect.

The scheme reads the layer absorptivity from a table with 5001 entries, so its
flux is a step function of every argument that enters an optical depth (steps
of up to 7e-4 in the absorptivity, here up to a few 1e-4 W m-2 in the OLR).
The derivative of the reformulation is that of the function the table
tabulates.  Three comparisons are therefore made:

* skin temperature, which does not enter any optical depth: central finite
  difference of the scheme itself, perturbation 1e-3 K;
* air temperature and humidity at every fifth level: central finite
  differences of the smooth function (absorptivity evaluated as 1 - exp(-od)
  instead of the table; perturbation 1e-2 K and one hundredth of the humidity) and
  of the tabulated scheme (perturbation 1 K and one third of the humidity,
  averaged over four offsets of the base state, i.e. to the resolution of the
  table);
* the size of the steps: OLR of the tabulated scheme against the smooth one.

All finite-difference evaluations are independent columns and run in one batch
per mode.  The columns lie on the 180 degrees E meridian from 75 N to 75 S.
Output: ``$RAD_OUT/lw_gradient_verification_v2.json``.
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
from era5_common import ERA5_NC_DEFAULT, load_era5  # noqa: E402
from rad_runners import CH4_MMR, CO2_MMR, N2O_MMR, SURFACE_ALBEDO  # noqa: E402
from openifs_radiation.rrtm_lw.driver import rrtm_rrtm_140gp  # noqa: E402
from openifs_radiation.rrtm_lw.ecrt import RadLSWInputs  # noqa: E402

LATS = [("75N", 660), ("60N", 600), ("45N", 540), ("20N", 440), ("EQ", 360), ("20S", 280), ("60S", 120), ("75S", 60)]
I_LON = 180
EPS_TS = 1e-3            # skin temperature, tabulated scheme
EPS_SMOOTH = dict(T=1e-2, Q=0.01)  # smooth function: K, and fraction of the humidity
EPS_TABLE = dict(T=1.0, Q=0.33)    # tabulated scheme
N_OFF = 4                # offsets of the base state over which the tabulated finite differences are averaged
STRIDE = 5


def to(a, dt, dev):
    return torch.from_numpy(np.ascontiguousarray(a)).to(dt).to(dev)


def olr_batch(T, Q, O3, p_half, p_full, dp, ts, dt, dev, grad=False, trans_table=True):
    """Clear-sky OLR for a batch of columns (numpy in).  With ``grad`` the air temperatures
    ``T`` (ncol, nlev), the humidities ``Q`` (ncol, nlev) and the skin temperatures ``ts``
    (ncol,) are leaves of the graph."""
    n, k = T.shape
    col = lambda a: to(a, dt, dev).t().contiguous()          # (n, k) -> (k, n)
    pt, pq = col(T), col(Q)
    ts_t = to(ts, dt, dev)
    if grad:
        pt.requires_grad_(True)
        pq.requires_grad_(True)
        ts_t.requires_grad_(True)
    pth = torch.cat([pt[0:1] - 10.0, 0.5 * (pt[:-1] + pt[1:]), ts_t[None, :]], dim=0)
    full = lambda v: torch.full((k, n), v, dtype=dt, device=dev)
    zero = lambda: torch.zeros((k, n), dtype=dt, device=dev)
    inp = RadLSWInputs(
        emis=torch.full((n,), 0.98, dtype=dt, device=dev), emiw=torch.full((n,), 0.95, dtype=dt, device=dev),
        albd=torch.full((n,), SURFACE_ALBEDO, dtype=dt, device=dev), albp=torch.full((n,), SURFACE_ALBEDO, dtype=dt, device=dev),
        pts=ts_t, cloud_fraction=zero(), pap=col(p_full), paph=col(p_half), pdp=col(dp), pt=pt, pth=pth, pq=pq,
        co2=full(CO2_MMR), ch4=full(CH4_MMR), n2o=full(N2O_MMR),
        no2=zero(), cfc11=zero(), cfc12=zero(), cfc22=zero(), ccl4=zero(), o3_mmr=col(O3), aer=None,
        tau_lw=torch.zeros((k, n, 16), dtype=dt, device=dev), sw_optics=None)
    return rrtm_rrtm_140gp(inp, novlp=1, trans_table=trans_table)["flux_up"][:, 0], pt, pq, ts_t


def central_diff(T, Q, O3, ph, pf, dp, ts, key, levels, eps, n_off, dt, dev, trans_table):
    """Central differences of OLR with respect to ``key`` ('T' or 'Q') at ``levels``.

    ``eps`` is the perturbation, an array (ncol, nlev) or a scalar; the difference is
    averaged over ``n_off`` offsets of the base state between 0 and eps/2.
    Returns an array (ncol, len(levels))."""
    ncol, nlev = T.shape
    eps = np.broadcast_to(np.asarray(eps, dtype=np.float64), (ncol, nlev))
    offs = np.linspace(0.0, 0.5, n_off)
    jobs = [(i, k, o, s) for k in levels for i in range(ncol) for o in offs for s in (1.0, -1.0)]
    idx = np.array([j[0] for j in jobs])
    Tb, Qb, Ob = T[idx].copy(), Q[idx].copy(), O3[idx]
    phb, pfb, dpb, tsb = ph[idx], pf[idx], dp[idx], ts[idx].copy()
    for r, (i, k, o, s) in enumerate(jobs):
        if key == "T":
            Tb[r, k] += (o + s * 0.5) * eps[i, k]
        else:
            Qb[r, k] += (o + s * 0.5) * eps[i, k]
    with torch.no_grad():
        ob, _, _, _ = olr_batch(Tb, Qb, Ob, phb, pfb, dpb, tsb, dt, dev, trans_table=trans_table)
    ob = ob.cpu().numpy()
    out = np.zeros((ncol, len(levels)))
    pos = {(i, kk, o, s): r for r, (i, kk, o, s) in enumerate(jobs)}
    for i in range(ncol):
        for b, k in enumerate(levels):
            out[i, b] = np.mean([(ob[pos[(i, k, o, 1.0)]] - ob[pos[(i, k, o, -1.0)]]) / eps[i, k] for o in offs])
    return out


def main():
    t0 = time.time()
    dev, dt = os.environ.get("RAD_DEVICE", "cuda"), torch.float64
    e = load_era5(sys.argv[1] if len(sys.argv) > 1 else ERA5_NC_DEFAULT, i_lat=np.array([c[1] for c in LATS]),
                  i_lon=np.full(len(LATS), I_LON), with_clouds=False)
    ncol, nlev = e["ncol"], e["nlev"]
    T, Q, O3, ph, pf, dp = e["T"], e["Q"], e["O3"], e["p_half"], e["p_full"], e["dp"]
    ts = T[:, -1]
    print(f"{ncol} columns x {nlev} levels, loaded in {time.time()-t0:.0f}s", flush=True)

    def autograd(trans_table):
        o, pt, pq, ts_t = olr_batch(T, Q, O3, ph, pf, dp, ts, dt, dev, grad=True, trans_table=trans_table)
        o.sum().backward()
        return o.detach().cpu().numpy(), {"ts": ts_t.grad.cpu().numpy(), "T": pt.grad.cpu().numpy().T, "Q": pq.grad.cpu().numpy().T}
    olr, ag = autograd(True)                 # the derivative the package returns by default
    olr_smooth, ag_smooth = autograd(False)  # exact derivative of the smooth function, for the check
    print("one backward pass: %.1fs" % (time.time() - t0), flush=True)

    # skin temperature: finite difference of the scheme itself
    levels = list(range(0, nlev, STRIDE))
    jobs = [("ts", i, s) for i in range(ncol) for s in (1.0, -1.0)]
    idx = np.array([j[1] for j in jobs])
    tsb = ts[idx].copy()
    for r, (_, i, s) in enumerate(jobs):
        tsb[r] += s * EPS_TS
    with torch.no_grad():
        ob, _, _, _ = olr_batch(T[idx], Q[idx], O3[idx], ph[idx], pf[idx], dp[idx], tsb, dt, dev)
    ob = ob.cpu().numpy()
    fd_ts = np.array([(ob[2 * i] - ob[2 * i + 1]) / (2 * EPS_TS) for i in range(ncol)])
    rel_ts = np.abs(fd_ts - ag["ts"]) / np.abs(ag["ts"])

    # air temperature and humidity at every STRIDE-th level
    res = {}
    for key in ("T", "Q"):
        eps_s = EPS_SMOOTH[key] if key == "T" else EPS_SMOOTH[key] * Q
        eps_t = EPS_TABLE[key] if key == "T" else EPS_TABLE[key] * Q
        fd_s = central_diff(T, Q, O3, ph, pf, dp, ts, key, levels, eps_s, 1, dt, dev, False)
        fd_t = central_diff(T, Q, O3, ph, pf, dp, ts, key, levels, eps_t, N_OFF, dt, dev, True)
        ad, ad_s = ag[key][:, levels], ag_smooth[key][:, levels]
        rel_s = np.abs(fd_s - ad_s) / np.abs(ad_s)     # finite difference of the smooth function against its exact derivative
        rel_t = np.abs(fd_t - ad) / np.abs(ad)         # finite difference of the tabulated scheme against the returned derivative
        rel_a = np.abs(ad - ad_s) / np.abs(ad_s)       # returned derivative against the exact one: the table resolution
        res[key] = dict(fd_smooth=fd_s.tolist(), fd_table=fd_t.tolist(), rel_err_smooth=rel_s.tolist(), rel_err_table=rel_t.tolist(),
                        autograd_smooth=ad_s.tolist(), rel_err_autograd_table=rel_a.tolist(),
                        rel_err_autograd_table_median=float(np.median(rel_a)), rel_err_autograd_table_max=float(rel_a.max()),
                        eps_smooth=np.broadcast_to(eps_s, (ncol, nlev))[:, levels].tolist(), eps_table=np.broadcast_to(eps_t, (ncol, nlev))[:, levels].tolist(),
                        rel_err_smooth_median=float(np.median(rel_s)), rel_err_smooth_max=float(rel_s.max()),
                        rel_err_table_median=float(np.median(rel_t)), rel_err_table_within_10pct=float((rel_t < 0.1).mean()))
        print("%s levels: |dOLR/d%s| %.3e .. %.3e; smooth FD rel err %.2e .. %.2e (median %.2e); returned AD against exact %.2e .. %.2e (median %.2e); "
              "tabulated FD rel err %.2e .. %.2e (median %.2e, within 10%%: %.0f%%)" % (
            key, key, np.abs(ad).min(), np.abs(ad).max(), rel_s.min(), rel_s.max(), np.median(rel_s), rel_a.min(), rel_a.max(), np.median(rel_a),
            rel_t.min(), rel_t.max(), np.median(rel_t), 100 * (rel_t < 0.1).mean()), flush=True)
    step = np.abs(olr - olr_smooth)
    print("OLR tabulated against smooth: max |d| %.3e W m-2 (relative %.2e)" % (step.max(), (step / olr).max()), flush=True)

    cols = [dict(name=c[0], lat=float(e["lat"][i]), t_sfc=float(T[i, -1]), q_sfc=float(Q[i, -1]), olr=float(olr[i]),
                 autograd=float(ag["ts"][i]), finite_diff=float(fd_ts[i]), rel_err=float(rel_ts[i])) for i, c in enumerate(LATS)]

    # the steps of the tabulated scheme: OLR of one column against the temperature of one level,
    # scanned across the step that lies next to the state of the reanalysis, with the Fortran chain
    staircase = None
    try:
        sys.path.insert(0, str(_HERE.parent / "e01_bitexact_verification"))
        from offline_ref.rad_ref import RadRef  # noqa: E402
        from validate_lw_era5 import fortran_chain  # noqa: E402
        os.environ.setdefault("DATA", os.environ.get("RAD_ROOT"))
        ref = RadRef(); assert ref.init() == 0
        i, k = 1, 80                            # column 60N, level 80 (about 270 hPa)
        deltas = np.r_[-1.0e-4, -5e-5, -2.5e-5, 0.0, 2.5e-5, 5e-5, 7.5e-5, 9e-5, 1.0e-4, 1.1e-4, 1.5e-4, 2.0e-4]
        Tb = np.repeat(T[i:i + 1], len(deltas), axis=0); Tb[:, k] += deltas
        with torch.no_grad():
            ob, _, _, _ = olr_batch(Tb, np.repeat(Q[i:i + 1], len(deltas), 0), np.repeat(O3[i:i + 1], len(deltas), 0),
                                    np.repeat(ph[i:i + 1], len(deltas), 0), np.repeat(pf[i:i + 1], len(deltas), 0),
                                    np.repeat(dp[i:i + 1], len(deltas), 0), np.repeat(ts[i:i + 1], len(deltas)), dt, dev)
        ot = ob.cpu().numpy()
        of = np.zeros(len(deltas))
        for j, d in enumerate(deltas):
            Tj = T[i].copy(); Tj[k] += d
            pth = np.empty(nlev + 1); pth[0] = Tj[0] - 10.0; pth[1:-1] = 0.5 * (Tj[:-1] + Tj[1:]); pth[-1] = Tj[-1]
            c = dict(nlev=nlev, p_half=ph[i], p_full=pf[i], T=Tj, ts=Tj[-1], pth=pth, Q=Q[i], O3=O3[i],
                     cc=np.zeros(nlev), tau=np.zeros((nlev, 16)))
            _, _, _, fl, _ = fortran_chain(ref, c)
            of[j] = fl["totuflux"][0]
        j0 = int(list(deltas).index(0.0))
        staircase = dict(column=LATS[i][0], level=k, p_hpa=float(pf[i, k] / 100.0), delta_k=deltas.tolist(),
                         olr_reformulated=(ot - ot[j0]).tolist(), olr_fortran=(of - of[j0]).tolist(),
                         max_abs_difference_wm2=float(np.abs(ot - of).max()),
                         step_wm2=float(ot[j0 + 4] - ot[j0 + 3]), slope_below=float((ot[j0 + 3] - ot[j0 - 1]) / (deltas[j0 + 3] - deltas[j0 - 1])),
                         slope_above=float((ot[-1] - ot[j0 + 4]) / (deltas[-1] - deltas[j0 + 4])))
        print("steps: column %s level %d: change of %.3e W m-2 between %.1e and %.1e K; slopes %.4e and %.4e W m-2 K-1; max |reformulated - Fortran| %.2e" % (
            LATS[i][0], k, staircase["step_wm2"], deltas[j0 + 3], deltas[j0 + 4], staircase["slope_below"], staircase["slope_above"],
            staircase["max_abs_difference_wm2"]), flush=True)
    except Exception as exc:                    # the Fortran reference is optional here
        print("steps not recorded:", repr(exc), flush=True)
    for c in cols:
        print("  %-4s T_sfc %.1f OLR %.3f dOLR/dTs autograd %.6e fd %.6e rel %.2e" % (
            c["name"], c["t_sfc"], c["olr"], c["autograd"], c["finite_diff"], c["rel_err"]), flush=True)

    res_out = dict(
        eps=EPS_TS, ncol=ncol, nlev=nlev, stride=STRIDE, n_offsets=N_OFF, columns=cols, max_rel_err=float(rel_ts.max()), min_rel_err=float(rel_ts.min()),
        olr_range=[float(olr.min()), float(olr.max())], p_full_hpa=(e["p_full"][0] / 100.0).tolist(),
        autograd_T=ag["T"].tolist(), autograd_Q=ag["Q"].tolist(), autograd_smooth_T=ag_smooth["T"].tolist(),
        autograd_smooth_Q=ag_smooth["Q"].tolist(), sample_levels=levels,
        level_checks={k: dict(v, autograd=ag[k][:, levels].tolist()) for k, v in res.items()},
        step_max_wm2=float(step.max()), step_max_rel=float((step / olr).max()), olr_smooth=olr_smooth.tolist(),
        staircase=staircase,
        runtime_s=time.time() - t0)
    out = Path(os.environ.get("RAD_OUT", _HERE)); out.mkdir(parents=True, exist_ok=True)
    (out / "lw_gradient_verification_v2.json").write_text(json.dumps(res_out))
    print("DONE LW gradient verification in %.0fs: skin rel err %.2e .. %.2e" % (time.time() - t0, rel_ts.min(), rel_ts.max()), flush=True)


if __name__ == "__main__":
    main()
