#!/usr/bin/env python3
"""Longwave gradient verification on eight ERA5 columns (Figure 7).

The derivative of the outgoing longwave radiation with respect to the surface
skin temperature comes from one backward pass through the RRTM-G chain and is
compared with a central finite difference (perturbation 1e-3 K) at each column.
The columns lie on the 180 degrees E meridian from 75 N to 75 S.  Output:
``$RAD_OUT/lw_gradient_verification_v2.json``.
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
from gen_global_gradients_v2 import lw_batch  # noqa: E402

LATS = [("75N", 660), ("60N", 600), ("45N", 540), ("20N", 440), ("EQ", 360), ("20S", 280), ("60S", 120), ("75S", 60)]
EPS = 1e-3


def main():
    t0 = time.time()
    from era5_common import ERA5_NC_DEFAULT, load_era5  # noqa: E402
    dev, dt = os.environ.get("RAD_DEVICE", "cuda"), torch.float64
    e = load_era5(sys.argv[1] if len(sys.argv) > 1 else ERA5_NC_DEFAULT, i_lat=np.array([c[1] for c in LATS]),
                  i_lon=np.full(len(LATS), 180), with_clouds=False)
    ncol = e["ncol"]
    o, ts = lw_batch(e, slice(None), dt, dev)
    o.sum().backward()
    ag = ts.grad.cpu().numpy(); olr = o.detach().cpu().numpy()
    fd = np.zeros(ncol)
    for s in (1.0, -1.0):
        op, _ = lw_batch(e, slice(None), dt, dev, grad=False, ts=e["T"][:, -1] + s * EPS)
        fd += s * op.detach().cpu().numpy()
    fd /= (2 * EPS)
    rel = np.abs(fd - ag) / np.abs(ag)
    cols = [dict(name=c[0], lat=float(e["lat"][i]), t_sfc=float(e["T"][i, -1]), q_sfc=float(e["Q"][i, -1]), olr=float(olr[i]),
                 autograd=float(ag[i]), finite_diff=float(fd[i]), rel_err=float(rel[i])) for i, c in enumerate(LATS)]
    for c in cols:
        print("  %-4s T_sfc %.1f OLR %.3f dOLR/dTs autograd %.6e fd %.6e rel %.2e" % (
            c["name"], c["t_sfc"], c["olr"], c["autograd"], c["finite_diff"], c["rel_err"]), flush=True)
    res = dict(eps=EPS, ncol=ncol, columns=cols, max_rel_err=float(rel.max()), min_rel_err=float(rel.min()),
               olr_range=[float(olr.min()), float(olr.max())], runtime_s=time.time() - t0)
    out = Path(os.environ.get("RAD_OUT", _HERE)); out.mkdir(parents=True, exist_ok=True)
    (out / "lw_gradient_verification_v2.json").write_text(json.dumps(res))
    print("DONE LW gradient verification in %.0fs: rel err %.2e .. %.2e" % (time.time() - t0, rel.min(), rel.max()), flush=True)


if __name__ == "__main__":
    main()
