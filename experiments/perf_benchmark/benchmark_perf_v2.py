#!/usr/bin/env python3
"""Runtime of the shortwave and longwave schemes on one GPU and of the Fortran routines on one CPU thread.

The GPU timings are wall-clock medians of repeated forward evaluations of the
torch solvers in eager mode (no torch.compile) on batches of identical columns
(the equatorial 180 E ERA5 column, clear sky).  The Fortran timings are CPU
times of the unmodified OpenIFS 48r1 routines called through the reference
library with the same columns: the six shortwave band solvers on blocks of
KLON columns at once, as in the model, and the four-kernel longwave chain
column by column.  Output: ``$RAD_OUT/perf_benchmark_v2.json``.
"""
from __future__ import annotations

import ctypes
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE.parent / "e01_bitexact_verification"))
from path_config import setup_paths  # noqa: E402

setup_paths()
from offline_ref.rad_ref import RadRef  # noqa: E402
from offline_ref.sw_ref import SwRef  # noqa: E402
from era5_common import ERA5_NC_DEFAULT, load_era5, o3_cm_atm  # noqa: E402
from rad_runners import CH4_MMR, CO2_MMR, CO2_VMR, N2O_MMR, AEROSOL_OD, CLEAR_CLOUD_FRACTION, CLEAR_CLOUD_G  # noqa: E402
from rad_runners import CLEAR_CLOUD_OMEGA, CLEAR_CLOUD_TAU  # noqa: E402
from openifs_radiation.classic_sw.driver import _swu, sw_solver  # noqa: E402
from openifs_radiation.rrtm_lw.driver import rrtm_rrtm_140gp  # noqa: E402
from openifs_radiation.rrtm_lw.ecrt import RadLSWInputs  # noqa: E402
from validate_lw_era5 import fortran_chain  # noqa: E402

SW_NCOLS_GPU = [1, 16, 64, 256, 1024, 4096, 8192, 16384, 32768, 65536, 131072]
LW_NCOLS_GPU = [1, 16, 64, 256, 1024, 4096, 8192, 16384]
SW_NCOLS_CPU = [1, 16, 64, 256]
P = ctypes.POINTER(ctypes.c_double)


def fp(a):
    return np.asfortranarray(a, dtype=np.float64).ctypes.data_as(P)


def cp(a):
    return np.ascontiguousarray(a, dtype=np.float64).ctypes.data_as(P)


def sw_inputs(n, dev, dt, c1):
    to = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dt).to(dev)
    full = lambda *s, v=0.0: torch.full(s, v, dtype=dt, device=dev)
    return dict(p_half=to(np.tile(c1["p_half"], (n, 1))), temp=to(np.tile(c1["T"], (n, 1))), q_h2o=to(np.tile(c1["Q"], (n, 1))),
                q_co2_vmr=full(n, c1["nlev"], v=CO2_VMR), mu0=to(np.full(n, c1["mu0"])), albd=full(n, 6, v=0.15), albp=full(n, 6, v=0.15),
                pcldsw=full(n, c1["nlev"], v=CLEAR_CLOUD_FRACTION), aer=full(n, 6, c1["nlev"], v=AEROSOL_OD),
                poz=to(np.tile(c1["poz"], (n, 1))), pcg=full(n, 6, c1["nlev"], v=CLEAR_CLOUD_G),
                pomega=full(n, 6, c1["nlev"], v=CLEAR_CLOUD_OMEGA), ptau=full(n, 6, c1["nlev"], v=CLEAR_CLOUD_TAU),
                pqs=to(np.tile(c1["QS"], (n, 1))))


def lw_inputs(n, dev, dt, c1):
    to = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dt).to(dev)
    k = c1["nlev"]
    col = lambda a: to(a).t().contiguous()            # (ncol, nlev) -> (nlev, ncol)
    T = np.tile(c1["T"], (n, 1)); pth = np.empty((n, k + 1)); pth[:, 0] = T[:, 0] - 10.0
    pth[:, 1:-1] = 0.5 * (T[:, :-1] + T[:, 1:]); pth[:, -1] = T[:, -1]
    full = lambda v: torch.full((k, n), v, dtype=dt, device=dev)
    ph = np.tile(c1["p_half"], (n, 1))
    return RadLSWInputs(
        emis=torch.full((n,), 0.98, dtype=dt, device=dev), emiw=torch.full((n,), 0.95, dtype=dt, device=dev),
        albd=torch.full((n,), 0.15, dtype=dt, device=dev), albp=torch.full((n,), 0.15, dtype=dt, device=dev),
        pts=to(T[:, -1]), cloud_fraction=torch.zeros((k, n), dtype=dt, device=dev),
        pap=col(0.5 * (ph[:, :-1] + ph[:, 1:])), paph=col(ph), pdp=col(ph[:, 1:] - ph[:, :-1]), pt=col(T), pth=col(pth),
        pq=col(np.tile(c1["Q"], (n, 1))), co2=full(CO2_MMR), ch4=full(CH4_MMR), n2o=full(N2O_MMR),
        no2=torch.zeros((k, n), dtype=dt, device=dev), cfc11=torch.zeros((k, n), dtype=dt, device=dev),
        cfc12=torch.zeros((k, n), dtype=dt, device=dev), cfc22=torch.zeros((k, n), dtype=dt, device=dev),
        ccl4=torch.zeros((k, n), dtype=dt, device=dev), o3_mmr=col(np.tile(c1["O3"], (n, 1))), aer=None,
        tau_lw=torch.zeros((k, n, 16), dtype=dt, device=dev), sw_optics=None)


def time_gpu(fn, n_repeat=3):
    fn(); torch.cuda.synchronize()
    ts = []
    for _ in range(n_repeat):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        fn(); torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return float(sorted(ts)[len(ts) // 2])


def fortran_sw_time(lib, c1, klon, n_repeat=3):
    """CPU time of the six band solvers for a block of ``klon`` identical columns."""
    n, k = klon, c1["nlev"]
    to = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(torch.float64)
    s = _swu(to(np.tile(c1["p_half"], (n, 1))), to(np.tile(c1["p_full"], (n, 1))), to(np.tile(c1["T"], (n, 1))),
             to(np.tile(c1["Q"], (n, 1))), torch.full((n, k), CO2_VMR, dtype=torch.float64), None,
             to(np.full(n, c1["mu0"])), pcldsw=torch.zeros(n, k, dtype=torch.float64))
    g = lambda key: s[key].numpy()
    zeros, ones = np.zeros((n, 6, k)), np.ones((n, 6, k))
    args = dict(paer=fp(np.full((n, 6, k), AEROSOL_OD)), alb=fp(np.full((n, 6), 0.15)), pcg=fp(zeros), pcld=fp(g("pcld")[:, ::-1]),
                pclear=cp(g("pclear")), pdsig=fp(g("pdsig")[:, ::-1]), pomega=fp(ones), poz=fp(np.tile(c1["poz"], (n, 1))[:, ::-1]),
                prmu=cp(g("prmu")), psec=cp(g("psec")), ptau=fp(zeros), pud=fp(g("pud")[:, :, ::-1]), paki=fp(g("paki")),
                pwv=fp(np.tile(c1["Q"], (n, 1))), pqs=fp(np.tile(c1["QS"], (n, 1))))
    a = args
    out = {key: np.zeros((n, k + 1), dtype=np.float64, order="F") for key in ("pfd", "pfu", "pcd", "pcu")}
    o = {key: v.ctypes.data_as(P) for key, v in out.items()}
    o1 = np.zeros(n, dtype=np.float64).ctypes.data_as(P)
    ci = ctypes.c_int
    calls = [(lambda knu=knu: lib.rad_ref_sw1s(ci(n), ci(k), ci(knu), ci(1), a["paer"], a["alb"], a["alb"], a["pcg"], a["pcld"], a["pclear"],
                                            a["pdsig"], a["pomega"], a["poz"], a["prmu"], a["psec"], a["ptau"], a["pud"],
                                            o["pfd"], o["pfu"], o["pcd"], o["pcu"], o1)) for knu in (1, 2, 3)]
    calls += [(lambda knu=knu: lib.rad_ref_swni(ci(n), ci(k), ci(knu), ci(1), a["paer"], a["paki"], a["alb"], a["alb"], a["pcg"], a["pcld"],
                                            a["pclear"], a["pdsig"], a["pomega"], a["poz"], a["prmu"], a["psec"], a["ptau"], a["pud"],
                                            a["pwv"], a["pqs"], o["pfd"], o["pfu"], o["pcd"], o["pcu"], o1)) for knu in (4, 5, 6)]
    calls[0]()
    ts = []
    for _ in range(n_repeat):
        t0 = time.process_time()
        for call in calls:
            call()
        ts.append(time.process_time() - t0)
    return float(sorted(ts)[len(ts) // 2])


def main():
    os.environ.setdefault("DATA", os.environ.get("RAD_ROOT", str(_HERE.parent.parent / "radiation_solver")))
    dev, dt = "cuda", torch.float64
    e = load_era5(ERA5_NC_DEFAULT, i_lat=[360], i_lon=[180], with_clouds=False)
    c1 = dict(nlev=e["nlev"], p_half=e["p_half"][0], p_full=e["p_full"][0], T=e["T"][0], Q=e["Q"][0], O3=e["O3"][0],
              QS=e["QS"][0], poz=o3_cm_atm(e["O3"], e["p_half"])[0], mu0=float(np.clip(e["mu0"][0], 0.01, 1.0)),
              pth=None)
    res = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, column="ERA5 0.125 N, 180.5 E, 2024-01-01 00 UTC",
               sw_gpu=[], lw_gpu=[], sw_cpu_torch=[], sw_fortran_cpu=[], lw_fortran_cpu={})
    print("GPU:", res["gpu"], flush=True)
    with torch.no_grad():
        for n in SW_NCOLS_GPU:
            inp = sw_inputs(n, dev, dt, c1)
            t = time_gpu(lambda: sw_solver(**inp))
            res["sw_gpu"].append(dict(ncol=n, time_s=t))
            print("SW GPU ncol %7d: %.4f s (%.3f ms/col)" % (n, t, 1e3 * t / n), flush=True)
            del inp; torch.cuda.empty_cache()
        for n in LW_NCOLS_GPU:
            inp = lw_inputs(n, dev, dt, c1)
            t = time_gpu(lambda: rrtm_rrtm_140gp(inp, novlp=1))
            res["lw_gpu"].append(dict(ncol=n, time_s=t))
            print("LW GPU ncol %7d: %.4f s (%.3f ms/col)" % (n, t, 1e3 * t / n), flush=True)
            del inp; torch.cuda.empty_cache()
    # torch on one CPU thread
    torch.set_num_threads(1)
    with torch.no_grad():
        for n in SW_NCOLS_CPU:
            inp = sw_inputs(n, "cpu", dt, c1)
            inp_t = {k: v for k, v in inp.items()}
            sw_solver(**inp_t)
            t0 = time.process_time(); sw_solver(**inp_t); t = time.process_time() - t0
            res["sw_cpu_torch"].append(dict(ncol=n, time_s=t))
            print("SW torch-CPU ncol %5d: %.3f s (%.2f ms/col)" % (n, t, 1e3 * t / n), flush=True)
    # Fortran shortwave on one CPU thread
    sw = SwRef(); assert sw.init() == 0
    for klon in (1, 128, 512, 2048, 8192):
        t = fortran_sw_time(sw._lib, c1, klon)
        res["sw_fortran_cpu"].append(dict(klon=klon, time_s=t, ms_per_col=1e3 * t / klon))
        print("SW Fortran-CPU KLON %5d: %.4f s (%.3f ms/col)" % (klon, t, 1e3 * t / klon), flush=True)
    # Fortran longwave chain, column by column
    ref = RadRef(); assert ref.init() == 0
    pth = np.empty(c1["nlev"] + 1); pth[0] = c1["T"][0] - 10.0; pth[1:-1] = 0.5 * (c1["T"][:-1] + c1["T"][1:]); pth[-1] = c1["T"][-1]
    c = dict(nlev=c1["nlev"], p_half=c1["p_half"], p_full=c1["p_full"], T=c1["T"], ts=c1["T"][-1], pth=pth, Q=c1["Q"], O3=c1["O3"],
             cc=np.zeros(c1["nlev"]), tau=np.zeros((c1["nlev"], 16)))
    fortran_chain(ref, c)
    ts = []
    for _ in range(5):
        t0 = time.process_time(); fortran_chain(ref, c); ts.append(time.process_time() - t0)
    res["lw_fortran_cpu"] = dict(ms_per_col=1e3 * float(sorted(ts)[2]))
    print("LW Fortran-CPU (four kernels, one column): %.2f ms/col" % res["lw_fortran_cpu"]["ms_per_col"], flush=True)
    out = Path(os.environ.get("RAD_OUT", _HERE)); out.mkdir(parents=True, exist_ok=True)
    (out / "perf_benchmark_v2.json").write_text(json.dumps(res, indent=1))
    print("saved", out / "perf_benchmark_v2.json", flush=True)


if __name__ == "__main__":
    main()
