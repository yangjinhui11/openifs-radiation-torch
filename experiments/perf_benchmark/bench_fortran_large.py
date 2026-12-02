"""Measure the Fortran shortwave band solvers at every column count of the GPU series,
so that the run-time ratio in Figure 6 uses measured values only.  Merges into
perf_benchmark_v2.json.  Run on the server (CPU only)."""
import json
import os
import sys
from pathlib import Path
import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
import benchmark_perf_v2 as B
from offline_ref.sw_ref import SwRef
from era5_common import ERA5_NC_DEFAULT, load_era5, o3_cm_atm


def main():
    e = load_era5(ERA5_NC_DEFAULT, i_lat=[360], i_lon=[180], with_clouds=False)
    c1 = dict(nlev=e["nlev"], p_half=e["p_half"][0], p_full=e["p_full"][0], T=e["T"][0], Q=e["Q"][0],
              O3=e["O3"][0], QS=e["QS"][0], poz=o3_cm_atm(e["O3"], e["p_half"])[0],
              mu0=float(np.clip(e["mu0"][0], 0.01, 1.0)), pth=None)
    sw = SwRef()
    assert sw.init() == 0
    out = Path(os.environ["RAD_OUT"])
    res = json.loads((out / "perf_benchmark_v2.json").read_text())
    have = {r["klon"] for r in res["sw_fortran_cpu"]}
    for klon in (16, 64, 256, 1024, 4096, 16384, 32768, 65536, 131072):
        if klon in have:
            continue
        t = B.fortran_sw_time(sw._lib, c1, klon)
        res["sw_fortran_cpu"].append(dict(klon=klon, time_s=t, ms_per_col=1e3 * t / klon))
        print("SW Fortran-CPU KLON %6d: %.4f s (%.4f ms/col)" % (klon, t, 1e3 * t / klon), flush=True)
    res["sw_fortran_cpu"].sort(key=lambda r: r["klon"])
    (out / "perf_benchmark_v2.json").write_text(json.dumps(res, indent=1))
    print("saved", out / "perf_benchmark_v2.json", flush=True)


main()
