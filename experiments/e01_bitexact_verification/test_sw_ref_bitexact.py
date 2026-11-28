"""SW kernel bit-exact validation: torch port vs offline Fortran reference.

Validates the classic IFS shortwave kernels against libsw_ref.so (compiled
verbatim from phys_radi/sw*.F90). Starts with swtt (gas transmission), the
bottom of the SW call chain, and expands upward.
"""
from __future__ import annotations
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_HERE = Path(__file__).resolve().parent
# the directory that holds openifs_radiation and offline_ref: $RAD_ROOT, the parent of this file
# (package layout) or radiation_solver/ of the repository
_PKG_ROOT = next(p for p in (os.environ.get("RAD_ROOT"), _HERE.parent, _HERE.parent.parent / "radiation_solver")
                 if p and (Path(p) / "openifs_radiation").is_dir())
sys.path[:0] = [str(_PKG_ROOT / "offline_ref"), str(_PKG_ROOT)]
_SKIP = None
try:
    from offline_ref.sw_ref import SwRef
    if not (_PKG_ROOT / "offline_ref" / "libsw_ref.so").exists():
        _SKIP = "libsw_ref.so not built (run offline_ref/build_ref.sh)"
except Exception as e:  # noqa: BLE001
    _SKIP = f"offline SW ref unavailable: {e}"


@pytest.fixture(scope="module")
def sw_ref():
    r = SwRef()
    assert r.init() == 0
    return r


def _pu_grid(dtype=np.float64):
    """Absorber amounts spanning several orders of magnitude (negative
    logarithmic spacing), matching the regimes swtt sees in production
    (H2O/UMG/O3 column amounts from ~1e-3 to ~1e3)."""
    return np.array(
        [0.0, 1e-3, 1e-2, 1e-1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0],
        dtype=dtype,
    )


@pytest.mark.skipif(_SKIP is not None, reason=_SKIP or "")
@pytest.mark.parametrize("knu,ka", [
    (b, a) for b in range(1, 7) for a in range(1, 4)
])
def test_swtt_bitexact(sw_ref, knu, ka):
    """swtt (gas transmission) must match Fortran bit-exact.

    KA mapping: 1=H2O, 2=CO2(uniformly mixed gas), 3=O3.
    (APAD is declared (6,3,7) in yoesw — only 3 absorbers; swni calls swtt
    with IABSL=3 for the O3 transmission.)
    """
    from openifs_radiation.classic_sw.driver import _swtt_pade

    pu_np = _pu_grid()
    # Fortran reference
    ptr_f = sw_ref.swtt(knu, ka, pu_np)
    # torch port
    pu_t = torch.from_numpy(pu_np)
    ptr_t = _swtt_pade(knu, ka, pu_t).numpy()

    # Both must be finite for all test points.
    assert np.isfinite(ptr_f).all(), f"Fortran swtt produced non-finite values"
    assert np.isfinite(ptr_t).all(), f"torch swtt produced non-finite values"

    abs_diff = np.abs(ptr_t - ptr_f)
    rel_diff = abs_diff / np.maximum(np.abs(ptr_f), 1e-30)
    max_abs = float(abs_diff.max())
    max_rel = float(rel_diff.max())

    print(f"  band{knu} abs{ka}: max|Δ|={max_abs:.3e}, max rel={max_rel:.3e}")
    print(f"    fort: {np.round(ptr_f, 5)}")
    print(f"    torch:{np.round(ptr_t, 5)}")

    # Pade approximant evaluated in pure Fortran vs pure torch/Python must be
    # bit-exact (same Horner scheme). Allow only float-rounding noise.
    assert max_abs < 1e-10, (
        f"swtt band{knu} abs{ka}: max|Δ|={max_abs:.3e} exceeds 1e-10")
    assert max_rel < 1e-10, (
        f"swtt band{knu} abs{ka}: max rel={max_rel:.3e} exceeds 1e-10")


@pytest.mark.skipif(_SKIP is not None, reason=_SKIP or "")
@pytest.mark.parametrize("knu,absorbers", [
    (1, [1]), (1, [2]), (1, [3]),
    (2, [1, 2, 3]),
    (3, [1, 2, 3]),
    (4, [1, 3]),
    (5, [1, 2, 3]),
    (6, [1, 2, 3]),
])
def test_swtt1_bitexact(sw_ref, knu, absorbers):
    """swtt1 (multi-absorber gas transmission) must match Fortran bit-exact.

    Covers single- and multi-absorber combinations across all 6 bands.
    Absorber indices: 1=H2O, 2=UMG(CO2), 3=O3.
    """
    from openifs_radiation.classic_sw.swtt import swtt1

    n = 12
    # random-ish absorber amounts spanning 1e-3..1e3 (regimes: H2O/UMG/O3)
    rng = np.random.default_rng(knu * 100 + len(absorbers))
    kabs = len(absorbers)
    pu = (10.0 ** rng.uniform(-3, 3, size=(n, kabs))).astype(np.float64)

    ptr_f = sw_ref.swtt1(knu, absorbers, pu)
    ptr_t = swtt1(knu, kabs, absorbers, torch.from_numpy(pu)).numpy()

    assert np.isfinite(ptr_f).all()
    assert np.isfinite(ptr_t).all()
    d = np.abs(ptr_t - ptr_f)
    print(f"  band{knu} abs{absorbers}: max|Δ|={d.max():.3e}")
    # Pade Horner: bit-exact (only float rounding).
    assert d.max() < 1e-10, (
        f"swtt1 band{knu} abs{absorbers}: max|Δ|={d.max():.3e}")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))


# ---------------------------------------------------------------------------
# swde: delta-Eddington layer reflectivity/transmissivity
# ---------------------------------------------------------------------------
def _swde_grid():
    """Cartesian grid over the swde input space: asymmetry factor, underlying
    reflectivity, cos(sza), optical thickness, single-scattering albedo.
    Each axis spans the physically-relevant production range."""
    ggs = [0.5, 0.75, 0.85, 0.95]
    prefs = [0.0, 0.2, 0.5, 0.8]
    prmuzs = [0.1, 0.3, 0.5, 1.0]
    pto1s = [0.01, 1.0, 10.0, 100.0]
    pws = [0.1, 0.5, 0.9, 0.999]
    # Build a (N,5) grid (take the diagonal + a few mixes to keep it tractable).
    grid = []
    for g in ggs:
        for p in prefs:
            for m in prmuzs:
                for t in pto1s:
                    for w in pws:
                        grid.append((g, p, m, t, w))
    return np.array(grid, dtype=np.float64)


@pytest.mark.skipif(_SKIP is not None, reason=_SKIP or "")
def test_swde_bitexact(sw_ref):
    """swde (delta-Eddington) must match Fortran bit-exact across the full
    input space (asymmetry / reflectivity / sza / optical thickness / SSA)."""
    from openifs_radiation.classic_sw.swde import swde

    grid = _swde_grid()
    gg, pref, prmuz, pto1, pw = (grid[:, i] for i in range(5))

    out_f = sw_ref.swde(gg, pref, prmuz, pto1, pw)
    te1, t1, te2, t2 = swde(
        torch.from_numpy(gg), torch.from_numpy(pref), torch.from_numpy(prmuz),
        torch.from_numpy(pto1), torch.from_numpy(pw), novlp=1,
    )

    worst = 0.0
    for k, tk in [("pre1", te1), ("ptr1", t1), ("pre2", te2), ("ptr2", t2)]:
        d = np.abs(tk.numpy() - out_f[k])
        md = float(d.max())
        worst = max(worst, md)
        fin_f = np.isfinite(out_f[k]).all()
        fin_t = np.isfinite(tk.numpy()).all()
        print(f"  swde {k}: max|Δ|={md:.3e}, finite fort={fin_f} torch={fin_t}")

    # Delta-Eddington is pure floating-point arithmetic; torch and Fortran use
    # the same exp()/Horner scheme, so only round-off noise (<1e-13) is allowed.
    assert worst < 1e-12, f"swde max deviation {worst:.3e} exceeds 1e-12"
    print(f"  swde bit-exact: worst over all 4 outputs = {worst:.3e}")
