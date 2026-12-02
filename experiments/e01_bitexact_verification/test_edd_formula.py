"""The delta-Eddington formulas printed in Section 2.3 of the manuscript, evaluated
directly and compared with the ``swde`` routine.

An earlier version of the manuscript had the exponential as exp(+-nu tau*) instead of
exp(+-Lambda tau*), a denominator a+ e+ - a- e- instead of (a+)^2 e+ - (a-)^2 e-, a wrong
placement of e- in the coefficients c1 and c2, and a wrong sign and factor of the
direct-beam terms in the reflectivity and transmissivity.  This test evaluates the
printed expressions and requires them to agree with the routine to 1e-6, with and
without a reflector below the layer, and checks the limit tau -> 0 (R_e = 0, T_r = 1;
with a reflector of albedo alpha_s below, R_e2 = alpha_s and T_r2 = 1).
"""
from __future__ import annotations
import os
import sys
from pathlib import Path
import torch

_HERE = Path(__file__).resolve().parent
_PKG_ROOT = Path(next(p for p in (os.environ.get("RAD_ROOT"), _HERE.parent, _HERE.parent.parent / "radiation_solver")
                     if p and (Path(p) / "openifs_radiation").is_dir()))
sys.path[:0] = [str(_PKG_ROOT / "offline_ref"), str(_PKG_ROOT)]

from openifs_radiation.classic_sw.swde import swde  # noqa: E402


def _printed_solution(gg, pref, prmuz, pto1, pw):
    """Reflectivity and transmissivity as printed in Eqs. (5)-(7) of the manuscript."""
    f = gg * gg
    ts = (1.0 - pw * f) * pto1
    oms = (1.0 - f) * pw / (1.0 - pw * f)
    gs = gg / (1.0 + gg)
    lam = torch.sqrt(torch.clamp(3.0 * (1.0 - oms) * (1.0 - oms * gs), min=1e-12))
    nu = lam / (1.0 - oms * gs)
    gam = 4.0 / 3.0 * (1.0 - lam ** 2 * prmuz ** 2)
    alpha = oms * prmuz ** 2 * (1.0 + gs * (1.0 - oms)) / gam
    beta = oms * prmuz * (1.0 + 3.0 * gs * prmuz ** 2 * (1.0 - oms)) / gam
    ap, am = 1.0 + 2.0 / 3.0 * nu, 1.0 - 2.0 / 3.0 * nu
    ep = torch.exp(torch.clamp(lam * ts, max=200.0))
    em = 1.0 / ep
    e0 = torch.exp(-torch.clamp(ts / prmuz, min=-200.0, max=200.0))
    alp, alm = alpha + 2.0 / 3.0 * beta, alpha - 2.0 / 3.0 * beta

    def pair(a2m, a2p, a23):
        den = ap * a2p - am * a2m
        c1 = (a2p * alp - am * a23) / den
        c2 = (ap * a23 - a2m * alp) / den
        re = (c1 + c2 - alpha - 2.0 / 3.0 * (nu * (c1 - c2) - beta)) / prmuz
        tr = e0 + (c1 * em + c2 * ep - alpha * e0
                   + 2.0 / 3.0 * (nu * (c1 * em - c2 * ep) - beta * e0)) / prmuz
        return re, tr

    re1, tr1 = pair(am * em, ap * ep, alm * e0)
    re2, tr2 = pair(am * em - pref * ap * em, ap * ep - pref * am * ep,
                    alm * e0 - pref * e0 * (alp - prmuz))
    return re1, tr1, re2, tr2


def test_printed_delta_eddington_matches_routine():
    torch.manual_seed(0)
    n = 24
    g = torch.rand(n, dtype=torch.float64) * 0.9 + 0.05
    tau = torch.rand(n, dtype=torch.float64) * 4.0 + 0.01
    om = torch.rand(n, dtype=torch.float64) * 0.6 + 0.4
    mu0 = torch.rand(n, dtype=torch.float64) * 0.9 + 0.05
    alb = torch.rand(n, dtype=torch.float64) * 0.6
    expected = swde(g, alb, mu0, tau, om)
    got = _printed_solution(g, alb, mu0, tau, om)
    for name, a, b in zip(("R_e", "T_r", "R_e2", "T_r2"), got, expected):
        err = (a - b).abs().max().item()
        assert err < 1e-6, f"{name}: printed formula differs from swde by {err:.2e}"


def test_printed_delta_eddington_limit_zero_optical_depth():
    g = torch.tensor([0.8], dtype=torch.float64)
    om = torch.tensor([0.9], dtype=torch.float64)
    mu0 = torch.tensor([0.5], dtype=torch.float64)
    tau = torch.zeros(1, dtype=torch.float64)
    alb = torch.tensor([0.3], dtype=torch.float64)
    re1, tr1, re2, tr2 = _printed_solution(g, alb, mu0, tau, om)
    # the limit is reached by cancellation of large terms, so allow round-off.
    # Without a reflector the layer is invisible (R_e = 0, T_r = 1); with a reflector
    # of albedo alpha_s below, the system reflects alpha_s and still transmits 1.
    assert abs(re1.item()) < 1e-7 and abs(tr1.item() - 1.0) < 1e-12
    assert abs(re2.item() - alb.item()) < 1e-7 and abs(tr2.item() - 1.0) < 1e-12
