"""Gradients of the longwave chain for every input, in clear and in cloudy sky.

The forward pass is tested against the Fortran reference elsewhere (test_rrtm_*.py).
These tests cover the backward pass: it must be finite for every input, also in
cloudy sky and for humidity, which two operations of the first version broke
(a fractional power of a negative base in a branch that is not taken, and the
in-place assembly of the overlap fractions).  The derivatives are checked
against central finite differences: of the scheme itself for the skin
temperature, which enters no optical depth, and of the smooth function (the
layer absorptivity evaluated as 1 - exp(-od) instead of read from the table)
for the air temperature and the humidity at every level, because the table
makes the flux a step function of the optical depths.
"""
from __future__ import annotations
import os
import sys
from pathlib import Path
import torch
import pytest

_HERE = Path(__file__).resolve().parent
_PKG_ROOT = Path(next(p for p in (os.environ.get("RAD_ROOT"), _HERE.parent, _HERE.parent.parent / "radiation_solver")
                     if p and (Path(p) / "openifs_radiation").is_dir()))
sys.path[:0] = [str(_PKG_ROOT / "offline_ref"), str(_PKG_ROOT)]

# names of the tensors in the dict returned by _inputs and of the fields of RadLSWInputs
ATTR = dict(pt="pt", pq="pq", o3="o3_mmr", pts="pts", emis="emis", paph="paph", cf="cloud_fraction", tau="tau_lw")
CO2_MMR = 348e-6 * 44.0095 / 28.9644
CH4_MMR = 1.65e-6 * 16.0425 / 28.9644
N2O_MMR = 0.306e-6 * 44.0128 / 28.9644


def _inputs(nlev=60, nlon=3, dtype=torch.float64, seed=0, cloudy=True, leaves=()):
    """RadLSWInputs of ``nlon`` synthetic columns with ``nlev`` levels; returns the inputs
    and the tensors that were used to build them, those named in ``leaves`` as leaves
    of the graph."""
    from openifs_radiation.rrtm_lw.ecrt import RadLSWInputs
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.rand(*s, dtype=dtype, generator=g)
    p_half = 100.0 + 99900.0 * torch.linspace(0.0, 1.0, nlev + 1, dtype=dtype)[:, None].expand(-1, nlon) + 1e-9 * r(nlev + 1, nlon)
    p_full = 0.5 * (p_half[:-1] + p_half[1:])
    dp = p_half[1:] - p_half[:-1]
    pt = 220.0 + 70.0 * torch.linspace(0.0, 1.0, nlev, dtype=dtype)[:, None].expand(-1, nlon) + r(nlev, nlon)
    pts = pt[-1] + 2.0
    pq = (1e-5 + 1e-2 * torch.linspace(0.0, 1.0, nlev, dtype=dtype)[:, None]) * (0.5 + r(nlev, nlon))
    o3 = 1e-8 + 2e-6 * torch.sin(torch.linspace(0.0, 3.0, nlev, dtype=dtype))[:, None] * (0.5 + r(nlev, nlon))
    cf = 0.6 * r(nlev, nlon) * (r(nlev, nlon) > 0.6).to(dtype) if cloudy else torch.zeros(nlev, nlon, dtype=dtype)
    tau = 20.0 * r(nlev, nlon, 16) * (cf > 0.0).unsqueeze(-1) if cloudy else torch.zeros(nlev, nlon, 16, dtype=dtype)
    d = dict(pt=pt, pq=pq, o3=o3, pts=pts, emis=torch.full((nlon,), 0.98, dtype=dtype), paph=p_half, cf=cf, tau=tau)
    for k in leaves:
        d[k] = d[k].clone().requires_grad_(True)
    full = lambda v: torch.full((nlev, nlon), v, dtype=dtype)
    zero = lambda: torch.zeros(nlev, nlon, dtype=dtype)
    inp = RadLSWInputs(
        emis=d["emis"], emiw=torch.full((nlon,), 0.95, dtype=dtype), albd=torch.full((nlon,), 0.15, dtype=dtype),
        albp=torch.full((nlon,), 0.15, dtype=dtype), pts=d["pts"], cloud_fraction=d["cf"], pap=p_full, paph=d["paph"],
        pdp=dp, pt=d["pt"], pth=_half_level_temperatures(d["pt"], d["pts"]), pq=d["pq"],
        co2=full(CO2_MMR), ch4=full(CH4_MMR), n2o=full(N2O_MMR), no2=zero(), cfc11=zero(), cfc12=zero(),
        cfc22=zero(), ccl4=zero(), o3_mmr=d["o3"], aer=None, tau_lw=d["tau"], sw_optics=None)
    return inp, d


def _half_level_temperatures(pt, pts):
    """Half-level temperatures as the model interface forms them."""
    return torch.cat([pt[:1] - 10.0, 0.5 * (pt[:-1] + pt[1:]), pts[None, :]], dim=0)


def _olr(inp, trans_table=True):
    from openifs_radiation.rrtm_lw.driver import rrtm_rrtm_140gp
    return rrtm_rrtm_140gp(inp, novlp=1, trans_table=trans_table)["flux_up"][:, 0]


@pytest.mark.parametrize("cloudy", [False, True])
def test_gradients_finite_for_every_input(cloudy):
    names = ("pt", "pq", "o3", "pts", "emis", "paph", "cf", "tau")
    inp, d = _inputs(cloudy=cloudy, leaves=names)
    from openifs_radiation.rrtm_lw.driver import rrtm_rrtm_140gp
    out = rrtm_rrtm_140gp(inp, novlp=1)
    for y in (out["flux_up"][:, 0], out["flux_down"][:, -1]):
        for k in names:
            d[k].grad = None
        y.sum().backward(retain_graph=True)
        for k in names:
            if d[k].grad is not None:            # inputs that this output does not depend on have none
                assert torch.isfinite(d[k].grad).all(), f"non-finite gradient with respect to {k}, cloudy={cloudy}"


def test_skin_temperature_derivative_against_finite_difference():
    """The skin temperature enters no optical depth: the scheme itself is smooth in it."""
    inp, d = _inputs(nlon=2, cloudy=False, leaves=("pts",))
    _olr(inp).sum().backward()
    ad = d["pts"].grad.clone()
    assert ad.abs().min() > 0.1                  # a derivative of the order of 1 W m-2 K-1
    for eps in (1e-2, 1e-3):
        fd = torch.zeros_like(ad)
        for s in (1.0, -1.0):
            inp2, d2 = _inputs(nlon=2, cloudy=False)
            inp2.pts = inp2.pts + s * eps
            inp2.pth = _half_level_temperatures(inp2.pt, inp2.pts)
            fd += s * _olr(inp2) / (2 * eps)
        assert (torch.abs(fd - ad) / ad.abs()).max() < 1e-9


@pytest.mark.parametrize("key, relative", [("pt", False), ("pq", True)])
def test_level_derivatives_against_finite_difference_of_the_smooth_function(key, relative):
    """Air temperature and humidity enter the optical depths: compare with central finite
    differences of the smooth function at every level; one batch holds every perturbed column."""
    nlev, nlon = 40, 2
    inp, d = _inputs(nlev=nlev, nlon=nlon, cloudy=False, leaves=(key,))
    _olr(inp, trans_table=False).sum().backward()
    ad = d[key].grad
    base = {k: v.detach().clone() for k, v in d.items()}
    # column c = i * nlev + k of the batch is column i with level k perturbed
    rep = lambda v: v.repeat_interleave(nlev, dim=1) if v.ndim > 1 else v.repeat_interleave(nlev)
    kk = torch.arange(nlev).repeat(nlon)
    cc = (torch.arange(nlon)[:, None] * nlev + torch.arange(nlev)[None, :]).reshape(-1)
    fd = torch.zeros_like(ad)
    for s in (1.0, -1.0):
        inp2, _ = _inputs(nlev=nlev, nlon=nlon * nlev, cloudy=False)
        for k, v in base.items():
            setattr(inp2, ATTR[k], rep(v))
        pert = rep(base[key])
        eps = 0.01 * pert[kk, cc] if relative else torch.full_like(pert[kk, cc], 1e-2)
        pert = pert.clone()
        pert[kk, cc] += s * eps
        setattr(inp2, ATTR[key], pert)
        inp2.pth = _half_level_temperatures(inp2.pt, inp2.pts)
        val = _olr(inp2, trans_table=False).detach().reshape(nlon, nlev).t()
        fd += s * val / (2.0 * eps.reshape(nlon, nlev).t())
    assert torch.isfinite(fd).all()
    rel = (fd - ad).abs() / ad.abs().clamp(min=1e-12)
    # the residual error is the curvature of the flux over the perturbation, not the derivative
    assert torch.median(rel) < 1e-4, f"{key}: median relative error {torch.median(rel).item():.2e}"
    assert (rel < 5e-2).float().mean() > 0.9, f"{key}: fraction within 5e-2 is {(rel < 5e-2).float().mean().item():.2f}"
