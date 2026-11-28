#!/usr/bin/env python3
"""All manuscript figures, drawn from the ``*_v2`` result files in ``$RAD_OUT``.

Run on the server after ``run_all_v2.sh`` (and the performance benchmark):
``RAD_OUT=<results> FIG_OUT=<figures> python3 plot_all_v2.py [names...]``.
No figure carries a figure-level title; panel labels are left-aligned and
global maps have coastlines and gridlines (``plot_style``).  Map longitudes are
brought into [-180, 180) and sorted before drawing, so that the mesh never
crosses the dateline.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
import cartopy.crs as ccrs

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from plot_style import colorbar_shrink, make_global_axes  # noqa: E402

R = Path(os.environ.get("RAD_OUT", "."))
OUT = Path(os.environ.get("FIG_OUT", R / "figures_v2"))
ORDER = ["60N", "45N", "EQ", "60S"]
COLORS = {"60N": "#1f77b4", "45N": "#2ca02c", "EQ": "#d62728", "60S": "#9467bd"}
PTICKS = [1000, 700, 500, 300, 200, 100, 50, 20, 10, 5, 2, 1]


def load(name):
    return json.loads((R / name).read_text())


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    pdf = OUT / f"{name}.pdf"
    # A map with one filled cell per grid point is large as matplotlib writes it; ghostscript
    # rewrites the same vector content in a fraction of the size.
    if pdf.stat().st_size > 4e6 and shutil.which("gs"):
        tmp = pdf.with_suffix(".gs.pdf")
        subprocess.run(["gs", "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=pdfwrite", "-dCompatibilityLevel=1.5",
                        "-dPDFSETTINGS=/printer", f"-sOutputFile={tmp}", str(pdf)], capture_output=True)
        if tmp.exists() and tmp.stat().st_size < pdf.stat().st_size:
            tmp.replace(pdf)
    print("saved", pdf, flush=True)


def logp_axis(ax, top=0.5):
    ax.set_yscale("log")
    ax.set_ylim(1050, top)
    ax.yaxis.set_major_locator(mticker.FixedLocator(PTICKS))
    ax.yaxis.set_major_formatter(mticker.ScalarFormatter())
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_ylabel("Pressure (hPa)")


def region_legend(fig, loc="outside lower center"):
    handles = [Line2D([], [], color=COLORS[n], lw=2, label=n) for n in ORDER]
    fig.legend(handles=handles, loc=loc, ncol=4, frameon=False, fontsize=9)


# --------------------------------------------------------------------------- Fig. 1
def fig1():
    d = load("multi_region_fluxes_v2.json")
    fig, axes = plt.subplots(2, 4, figsize=(15, 9.3), constrained_layout=True, sharey=True)
    for ax in axes.flat:
        logp_axis(ax, 0.2)
    for r in d["regions"]:
        nm = r["name"]
        c, pf, ph = COLORS[nm], np.array(r["p_full_hpa"]), np.array(r["p_half_hpa"])
        axes[0, 0].plot(r["T"], pf, color=c, lw=1.8)
        axes[0, 1].plot(np.array(r["Q"]) * 1e3, pf, color=c, lw=1.8)
        axes[0, 2].plot(np.array(r["O3"]) * 1e9, pf, color=c, lw=1.8)
        axes[0, 3].plot(r["sw_down"], ph, color=c, lw=1.8)
        axes[0, 3].plot(r["sw_up"], ph, color=c, lw=1.2, ls="--")
        axes[1, 0].plot(r["lw_up"], ph, color=c, lw=1.8)
        axes[1, 1].plot(r["lw_down"], ph, color=c, lw=1.8)
        axes[1, 2].plot(r["sw_heat"], pf, color=c, lw=1.8)
        axes[1, 3].plot(r["lw_heat"], pf, color=c, lw=1.8)
        axes[1, 3].plot(r["net_heat"], pf, color=c, lw=1.2, ls="--")
    labels = ["(a) Temperature (K)", "(b) Specific humidity (g kg$^{-1}$)", "(c) Ozone mass mixing ratio ($\\mu$g kg$^{-1}$)",
              "(d) Shortwave flux (W m$^{-2}$)",
              "(e) Longwave upward flux (W m$^{-2}$)", "(f) Longwave downward flux (W m$^{-2}$)",
              "(g) Shortwave heating rate (K d$^{-1}$)", "(h) Longwave (solid) and net (dashed) heating rate (K d$^{-1}$)"]
    for ax, lab in zip(axes.flat, labels):
        ax.set_title(lab, loc="left", fontsize=10)
        ax.grid(alpha=0.25, lw=0.5)
        ax.axvline(0, color="0.6", lw=0.6)
    axes[0, 0].set_xlim(180, 305)
    axes[0, 1].set_xscale("log")
    axes[0, 1].set_xlim(0.2, 25)
    axes[0, 3].plot([], [], color="0.3", lw=1.8, label="downward")
    axes[0, 3].plot([], [], color="0.3", lw=1.2, ls="--", label="upward")
    axes[0, 3].legend(loc="upper center", fontsize=8, frameon=False, bbox_to_anchor=(0.58, 0.72))
    axes[1, 3].legend(handles=[Line2D([], [], color="0.3", lw=1.8, label="longwave"),
                               Line2D([], [], color="0.3", lw=1.2, ls="--", label="shortwave + longwave")],
                      loc="lower right", fontsize=8, frameon=False)
    region_legend(fig, loc="outside lower center")
    save(fig, "fig1_flux_profiles")


# --------------------------------------------------------------------------- Fig. 2
def fig2():
    d = load("fig2_sw_profiles_v2.json")
    prof = {r["name"]: r for r in load("multi_region_fluxes_v2.json")["regions"]}
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.3), constrained_layout=True)
    for k, c in enumerate(d["columns"]):
        nm = c["name"]
        ax = axes.flat[k]
        col = COLORS[nm]
        ph = np.array(prof[nm]["p_half_hpa"])
        ax.plot(c["sw_down"], ph, color=col, lw=1.8)
        ax.plot(c["sw_up"], ph, color=col, lw=1.2, ls="--")
        s = slice(None, None, 5)
        ax.plot(np.array(c["sw_down_fortran"])[s], ph[s], "x", color="k", ms=5, mew=0.9)
        ax.plot(np.array(c["sw_up_fortran"])[s], ph[s], "+", color="k", ms=6, mew=0.9)
        logp_axis(ax, 0.5)
        ax.set_title("(%s) %s, $\\mu_0$ = %.3f" % ("abcd"[k], nm, c["mu0"]), loc="left", fontsize=10)
        ax.set_xlabel("Shortwave flux, six bands summed (W m$^{-2}$)")
        ax.grid(alpha=0.25, lw=0.5)
    axes.flat[0].legend(handles=[Line2D([], [], color="0.3", lw=1.8, label="differentiable scheme, downward"),
                                 Line2D([], [], color="0.3", lw=1.2, ls="--", label="differentiable scheme, upward"),
                                 Line2D([], [], color="k", marker="x", ls="none", ms=5, label="Fortran, downward"),
                                 Line2D([], [], color="k", marker="+", ls="none", ms=6, label="Fortran, upward")],
                        loc="upper left", fontsize=7.5, frameon=False, bbox_to_anchor=(0.42, 0.62))
    ax = axes.flat[4]
    for c in d["columns"]:
        nm = c["name"]
        ph = np.array(prof[nm]["p_half_hpa"])
        ax.scatter(np.array(c["diff_down"]), ph, s=7, color=COLORS[nm], label="%s, downward" % nm)
        ax.scatter(np.array(c["diff_up"]), ph, s=7, color=COLORS[nm], marker="x", label="%s, upward" % nm)
    ax.axvline(2.2e-13, color="0.4", lw=0.8, ls=":")
    ax.text(2.4e-13, 600, "$\\varepsilon_\\mathrm{mach}\\times$ 1000 W m$^{-2}$", fontsize=7.5, color="0.3", rotation=90, va="bottom")
    logp_axis(ax, 0.5)
    ax.set_xscale("log")
    ax.set_xlim(1e-17, 1e-11)
    ax.set_title("(e) Largest absolute difference over the six bands (W m$^{-2}$)", loc="left", fontsize=10)
    ax.legend(fontsize=7.5, frameon=False, ncol=2, loc="upper right", bbox_to_anchor=(1.0, 0.93))
    ax.grid(alpha=0.25, lw=0.5)
    ax = axes.flat[5]
    x = np.arange(1, 7)
    ax.bar(x - 0.2, d["max_abs_diff_down"], width=0.38, color="#3b6ea5", label="downward")
    ax.bar(x + 0.2, d["max_abs_diff_up"], width=0.38, color="#c46a3b", label="upward")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xlabel("Shortwave band")
    ax.set_ylabel("max $|$differentiable $-$ Fortran$|$ (W m$^{-2}$)")
    ax.set_title("(f) Largest difference per band, four columns", loc="left", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.25, lw=0.5, axis="y")
    save(fig, "fig2_vertical_comparison")


# --------------------------------------------------------------------------- maps
def sort_lon(lons, field):
    """Longitudes into [-180, 180) in ascending order; the field is permuted accordingly."""
    l2 = ((np.asarray(lons, dtype=np.float64) + 180.0) % 360.0) - 180.0
    order = np.argsort(l2)
    return l2[order], np.asarray(field)[..., order]


def edges(c, step, clip=None):
    c = np.asarray(c, dtype=np.float64)
    e = np.concatenate([c - step / 2.0, [c[-1] + step / 2.0]])
    return np.clip(e, *clip) if clip else e


def draw(ax, lons, lats, field, cmap, label, vmin=None, vmax=None, center=None, lat_step=None, lon_step=None):
    x, f = sort_lon(lons, field)
    xe = edges(x, lon_step or float(np.diff(x).mean()), (-180.0, 180.0))
    ye = edges(lats, lat_step or abs(float(np.diff(lats).mean())), (-90.0, 90.0))
    f = np.ma.masked_invalid(np.asarray(f, dtype=np.float64))
    norm = TwoSlopeNorm(vmin=vmin, vcenter=center, vmax=vmax) if center is not None else None
    im = ax.pcolormesh(xe, ye, f, cmap=cmap, norm=norm, vmin=None if norm is not None else vmin,
                       vmax=None if norm is not None else vmax, transform=ccrs.PlateCarree(), shading="flat")
    colorbar_shrink(im, ax, label, shrink=0.8)
    return im


def fig3():
    g = np.load(R / "global_sw_maps.npz")
    lats, lons, mu = g["lats"], g["lons"], g["mu0"]
    fig, ax = make_global_axes(2, 2, (15, 8))
    draw(ax[0], lons, lats, g["fd_sfc"], "YlOrRd", "Surface downward SW flux (W m$^{-2}$)", vmin=0, vmax=1100, lat_step=0.25, lon_step=1.0)
    draw(ax[1], lons, lats, g["fu_toa"], "YlOrRd", "TOA upward SW flux (W m$^{-2}$)", vmin=0, vmax=400, lat_step=0.25, lon_step=1.0)
    day = mu > 0.01
    alb = np.where(day, g["fu_toa"] / np.where(day, g["fd_toa"], 1.0), np.nan)
    draw(ax[2], lons, lats, alb, "viridis", "Clear-sky planetary albedo", vmin=0.05, vmax=0.7, lat_step=0.25, lon_step=1.0)
    draw(ax[3], lons, lats, np.where(day, mu, np.nan), "YlGnBu", "Cosine of the solar zenith angle $\\mu_0$ (night in grey)",
         vmin=0.0, vmax=1.0, lat_step=0.25, lon_step=1.0)
    for a, t in zip(ax, ["(a) Surface downward shortwave flux", "(b) Reflected shortwave flux at the TOA",
                         "(c) Clear-sky planetary albedo", "(d) Solar zenith angle"]):
        a.set_title(t, loc="left", fontsize=10)
    save(fig, "fig4_global_sw_maps")


def fig4():
    g = np.load(R / "cloudy_lw_global.npz")
    lats, lons = g["lats"], g["lons"]
    fig, ax = make_global_axes(1, 2, (15, 4.6))
    draw(ax[0], lons, lats, g["lw_clr_olr"], "YlOrRd", "OLR (W m$^{-2}$)", vmin=120, vmax=320)
    draw(ax[1], lons, lats, g["lw_clr_sfc"], "YlOrRd", "Surface downward LW flux (W m$^{-2}$)", vmin=80, vmax=440)
    ax[0].set_title("(a) Clear-sky outgoing longwave radiation", loc="left", fontsize=10)
    ax[1].set_title("(b) Clear-sky surface downward longwave flux", loc="left", fontsize=10)
    save(fig, "lw_global_maps")


def fig5():
    g = np.load(R / "cloudy_lw_global.npz")
    lats, lons = g["lats"], g["lons"]
    day = g["mu0"] > 0.01
    sw_sfc = np.where(day, g["sw_cld_sfc"] - g["sw_clr_sfc"], np.nan)
    sw_toa = np.where(day, g["sw_clr_toa_up"] - g["sw_cld_toa_up"], np.nan)
    lw_toa = g["lw_clr_olr"] - g["lw_cld_olr"]
    lw_sfc = g["lw_cld_sfc"] - g["lw_clr_sfc"]
    fig, ax = make_global_axes(2, 2, (15, 8.4))
    for a, f, t in ((ax[0], sw_sfc, "(a) Shortwave CRE at the surface"),
                    (ax[1], sw_toa, "(b) Shortwave CRE at the TOA"),
                    (ax[2], lw_toa, "(c) Longwave CRE at the TOA"),
                    (ax[3], lw_sfc, "(d) Longwave CRE at the surface")):
        lo, hi = float(np.nanmin(f)), float(np.nanmax(f))
        cmap = plt.get_cmap("RdBu_r")
        cmap.set_bad("0.85")
        vmin = lo if lo < 0 else -0.05 * hi
        vmax = hi if hi > 0 else -0.05 * lo
        draw(a, lons, lats, f, cmap, "CRE (W m$^{-2}$)", vmin=vmin, center=0.0, vmax=vmax)
        a.set_title(t, loc="left", fontsize=10)
    save(fig, "cloud_cre_global")


# --------------------------------------------------------------------------- Fig. 6
def fig6():
    if not (R / "perf_benchmark_v2.json").exists():
        print("perf_benchmark_v2.json missing, figure 6 skipped")
        return
    d = load("perf_benchmark_v2.json")
    sw, lw = d["sw_gpu"], d["lw_gpu"]
    n, t = np.array([r["ncol"] for r in sw]), np.array([r["time_s"] for r in sw])
    nl, tl = np.array([r["ncol"] for r in lw]), np.array([r["time_s"] for r in lw])
    fk = np.array([r["klon"] for r in d["sw_fortran_cpu"]])
    ft = np.array([r["time_s"] for r in d["sw_fortran_cpu"]])
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.5), constrained_layout=True)
    a.loglog(n, t, "o-", color="#d62728", label="Shortwave, one A100 GPU")
    a.loglog(nl, tl, "s-", color="#ff7f0e", label="Longwave, one A100 GPU")
    a.loglog(fk, ft, "^--", color="#1f77b4", label="Shortwave, Fortran on one CPU thread (one block of columns)")
    if d.get("sw_cpu_torch"):
        cn, ct = (np.array([r["ncol"] for r in d["sw_cpu_torch"]]), np.array([r["time_s"] for r in d["sw_cpu_torch"]]))
        a.loglog(cn, ct, "v:", color="#2ca02c", label="Shortwave, differentiable scheme on one CPU thread")
    a.set_xlabel("Number of atmospheric columns (137 levels)")
    a.set_ylabel("Run time (s)")
    a.set_title("(a) Run time", loc="left")
    a.grid(True, which="both", alpha=0.25)
    a.legend(fontsize=8, frameon=False)
    b.loglog(n, 1e3 * t / n, "o-", color="#d62728", label="Shortwave, GPU")
    b.loglog(nl, 1e3 * tl / nl, "s-", color="#ff7f0e", label="Longwave, GPU")
    b.loglog(fk, 1e3 * ft / fk, "^--", color="#1f77b4", label="Shortwave, Fortran on one CPU thread")
    if "ms_per_col" in d.get("lw_fortran_cpu", {}):
        b.axhline(d["lw_fortran_cpu"]["ms_per_col"], color="#17becf", ls=":",
                  label="Longwave, Fortran on one CPU thread (%.1f ms)" % d["lw_fortran_cpu"]["ms_per_col"])
    b.set_xlabel("Number of atmospheric columns (137 levels)")
    b.set_ylabel("Run time per column (ms)")
    b.set_title("(b) Run time per column", loc="left")
    b.grid(True, which="both", alpha=0.25)
    b.legend(fontsize=8, frameon=False)
    save(fig, "perf_scaling")


# --------------------------------------------------------------------------- Fig. 7
def fig7():
    d = load("lw_gradient_verification_v2.json")
    c = d["columns"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    a.plot([x["t_sfc"] for x in c], [x["olr"] for x in c], "o", color="#d62728")
    for x in c:
        a.annotate(x["name"], (x["t_sfc"], x["olr"]), textcoords="offset points", xytext=(5, 4), fontsize=8)
    a.set_xlabel("Surface temperature (K)")
    a.set_ylabel("OLR (W m$^{-2}$)")
    a.set_title("(a) Clear-sky OLR of eight ERA5 columns", loc="left")
    a.grid(alpha=0.25)
    ag, fd = np.array([x["autograd"] for x in c]), np.array([x["finite_diff"] for x in c])
    b.plot(fd, ag, "o", color="#1f77b4")
    lim = [0.94 * min(ag.min(), fd.min()), 1.06 * max(ag.max(), fd.max())]
    b.plot(lim, lim, "k--", lw=0.8)
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_xlim(lim)
    b.set_ylim(lim)
    b.set_xlabel("Central finite difference, $\\varepsilon = 10^{-3}$ K (W m$^{-2}$ K$^{-1}$)")
    b.set_ylabel("Automatic differentiation (W m$^{-2}$ K$^{-1}$)")
    b.set_title("(b) $\\partial$OLR$/\\partial T_\\mathrm{sfc}$, relative error %.1e to %.1e" % (d["min_rel_err"], d["max_rel_err"]), loc="left")
    b.grid(alpha=0.25, which="both")
    save(fig, "lw_verification")


# --------------------------------------------------------------------------- Fig. 8
def fig8():
    d = load("gradient_verification_v2.json")
    p = np.array(d["p_full_hpa"])
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.6), constrained_layout=True)
    a = axes[0]
    e = np.array([c["eps"] for c in d["convergence_T"]])
    r = np.array([c["rel_err"] for c in d["convergence_T"]])
    a.loglog(e, r, "o-", color="#1f77b4", label="central finite difference")
    a.loglog(e, r[list(e).index(1e-6)] * (e / 1e-6) ** -1.0, "k--", lw=0.9, label="round-off, $\\propto\\varepsilon^{-1}$")
    a.set_xlabel("Perturbation $\\varepsilon$ (K)")
    a.set_ylabel("Relative error of $\\partial F_\\mathrm{sfc}/\\partial T_k$")
    k = d["nlev"] // 2
    a.set_title("(a) Mid-tropospheric level (%.0f hPa)" % p[k], loc="left")
    a.grid(True, which="both", alpha=0.25)
    a.legend(fontsize=8, frameon=False)
    a = axes[1]
    ag, lv = np.array(d["autograd"]["grad_T"]), d["finite_diff"]["sample_levels"]
    fd = d["finite_diff"]["grad_T_sampled"]
    a.plot(ag, p, color="#d62728", lw=1.8, label="automatic differentiation")
    a.plot([fd[str(k)] for k in lv], p[lv], "x", color="#1f77b4", ms=6, label="finite difference, $\\varepsilon = 10^{-4}$ K")
    a.set_xscale("log")
    logp_axis(a, 0.5)
    a.set_xlabel("$\\partial F_\\mathrm{sfc}/\\partial T_k$ (W m$^{-2}$ K$^{-1}$)")
    a.set_title("(b) Vertical profile", loc="left")
    a.grid(alpha=0.25, which="both")
    a.legend(fontsize=8, frameon=False, loc="lower left")
    a = axes[2]
    e = np.array([c["eps"] for c in d["convergence_mu0"]])
    r = np.array([c["rel_err"] for c in d["convergence_mu0"]])
    a.loglog(e, r, "s-", color="#2ca02c")
    a.loglog(e, r[list(e).index(1e-1)] * (e / 1e-1) ** 2.0, "k--", lw=0.9, label="truncation, $\\propto\\varepsilon^{2}$")
    a.loglog(e, r[list(e).index(1e-6)] * (e / 1e-6) ** -1.0, "k:", lw=0.9, label="round-off, $\\propto\\varepsilon^{-1}$")
    a.legend(fontsize=8, frameon=False, loc="upper left")
    a.set_xlabel("Perturbation $\\varepsilon$")
    a.set_ylabel("Relative error of $\\partial F_\\mathrm{sfc}/\\partial\\mu_0$")
    a.set_title("(c) $\\partial F_\\mathrm{sfc}/\\partial\\mu_0$ = %.1f W m$^{-2}$" % d["autograd"]["grad_mu0"], loc="left")
    a.grid(True, which="both", alpha=0.25)
    save(fig, "fig3_gradient_verification")


def grad_panel(ax, lons, lats, f, label, diverging=True, vmin=None, vmax=None):
    x, f = sort_lon(lons, f)
    f = np.asarray(f, dtype=np.float64)
    cmap = plt.get_cmap("RdBu_r" if diverging else "YlOrRd")
    cmap.set_bad("0.85")
    if diverging:
        lim = float(np.nanpercentile(np.abs(f[np.isfinite(f)]), 99.5))
        norm = TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim)
        im = ax.pcolormesh(edges(x, 8.0, (-180.0, 180.0)), edges(lats, 3.0, (-90.0, 90.0)), np.ma.masked_invalid(f),
                           cmap=cmap, norm=norm, transform=ccrs.PlateCarree(), shading="flat")
    else:
        im = ax.pcolormesh(edges(x, 8.0, (-180.0, 180.0)), edges(lats, 3.0, (-90.0, 90.0)), np.ma.masked_invalid(f),
                           cmap=cmap, vmin=vmin, vmax=vmax, transform=ccrs.PlateCarree(), shading="flat")
    colorbar_shrink(im, ax, label, shrink=0.8)


def fig9():
    g = np.load(R / "global_gradients_v2.npz")
    lats, lons = g["lats"], g["lons"]
    fig, ax = make_global_axes(2, 2, (15, 8))
    grad_panel(ax[0], lons, lats, g["fd_sfc"], "Surface downward SW flux (W m$^{-2}$)", diverging=False, vmin=0, vmax=1100)
    grad_panel(ax[1], lons, lats, g["grad_T"], "$\\partial F_\\mathrm{sfc}/\\partial T_\\mathrm{sfc}$ (W m$^{-2}$ K$^{-1}$)")
    grad_panel(ax[2], lons, lats, g["grad_Q"], "$\\partial F_\\mathrm{sfc}/\\partial q_\\mathrm{sfc}$ (W m$^{-2}$ per kg kg$^{-1}$)")
    grad_panel(ax[3], lons, lats, g["grad_mu0"], "$\\partial F_\\mathrm{sfc}/\\partial\\mu_0$ (W m$^{-2}$)", diverging=False, vmin=0, vmax=1300)
    for a, t in zip(ax, ["(a)", "(b)", "(c)", "(d)"]):
        a.set_title(t, loc="left", fontsize=10)
    save(fig, "fig4_global_gradients")


def fig10():
    g = np.load(R / "global_sw_lw_full_v2.npz")
    lats, lons = g["lats"], g["lons"]
    fig, ax = make_global_axes(3, 2, (15, 12))
    grad_panel(ax[0], lons, lats, g["sw_sfc"], "Surface downward SW flux (W m$^{-2}$)", diverging=False, vmin=0, vmax=1100)
    grad_panel(ax[1], lons, lats, g["lw_olr"], "OLR (W m$^{-2}$)", diverging=False, vmin=120, vmax=320)
    grad_panel(ax[2], lons, lats, g["sw_grad_q"], "$\\partial F_\\mathrm{SW}/\\partial q_\\mathrm{sfc}$ (W m$^{-2}$ per kg kg$^{-1}$)")
    grad_panel(ax[3], lons, lats, g["lw_grad_Ts"], "$\\partial F_\\mathrm{OLR}/\\partial T_\\mathrm{sfc}$ (W m$^{-2}$ K$^{-1}$)",
               diverging=False, vmin=0, vmax=2.5)
    grad_panel(ax[4], lons, lats, g["sw_grad_mu0"], "$\\partial F_\\mathrm{SW}/\\partial\\mu_0$ (W m$^{-2}$)", diverging=False, vmin=0, vmax=1300)
    grad_panel(ax[5], lons, lats, g["sw_grad_T"], "$\\partial F_\\mathrm{SW}/\\partial T_\\mathrm{sfc}$ (W m$^{-2}$ K$^{-1}$)")
    for a, t in zip(ax, ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]):
        a.set_title(t, loc="left", fontsize=10)
    save(fig, "global_sw_lw_kernels")


# --------------------------------------------------------------------------- Figs. 11, 12
def fig11():
    d1, d2, d3 = load("calibration_results_v2.json"), load("calibration2d_results_v2.json"), load("calibration6d_results_v2.json")
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), constrained_layout=True)
    a = axes[0]
    h = d1["autograd"]["history"]
    a.semilogy([x["eval"] for x in h], [x["loss"] for x in h], "o-", ms=3.5, color="#1f77b4", label="L-BFGS with automatic gradients")
    a.semilogy(np.arange(1, len(d1["grid_search"]["losses"]) + 1), d1["grid_search"]["losses"], "s", ms=4, color="#2ca02c", label="grid search, 19 values")
    a.set_xlabel("Forward evaluations")
    a.set_ylabel("Loss $L$ (W$^2$ m$^{-4}$)")
    a.set_title("(a) Experiment 1: $\\alpha$ = %.6f, truth %.2f" % (d1["autograd"]["alpha_recovered"], d1["alpha_true"]), loc="left")
    a.grid(True, which="both", alpha=0.25)
    a.set_xlim(left=0)
    a.legend(fontsize=8, frameon=False, loc="lower left")
    a = axes[1]
    h = d2["autograd"]["history"]
    th = np.array([x["theta"] for x in h])
    sc = a.scatter(th[:, 0], th[:, 1], c=np.arange(len(th)), cmap="viridis", s=14, edgecolor="none")
    a.plot(th[:, 0], th[:, 1], "-", color="0.6", lw=0.7)
    a.plot(*d2["theta_init"], "o", mfc="none", mec="k", ms=9, label="initial guess")
    a.plot(*d2["theta_true"], "*", color="#d62728", ms=13, label="truth")
    a.plot(*d2["autograd"]["theta_recovered"], "x", color="k", ms=9, label="recovered")
    plt.colorbar(sc, ax=a, label="forward evaluation", shrink=0.85)
    a.set_xlabel("Surface albedo $\\alpha$")
    a.set_ylabel("Cloud fraction $c_f$")
    a.set_title("(b) Experiment 2: relative error %.1e" % d2["autograd"]["s_rel_err"], loc="left")
    a.legend(fontsize=8, frameon=False)
    a = axes[2]
    s_rec, s_true = np.array(d3["autograd"]["s_recovered"]), np.array(d3["s_true"])
    x = np.arange(1, 7)
    a.bar(x - 0.2, s_true, width=0.38, color="0.75", label="truth")
    a.bar(x + 0.2, s_rec, width=0.38, color="#1f77b4", label="recovered")
    a.set_xticks(x)
    a.set_xlabel("Shortwave band")
    a.set_ylabel("Scaling of the cloud optical thickness")
    a.set_title("(c) Experiment 3: relative error %.3f" % d3["autograd"]["s_rel_err"], loc="left")
    a.legend(fontsize=8, frameon=False)
    a.grid(alpha=0.25, axis="y")
    save(fig, "fig5_calibration")


def fig12():
    d = load("flux_residual_v2.json")
    n, x = len(d["resid_init"]), np.arange(len(d["resid_init"]))
    fig, a = plt.subplots(figsize=(13, 4.6), constrained_layout=True)
    a.bar(x - 0.2, d["resid_init"], width=0.4, color="#d62728", label="initial guess (RMSE %.1f W m$^{-2}$)" % d["rmse_init"])
    a.bar(x + 0.2, d["resid_rec"], width=0.4, color="#1f77b4", label="recovered (RMSE %.1e W m$^{-2}$)" % d["rmse_rec"])
    a.set_yscale("log")
    a.set_xticks(x)
    a.set_xlabel("ERA5 column")
    a.set_ylabel("$|F_\\mathrm{sim} - F_\\mathrm{obs}|$ at the surface (W m$^{-2}$)")
    a.set_ylim(top=float(np.max(d["resid_init"])) * 30)
    a.legend(fontsize=9, frameon=False, loc="upper center", ncol=2)
    a.grid(alpha=0.25, axis="y")
    save(fig, "fig6b_flux_fit")


FIGS = {"fig1": fig1, "fig2": fig2, "fig3": fig3, "fig4": fig4, "fig5": fig5, "fig6": fig6, "fig7": fig7, "fig8": fig8,
        "fig9": fig9, "fig10": fig10, "fig11": fig11, "fig12": fig12}

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    names = sys.argv[1:] or list(FIGS)
    for nm in names:
        try:
            FIGS[nm]()
        except Exception as exc:  # report and continue with the other figures
            print("FAILED", nm, repr(exc), flush=True)
