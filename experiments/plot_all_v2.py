#!/usr/bin/env python3
"""All manuscript figures, drawn from the ``*_v2`` result files in ``$RAD_OUT``.

Run on the server after ``run_all_v2.sh`` (and the performance benchmark):
``RAD_OUT=<results> FIG_OUT=<figures> python3 plot_all_v2.py [names...]``.
No figure carries a figure-level title; panel labels are left-aligned and
global maps have coastlines and gridlines (``plot_style``).  Map longitudes are
brought into [-180, 180) and sorted before drawing, and the field is drawn as
an image with one pixel per grid point, so that the files stay small.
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
from matplotlib.colors import TwoSlopeNorm, Normalize
from matplotlib.lines import Line2D
import cartopy.crs as ccrs

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from plot_style import colorbar_shrink, setup_geo_axes  # noqa: E402

R = Path(os.environ.get("RAD_OUT", "."))
OUT = Path(os.environ.get("FIG_OUT", R / "figures_v2"))
ORDER = ["60N", "45N", "EQ", "60S"]
COLORS = {"60N": "#1f77b4", "45N": "#2ca02c", "EQ": "#d62728", "60S": "#9467bd"}
PTICKS = [1000, 700, 500, 300, 200, 100, 50, 20, 10, 5, 2, 1]
SURFACE_ALBEDO = 0.15          # as in every experiment of the paper
NIGHT = "0.85"                 # colour of masked (night or undefined) points


def load(name):
    return json.loads((R / name).read_text())


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    pdf = OUT / f"{name}.pdf"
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


def density_colorbar(fig, hb, ax):
    cb = fig.colorbar(hb, ax=ax, shrink=0.85, pad=0.02)
    cb.set_label("Columns per cell (logarithmic)", fontsize=9)
    cb.ax.tick_params(labelsize=8)


# --------------------------------------------------------------------------- Fig. 1
def fig1():
    d = load("multi_region_fluxes_v2.json")
    fig = plt.figure(figsize=(15, 8.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 6)
    axes = [fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4]), fig.add_subplot(gs[0, 4:6]),
            fig.add_subplot(gs[1, 0:3]), fig.add_subplot(gs[1, 3:6])]
    for ax in axes:
        logp_axis(ax, 0.2)
        ax.grid(alpha=0.25, lw=0.5)
        ax.axvline(0, color="0.6", lw=0.6)
    for r in d["regions"]:
        nm = r["name"]
        c = COLORS[nm]
        pf = np.array(r["p_full_hpa"])
        axes[0].plot(r["T"], pf, color=c, lw=1.8)
        axes[1].plot(np.array(r["Q"]) * 1e3, pf, color=c, lw=1.8)
        axes[2].plot(np.array(r["O3"]) * 1e9, pf, color=c, lw=1.8)
        axes[3].plot(r["sw_heat"], pf, color=c, lw=1.8)
        axes[4].plot(r["lw_heat"], pf, color=c, lw=1.8)
        axes[4].plot(r["net_heat"], pf, color=c, lw=1.1, ls="--")
    labels = ["(a) Temperature (K)", "(b) Specific humidity (g kg$^{-1}$)",
              "(c) Ozone mass mixing ratio ($\\mu$g kg$^{-1}$)",
              "(d) Shortwave heating rate (K d$^{-1}$)",
              "(e) Longwave (solid) and net (dashed) heating rate (K d$^{-1}$)"]
    for ax, lab in zip(axes, labels):
        ax.set_title(lab, loc="left", fontsize=10)
    axes[0].set_xlim(180, 305)
    axes[1].set_xscale("log")
    axes[1].set_xlim(0.2, 25)
    axes[4].legend(handles=[Line2D([], [], color="0.3", lw=1.8, label="longwave"),
                            Line2D([], [], color="0.3", lw=1.1, ls="--", label="shortwave + longwave")],
                   loc="lower right", fontsize=8, frameon=False)
    region_legend(fig, loc="outside lower center")
    save(fig, "fig1_flux_profiles")


# --------------------------------------------------------------------------- Fig. 2
def fig2():
    d = load("fig2_sw_profiles_v2.json")
    prof = {r["name"]: r for r in load("multi_region_fluxes_v2.json")["regions"]}
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6), constrained_layout=True)
    for c in d["columns"]:
        nm = c["name"]
        col = COLORS[nm]
        ph = np.array(prof[nm]["p_half_hpa"])
        dd = 1e13 * (np.array(c["sw_down"]) - np.array(c["sw_down_fortran"]))
        du = 1e13 * (np.array(c["sw_up"]) - np.array(c["sw_up_fortran"]))
        axes[0].plot(dd, ph, color=col, lw=1.3, label=nm)
        axes[1].plot(du, ph, color=col, lw=1.3)
    lim = max(float(np.abs(ln.get_xdata()).max()) for ax in axes[:2] for ln in ax.lines)
    for ax, lab in ((axes[0], "(a) Downward flux, six bands summed"), (axes[1], "(b) Upward flux, six bands summed")):
        logp_axis(ax, 0.5)
        ax.set_xlim(-1.15 * lim, 1.15 * lim)
        ax.axvline(0, color="0.5", lw=0.6)
        ax.grid(alpha=0.25, lw=0.5)
        ax.set_title(lab, loc="left", fontsize=10)
        ax.set_xlabel("Reformulated $-$ Fortran (10$^{-13}$ W m$^{-2}$)")
    axes[0].legend(fontsize=8, frameon=False, loc="lower right")
    ax = axes[2]
    x = np.arange(1, 7)
    ax.bar(x - 0.2, d["max_abs_diff_down"], width=0.38, color="#3b6ea5", label="downward")
    ax.bar(x + 0.2, d["max_abs_diff_up"], width=0.38, color="#c46a3b", label="upward")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xlabel("Shortwave band")
    ax.set_ylabel("max $|$reformulated $-$ Fortran$|$ (W m$^{-2}$)")
    ax.set_title("(c) Largest difference per band, four columns", loc="left", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.25, lw=0.5, axis="y")
    save(fig, "fig2_sw_differences")


# --------------------------------------------------------------------------- maps
def sort_lon(lons, field):
    """Longitudes into [-180, 180) in ascending order; the field is permuted accordingly."""
    l2 = ((np.asarray(lons, dtype=np.float64) + 180.0) % 360.0) - 180.0
    order = np.argsort(l2)
    return l2[order], np.asarray(field)[..., order]


def draw(ax, lons, lats, field, cmap, label, vmin=None, vmax=None, center=None):
    """Regular latitude-longitude field as an image with one pixel per grid point."""
    x, f = sort_lon(lons, field)
    lats = np.asarray(lats, dtype=np.float64)
    f = np.ma.masked_invalid(np.asarray(f, dtype=np.float64))
    if lats[0] > lats[-1]:
        f = f[::-1]
    dlon, dlat = float(np.diff(x).mean()), abs(float(np.diff(lats).mean()))
    cmap = plt.get_cmap(cmap).copy()
    cmap.set_bad(NIGHT)
    norm = TwoSlopeNorm(vmin=vmin, vcenter=center, vmax=vmax) if center is not None else Normalize(vmin, vmax)
    im = ax.imshow(f, cmap=cmap, norm=norm, interpolation="nearest", origin="lower",
                   extent=(-180.0 - dlon / 2.0, 180.0 + dlon / 2.0, -90.0 - dlat / 2.0, 90.0 + dlat / 2.0),
                   transform=ccrs.PlateCarree())
    colorbar_shrink(im, ax, label, shrink=0.8)
    return im


def diverging_limits(f, pct=99.5):
    v = np.asarray(f, dtype=np.float64)
    lim = float(np.nanpercentile(np.abs(v[np.isfinite(v)]), pct))
    return -lim, lim


def map_and_plots(nrows_map, ncols_plot):
    """Figure with one row of two global maps above one row of two ordinary panels."""
    fig = plt.figure(figsize=(15, 8.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 4)
    maps = [fig.add_subplot(gs[0, 0:2], projection=ccrs.PlateCarree()), fig.add_subplot(gs[0, 2:4], projection=ccrs.PlateCarree())]
    for a in maps:
        setup_geo_axes(a)
    return fig, maps, [fig.add_subplot(gs[1, 0:2]), fig.add_subplot(gs[1, 2:4])]


def weighted_median(v, w):
    o = np.argsort(v)
    cw = np.cumsum(w[o])
    return float(v[o][int(np.searchsorted(cw, 0.5 * cw[-1]))])


def binned_median(x, v, w, edges, minimum=20):
    """Area-weighted median of ``v`` in bins of ``x``; NaN where fewer than ``minimum`` points."""
    which = np.clip(np.digitize(x, edges) - 1, 0, len(edges) - 2)
    out = np.full(len(edges) - 1, np.nan)
    for j in range(len(out)):
        m = which == j
        if m.sum() >= minimum:
            out[j] = weighted_median(v[m], w[m])
    return out


def fig3():
    g = np.load(R / "global_sw_maps.npz")
    lats, lons, mu = g["lats"], g["lons"], g["mu0"]
    fig, maps, plots = map_and_plots(2, 2)
    day = mu > 0.01
    absorbed = np.where(day, g["fd_toa"] - g["fu_toa"] - (1.0 - SURFACE_ALBEDO) * g["fd_sfc"], np.nan)
    draw(maps[0], lons, lats, g["fd_sfc"], "YlOrRd", "Surface downward SW flux (W m$^{-2}$)", vmin=0, vmax=1100)
    draw(maps[1], lons, lats, absorbed, "YlOrRd", "SW flux absorbed by the atmosphere (W m$^{-2}$)", vmin=0, vmax=400)
    maps[0].set_title("(a) Surface downward shortwave flux", loc="left", fontsize=10)
    maps[1].set_title("(b) Shortwave flux absorbed by the atmosphere", loc="left", fontsize=10)
    # transmittance and planetary albedo of the sunlit columns against the cosine of the zenith angle
    m = mu[day]
    w = np.broadcast_to(np.cos(np.deg2rad(lats))[:, None], mu.shape)[day]
    edges = np.linspace(0.0, 1.0, 51)
    cen = 0.5 * (edges[1:] + edges[:-1])
    for a, v, yl, col, t in ((plots[0], g["fd_sfc"] / g["fd_toa"], "Transmittance $F_\\mathrm{sfc}/F_\\mathrm{TOA}$",
                              "#1f77b4", "(c) Atmospheric transmittance"),
                             (plots[1], g["fu_toa"] / g["fd_toa"], "Planetary albedo $F_\\mathrm{TOA}^{\\uparrow}/F_\\mathrm{TOA}$",
                              "#d62728", "(d) Planetary albedo")):
        v = v[day]
        hb = a.hexbin(m, v, gridsize=(60, 40), bins="log", cmap="Greys", mincnt=1, linewidths=0.2, edgecolors="face")
        density_colorbar(fig, hb, a)
        a.plot(cen, binned_median(m, v, w, edges), color=col, lw=1.8, label="area-weighted median")
        a.set_xlim(0, 1)
        a.set_ylim(0, 1)
        a.set_xlabel("Cosine of the solar zenith angle $\\mu_0$")
        a.set_ylabel(yl)
        a.set_title(t + ", sunlit columns", loc="left", fontsize=10)
        a.grid(alpha=0.25, lw=0.5)
        a.legend(fontsize=8, frameon=False, loc="center right")
    save(fig, "fig3_clear_sky_sw")


def fig4():
    g = np.load(R / "cloudy_lw_global.npz")
    lats, lons = g["lats"], g["lons"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.6), constrained_layout=True, subplot_kw={"projection": ccrs.PlateCarree()})
    for ax in axes:
        setup_geo_axes(ax)
    draw(axes[0], lons, lats, g["lw_clr_olr"], "YlOrRd", "OLR (W m$^{-2}$)", vmin=120, vmax=330)
    draw(axes[1], lons, lats, g["lw_clr_sfc"], "YlOrRd", "Surface downward LW flux (W m$^{-2}$)", vmin=80, vmax=460)
    axes[0].set_title("(a) Clear-sky outgoing longwave radiation", loc="left", fontsize=10)
    axes[1].set_title("(b) Clear-sky surface downward longwave flux", loc="left", fontsize=10)
    save(fig, "lw_global_maps")


def fig5():
    g = np.load(R / "cloudy_lw_global.npz")
    lats, lons = g["lats"], g["lons"]
    day = g["mu0"] > 0.01
    sw_sfc = np.where(day, g["sw_cld_sfc"] - g["sw_clr_sfc"], np.nan)
    sw_toa = np.where(day, g["sw_clr_toa_up"] - g["sw_cld_toa_up"], np.nan)
    lw_toa = g["lw_clr_olr"] - g["lw_cld_olr"]
    lw_sfc = g["lw_cld_sfc"] - g["lw_clr_sfc"]
    fig, axes = plt.subplots(2, 2, figsize=(15, 8.4), constrained_layout=True, subplot_kw={"projection": ccrs.PlateCarree()})
    axes = axes.ravel()
    for ax in axes:
        setup_geo_axes(ax)
    # the longwave effect at the surface is positive everywhere: sequential colours there
    for a, f, t, seq in zip(axes, (sw_sfc, sw_toa, lw_toa, lw_sfc),
                            ("(a) Shortwave CRE at the surface", "(b) Shortwave CRE at the TOA",
                             "(c) Longwave CRE at the TOA", "(d) Longwave CRE at the surface"),
                            (False, False, False, True)):
        if seq:
            draw(a, lons, lats, f, "YlOrRd", "CRE (W m$^{-2}$)", vmin=0, vmax=float(np.nanpercentile(f, 99.5)))
        else:
            vmin, vmax = diverging_limits(f, 100.0)
            draw(a, lons, lats, f, "RdBu_r", "CRE (W m$^{-2}$)", vmin=vmin, vmax=vmax, center=0.0)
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
    ms_sw = {r["klon"]: r["ms_per_col"] for r in d["sw_fortran_cpu"]}
    ms_lw = d["lw_fortran_cpu"]["ms_per_col"]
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
    # run time of the Fortran code on one core for the same number of columns, divided by the GPU time
    have = np.array([k for k in n if k in ms_sw])
    tr = np.array([ms_sw[k] * 1e-3 * k / t[list(n).index(k)] for k in have])
    b.loglog(have, tr, "o-", color="#d62728", label="Shortwave")
    b.loglog(nl, ms_lw * 1e-3 * nl / tl, "s-", color="#ff7f0e", label="Longwave")
    b.axhline(1.0, color="0.3", lw=0.8, ls="--")
    b.text(1.3, 1.15, "equal run time", fontsize=8, color="0.3")
    b.set_xlabel("Number of atmospheric columns (137 levels)")
    b.set_ylabel("Run time of one processor core over run time of the GPU")
    b.set_title("(b) Ratio of the run times", loc="left")
    b.grid(True, which="both", alpha=0.25)
    b.legend(fontsize=8, frameon=False)
    save(fig, "perf_scaling")


# --------------------------------------------------------------------------- Fig. 7
def fig7():
    d = load("lw_gradient_verification_v2.json")
    p = np.array(d["p_full_hpa"])
    ag_t = np.array(d["autograd_T"])
    lv = d["sample_levels"]
    ag_q = np.array(d["autograd_Q"])
    fig = plt.figure(figsize=(13, 9.6), constrained_layout=True)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 1.15])
    a = fig.add_subplot(gs[0:2, 0])                   # the step, two rows high
    if d.get("staircase"):
        st = d["staircase"]
        x = 1e5 * np.array(st["delta_k"])
        a.plot(x, 1e4 * np.array(st["olr_reformulated"]), "o-", color="#d62728", lw=1.4, ms=5, label="reformulated scheme")
        a.plot(x, 1e4 * np.array(st["olr_fortran"]), "x", color="k", ms=7, mew=1.0, label="Fortran code")
        a.set_xlabel("Change of the air temperature of one level ($10^{-5}$ K)")
        a.set_ylabel("Change of the OLR ($10^{-4}$ W m$^{-2}$)")
        a.set_title("(a) Column 60$^\\circ$N, level at %.0f hPa: a step of the tabulated scheme" % st["p_hpa"], loc="left", fontsize=10)
    a.grid(alpha=0.25, lw=0.5)
    a.legend(fontsize=8, frameon=False)
    show = {"60N": "#1f77b4", "20N": "#2ca02c", "EQ": "#d62728", "75S": "#9467bd"}
    # The right column holds the temperature and humidity profiles.  A symmetric-
    # logarithmic abscissa that starts at zero would hide the sign change of these
    # derivatives, so the limits include the negative side.
    for ax, ag, key, thr, lim, xl, title in (
            (fig.add_subplot(gs[0, 1]), ag_t, "T", 1e-4, (-2e-3, 0.2),
             "$\\partial\\mathrm{OLR}/\\partial T_k$ (W m$^{-2}$ K$^{-1}$)", "(b) Air temperature"),
            (fig.add_subplot(gs[1, 1]), ag_q, "Q", 1e2, (-2e4, 8e3),
             "$\\partial\\mathrm{OLR}/\\partial q_k$ (W m$^{-2}$ per kg kg$^{-1}$)", "Specific humidity")):
        for i, c in enumerate(d["columns"]):
            if c["name"] in show:
                col = show[c["name"]]
                ax.plot(ag[i], p, color=col, lw=1.4, label=c["name"])
                ax.plot(np.array(d["level_checks"][key]["fd_smooth"])[i], p[lv], "x", color=col, ms=4.5, mew=0.9)
        ax.set_xscale("symlog", linthresh=thr)
        ax.set_xlim(*lim)
        logp_axis(ax, 0.5)
        ax.set_xlabel(xl, fontsize=9)
        ax.set_title(title, loc="left", fontsize=9)
        ax.grid(alpha=0.25, which="both")
        if key == "T":
            ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    bins = np.logspace(-13, 2, 76)
    for a, key, lab, col in ((fig.add_subplot(gs[2, 0]), "T", "(c) Air temperature", "#1f77b4"),
                             (fig.add_subplot(gs[2, 1]), "Q", "(d) Specific humidity", "#ff7f0e")):
        c = d["level_checks"][key]
        rs, rt = np.array(c["rel_err_smooth"]).ravel(), np.array(c["rel_err_table"]).ravel()
        a.hist(rs, bins=bins, color=col, alpha=0.35, label="smooth function, small $\\varepsilon$")
        a.hist(rt, bins=bins, histtype="step", color=col, lw=1.4, label="tabulated scheme, large $\\varepsilon$")
        a.set_xscale("log")
        a.set_xlabel("Relative error of the central finite difference")
        a.set_ylabel("Number of columns and levels")
        a.set_title(lab, loc="left", fontsize=10)
        a.grid(alpha=0.25, which="both")
        a.legend(fontsize=8, frameon=False, loc="upper left")
    save(fig, "lw_jacobian")


# --------------------------------------------------------------------------- Fig. 8
def fig8():
    d = load("gradient_verification_v2.json")
    p = np.array(d["p_full_hpa"])
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.6), constrained_layout=True)
    a = axes[0]
    e = np.array([c["eps"] for c in d["convergence_T"]])
    r = np.array([c["rel_err"] for c in d["convergence_T"]])
    a.loglog(e, r, "o-", color="#1f77b4", label="$\\partial F_\\mathrm{sfc}/\\partial T_k$, upper-tropospheric level")
    a.loglog(e, r[list(e).index(1e-6)] * (e / 1e-6) ** -1.0, "k:", lw=0.9, label="$\\propto\\varepsilon^{-1}$")
    e = np.array([c["eps"] for c in d["convergence_mu0"]])
    r = np.array([c["rel_err"] for c in d["convergence_mu0"]])
    a.loglog(e, r, "s-", color="#2ca02c", label="$\\partial F_\\mathrm{sfc}/\\partial\\mu_0$")
    a.loglog(e, r[list(e).index(1e-1)] * (e / 1e-1) ** 2.0, "k--", lw=0.9, label="$\\propto\\varepsilon^{2}$")
    a.legend(fontsize=8, frameon=False)
    a.set_xlabel("Perturbation $\\varepsilon$ (K for temperature, dimensionless for $\\mu_0$)")
    a.set_ylabel("Relative error of the central finite difference")
    a.set_title("(a) Relative error against the perturbation", loc="left", fontsize=10)
    a.grid(True, which="both", alpha=0.25)
    lv = d["finite_diff"]["sample_levels"]
    for a, key, fdkey, sign, lab, xl in (
            (axes[1], "grad_T", "grad_T_sampled", 1.0, "(b) Air temperature",
             "$\\partial F_\\mathrm{sfc}/\\partial T_k$ (W m$^{-2}$ K$^{-1}$)"),
            (axes[2], "grad_Q", "grad_Q_sampled", -1.0, "(c) Specific humidity",
             "$-\\partial F_\\mathrm{sfc}/\\partial q_k$ (W m$^{-2}$ per kg kg$^{-1}$)")):
        ag = sign * np.array(d["autograd"][key])
        fd = np.array([d["finite_diff"][fdkey][str(k)] for k in lv]) * sign
        a.plot(ag, p, color="#d62728", lw=1.8, label="automatic differentiation")
        a.plot(fd, p[lv], "x", color="#1f77b4", ms=6, mew=1.0, label="central finite difference")
        a.set_xscale("log")
        logp_axis(a, 0.5)
        a.set_xlabel(xl)
        a.set_title(lab, loc="left", fontsize=10)
        a.grid(alpha=0.25, which="both")
        a.legend(fontsize=8, frameon=False, loc="lower left")
    save(fig, "sw_jacobian")


# --------------------------------------------------------------------------- Fig. 9
def fig9():
    g = np.load(R / "global_gradients_v2.npz")
    m = np.load(R / "global_sw_maps.npz")                 # incident flux at the TOA of the same grid
    lats, lons = g["lats"], g["lons"]
    assert m["fd_toa"].shape == g["sw_sfc"].shape and np.allclose(m["lats"], lats)
    fig, maps, plots = map_and_plots(2, 2)
    sens = g["grad_Q"] / m["fd_toa"]                    # per unit of the incident flux: removes the day-night geometry
    vmin, vmax = diverging_limits(sens)
    draw(maps[0], lons, lats, sens, "RdBu_r",
         "$(\\partial F_\\mathrm{sfc}/\\partial q_\\mathrm{sfc})\\,/F_\\mathrm{TOA}$ (per kg kg$^{-1}$)", vmin=vmin, vmax=vmax, center=0.0)
    draw(maps[1], lons, lats, g["lw_grad_Ts"], "YlOrRd", "$\\partial\\mathrm{OLR}/\\partial T_\\mathrm{sfc}$ (W m$^{-2}$ K$^{-1}$)", vmin=0, vmax=2.5)
    maps[0].set_title("(a) Shortwave flux and surface-level humidity", loc="left", fontsize=10)
    maps[1].set_title("(b) Longwave flux and surface skin temperature", loc="left", fontsize=10)
    ok = np.isfinite(sens.ravel())
    okl = np.isfinite(g["lw_grad_Ts"].ravel())
    for a, x, v, yl, t in ((plots[0], g["pw"].ravel()[ok], sens.ravel()[ok],
                            "$(\\partial F_\\mathrm{sfc}/\\partial q_\\mathrm{sfc})\\,/F_\\mathrm{TOA}$ (per kg kg$^{-1}$)",
                            "(c) Sunlit columns"),
                           (plots[1], g["pw"].ravel()[okl], g["lw_grad_Ts"].ravel()[okl],
                            "$\\partial\\mathrm{OLR}/\\partial T_\\mathrm{sfc}$ (W m$^{-2}$ K$^{-1}$)", "(d) All columns")):
        hb = a.hexbin(x, v, gridsize=60, bins="log", cmap="Greys", mincnt=1, linewidths=0.2, edgecolors="face")
        density_colorbar(fig, hb, a)
        a.set_xlabel("Column water vapour (kg m$^{-2}$)")
        a.set_ylabel(yl)
        a.set_title(t + ", against the column water vapour", loc="left", fontsize=10)
        a.grid(alpha=0.25, lw=0.5)
    # the medians of panels (c) and (d) in classes of column water vapour, for the text
    def med(x, v, lo, hi):
        sel = (x >= lo) & (x < hi)
        return float(np.median(v[sel])) if sel.any() else None
    pw_l, lw_s = g["pw"].ravel()[okl], g["lw_grad_Ts"].ravel()[okl]
    pw, y = g["pw"].ravel()[ok], sens.ravel()[ok]
    (R / "global_sensitivities_summary.json").write_text(json.dumps(dict(
        humidity_sensitivity_per_incident_flux=dict(pw_lt_2=med(pw, y, 0, 2), pw_8_12=med(pw, y, 8, 12), pw_48_52=med(pw, y, 48, 52)),
        olr_sensitivity=dict(pw_lt_2=med(pw_l, lw_s, 0, 2), pw_48_52=med(pw_l, lw_s, 48, 52), pw_68_72=med(pw_l, lw_s, 68, 72))), indent=1))
    save(fig, "global_sensitivities")


# --------------------------------------------------------------------------- Fig. 10
def fig10():
    d1, d2, d3 = load("calibration_results_v2.json"), load("calibration2d_results_v2.json"), load("calibration6d_results_v2.json")
    fr = load("flux_residual_v2.json")
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.6), constrained_layout=True)
    a = axes[0, 0]
    for d, lab, col, mk in ((d1, "Experiment 1", "#1f77b4", "o"), (d2, "Experiment 2", "#ff7f0e", "s"), (d3, "Experiment 3", "#2ca02c", "^")):
        h = d["autograd"]["history"]
        a.semilogy([x["eval"] for x in h], [x["loss"] for x in h], marker=mk, ms=3.5, lw=1.2, color=col, label=lab)
    a.semilogy(np.arange(1, len(d1["grid_search"]["losses"]) + 1), d1["grid_search"]["losses"], "x", ms=4, color="0.4",
               label="Experiment 1, grid search (19 values)")
    a.set_xlabel("Forward evaluations")
    a.set_ylabel("Loss $L$ (W$^2$ m$^{-4}$)")
    a.set_title("(a) Loss against forward evaluations", loc="left", fontsize=10)
    a.grid(True, which="both", alpha=0.25)
    a.set_xlim(left=0)
    a.legend(fontsize=8, frameon=False)
    a = axes[0, 1]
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
    a.set_title("(b) Experiment 2: path of L-BFGS", loc="left", fontsize=10)
    a.legend(fontsize=8, frameon=False)
    a = axes[1, 0]
    s_rec, s_true = np.array(d3["autograd"]["s_recovered"]), np.array(d3["s_true"])
    x = np.arange(1, 7)
    a.plot(x, s_true, "o", color="0.5", ms=10, label="truth")
    a.plot(x, s_rec, "s", color="#1f77b4", ms=6, ls="--", lw=1.0, label="recovered")
    a.set_xticks(x)
    a.set_xlabel("Shortwave band")
    a.set_ylabel("Scaling of the cloud optical thickness")
    a.set_title("(c) Experiment 3: band scalings", loc="left", fontsize=10)
    a.legend(fontsize=8, frameon=False)
    a.grid(alpha=0.25, axis="y")
    a = axes[1, 1]
    n, x = len(fr["resid_init"]), np.arange(len(fr["resid_init"]))
    a.bar(x - 0.2, fr["resid_init"], width=0.4, color="#d62728", label="initial guess")
    a.bar(x + 0.2, fr["resid_rec"], width=0.4, color="#1f77b4", label="recovered")
    a.set_yscale("log")
    a.set_xticks(x)
    a.set_xticklabels([str(i) for i in x], fontsize=7.5)
    a.set_xlabel("ERA5 column")
    a.set_ylabel("$|F_\\mathrm{sim} - F_\\mathrm{obs}|$ at the surface (W m$^{-2}$)")
    a.set_ylim(top=float(np.max(fr["resid_init"])) * 30)
    a.set_title("(d) Experiment 2: residuals", loc="left", fontsize=10)
    a.legend(fontsize=8, frameon=False, loc="upper center", ncol=2)
    a.grid(alpha=0.25, axis="y")
    save(fig, "calibration")


FIGS = {"fig1": fig1, "fig2": fig2, "fig3": fig3, "fig4": fig4, "fig5": fig5, "fig6": fig6, "fig7": fig7, "fig8": fig8,
        "fig9": fig9, "fig10": fig10}

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    names = sys.argv[1:] or list(FIGS)
    for nm in names:
        try:
            FIGS[nm]()
        except Exception as exc:  # report and continue with the other figures
            import traceback
            traceback.print_exc()
            print("FAILED", nm, repr(exc), flush=True)
