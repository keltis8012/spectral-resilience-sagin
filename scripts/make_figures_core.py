# -*- coding: utf-8 -*-
"""make_figures_core.py -- draft figures F1, F2, F3, F7 for the core pipeline.

Style contract for the manuscript: single column 3.5 in, double column 7.0 in,
7-8 pt labels, no in-figure titles (only panel letters), vector PDF plus 300 dpi
PNG, and a palette that survives grayscale printing (colour is always backed by
linestyle and marker shape).
"""
from __future__ import annotations

import csv
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402
from matplotlib.ticker import MultipleLocator        # noqa: E402

import config                                        # noqa: E402
import metrics                                       # noqa: E402
import utils                                         # noqa: E402

# ------------------------------------------------------------------- styling
W_DOUBLE = 7.0
W_SINGLE = 3.5
H_ROW = 2.45

ADM_COLORS = ["#1f1f1f", "#3d5a80", "#7f9db9", "#b8c6d6"]
INC_COLORS = ["#b2182b", "#d6604d", "#f4a582"]
ADM_STYLES = ["-", "--", "-.", ":"]
ADM_MARKERS = ["o", "s", "^", "D"]


def style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 7.5,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 6.8,
        "axes.linewidth": 0.7,
        "lines.linewidth": 1.0,
        "lines.markersize": 2.6,
        "savefig.dpi": 300,
        "figure.dpi": 150,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.axisbelow": True,
    })


def panel(ax, letter):
    ax.text(0.015, 1.015, f"({letter})", transform=ax.transAxes, fontsize=8.5,
            fontweight="bold", va="bottom", ha="left")


def grid(ax):
    ax.grid(True, ls=":", lw=0.5, color="0.75", alpha=0.7)


def save(fig, name):
    utils.ensure_dirs(config.FIG_DIR)
    pdf = config.FIG_DIR / f"{name}.pdf"
    png = config.FIG_DIR / f"{name}.png"
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.01)
    fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    print(f"  saved {pdf.name} ({os.path.getsize(pdf) // 1024} kB) + PNG")


def _load(name):
    return np.load(config.DATA_DIR / "graphs" / f"{name}.npz")


# ------------------------------------------------------------------- F1
def figure_F1():
    """Failure profiles, the redundancy shift, and the spectral scores."""
    fig, axes = plt.subplots(1, 3, figsize=(7.8, H_ROW))
    fig.subplots_adjust(left=0.055, right=0.74, top=0.86, bottom=0.17,
                        wspace=0.38)
    q_ir = np.arange(81) / 80.0
    rho_ir = _load("constellation_iridium_calib")["rho"].astype(float)
    # (a) profiles
    ax = axes[0]
    cases = [("constellation_iridium_calib", "Iridium-80", ADM_STYLES[0], ADM_COLORS[0]),
             ("synthetic_star", "star $K_{1,11}$", ADM_STYLES[1], ADM_COLORS[1]),
             ("synthetic_cycle", "cycle $C_{12}$", ADM_STYLES[2], ADM_COLORS[2]),
             ("synthetic_ba", "BA-16", ADM_STYLES[3], ADM_COLORS[3])]
    for name, label, ls, col in cases:
        d = _load(name)
        n = d["edges"].size and int(round(d["rho"].size - 1)) or 0
        prof = d["rho"].astype(float)
        qq = np.arange(prof.size) / (prof.size - 1)
        ax.plot(qq, prof, ls=ls, color=col, label=label, drawstyle="default")
    ax.plot([0, 1], [1, 0], ls=(0, (1, 2)), color="0.45", lw=1.0,
            label="chord bound $1-q$")
    ax.set_xlabel("deleted fraction $q$")
    ax.set_ylabel("retention $\\rho(q)$")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.02, 1.04)
    ax.legend(loc="upper right", frameon=False, handlelength=2.2)
    grid(ax)
    panel(ax, "a")
    # (b) redundancy shift
    ax = axes[1]
    for i, lam in enumerate((0.0, 0.1, 0.2, 0.35)):
        shifted = metrics.rho_shifted_values(rho_ir, q_ir, lam)
        ax.plot(q_ir, shifted, color=ADM_COLORS[i], ls=ADM_STYLES[i],
                label=f"$\\lambda={lam:.2f}$")
    ax.set_xlabel("deleted fraction $q$")
    ax.set_ylabel("$(R_\\lambda\\rho)(q)$")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.02, 1.04)
    ax.legend(loc="upper right", frameon=False)
    grid(ax)
    panel(ax, "b")
    # (c) spectral scores vs redundancy
    ax = axes[2]
    rgrid = _load("constellation_iridium_calib")["redundancy_grid"].astype(float)
    curves = _load("constellation_iridium_calib")["curves"]
    for i, spec in enumerate(metrics.SPECTRUM_NAMES):
        if spec in metrics.ADMISSIBLE:
            j = metrics.ADMISSIBLE.index(spec)
            ax.plot(rgrid, curves[metrics.SPECTRUM_NAMES.index(spec)],
                    color=ADM_COLORS[j], ls=ADM_STYLES[j],
                    label=metrics.SPECTRA[spec]["short"] + " (admissible)")
        else:
            j = metrics.INADMISSIBLE.index(spec)
            ax.plot(rgrid, curves[metrics.SPECTRUM_NAMES.index(spec)],
                    color=INC_COLORS[j], ls="--", lw=0.9,
                    label=metrics.SPECTRA[spec]["short"] + " (inadmissible)")
    ax.set_xlabel("standby redundancy $r$")
    ax.set_ylabel("$\\varepsilon_\\varphi(R_r\\rho)$")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False,
              handlelength=2.0, borderaxespad=0.0)
    grid(ax)
    panel(ax, "c")

    save(fig, "F1_profile_geometry")


# ------------------------------------------------------------------- F2
def figure_F2():
    """The three measure shapes, and the bottom-end star family."""
    fig, axes = plt.subplots(1, 2, figsize=(W_DOUBLE, H_ROW))
    data = np.load(config.DATA_DIR / "t2_measure_curves.npz")
    lam = data["lam"].astype(float)
    ax = axes[0]
    prof_key = "convex_additive"
    order = [("density_decreasing", "density $2(1-q)\\,dq$", "-", ADM_COLORS[0]),
             ("origin_atom_mix", "$0.3\\,\\delta_0+0.7\\,2(1-q)dq$", "--",
              ADM_COLORS[1]),
             ("interior_atom", "$\\delta_{0.5}$", "-.", INC_COLORS[1]),
             ("cantor_singular", "Cantor measure", ":", INC_COLORS[0]),
             ("density_increasing", "density $2q\\,dq$", (0, (5, 1)), INC_COLORS[2])]
    for key, label, ls, col in order:
        vals = data[f"{prof_key}|{key}"].astype(float)
        ax.plot(lam, vals, ls=ls, color=col, label=label)
    ax.set_xlabel("redundancy $\\lambda$")
    ax.set_ylabel("$\\varepsilon_\\mu(R_\\lambda\\rho)$")
    ax.legend(loc="lower right", frameon=False, handlelength=2.4)
    ax.set_xlim(0, 1)
    grid(ax)
    panel(ax, "a")
    # (b) star family convergence to the atom mass
    star = np.load(config.DATA_DIR / "t2_star_bottom.npz")
    Ns = star["N"].astype(float)
    ax = axes[1]
    for i, c in enumerate(("0.0", "0.2", "0.5", "0.8")):
        vals = star[c].astype(float)
        ax.semilogx(Ns, vals, marker=ADM_MARKERS[i], color=ADM_COLORS[i],
                    ls=ADM_STYLES[i], label=f"$c={c}$")
        ax.axhline(float(c), color=ADM_COLORS[i], ls=":", lw=0.7, alpha=0.8)
    ax.set_xlabel("star nodes $N$")
    ax.set_ylabel("$\\varepsilon_\\mu$ of $K_{1,N-1}$")
    ax.set_ylim(-0.03, 1.0)
    ax.legend(loc="center right", frameon=False)
    grid(ax)
    panel(ax, "b")
    fig.tight_layout(w_pad=1.4)
    save(fig, "F2_measures")


# ------------------------------------------------------------------- F3
def figure_F3():
    """Curvature criterion: predicted vs measured sign, and classification."""
    fig = plt.figure(figsize=(W_DOUBLE, H_ROW))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.35, 1.0], wspace=0.42)
    rows = utils.read_csv(config.CSV_DIR / "t4_curvature_points.csv")
    pred = np.array([float(r["predicted_eps2"]) for r in rows])
    meas = np.array([float(r["measured_eps2"]) for r in rows])
    clean = np.array([int(r["away_from_kink"]) for r in rows], dtype=bool)
    spec = np.array([r["spectrum"] for r in rows])
    is_adm = np.isin(spec, list(metrics.ADMISSIBLE))
    ax = fig.add_subplot(gs[0, 0])
    ax.scatter(pred[clean & is_adm], meas[clean & is_adm], s=2.0,
               color=ADM_COLORS[0], alpha=0.45, linewidths=0, label="admissible")
    ax.scatter(pred[clean & ~is_adm], meas[clean & ~is_adm], s=2.0,
               color=INC_COLORS[0], alpha=0.45, linewidths=0, label="inadmissible")
    lim = np.array([-3.0, 0.6])
    ax.plot(lim, lim, ls="--", color="0.4", lw=0.8)
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_xlabel("criterion $\\varepsilon''_{\\rm pred}(\\lambda)$")
    ax.set_ylabel("measured $\\varepsilon''(\\lambda)$")
    ax.legend(loc="upper left", frameon=False, markerscale=2.5)
    grid(ax)
    panel(ax, "a")
    # (b) classification grid, CALIB regime
    cls_rows = utils.read_csv(config.CSV_DIR / "spectra_classification.csv")
    names = list(config.CONSTELLATIONS)
    class_code = {"concave": 0, "linear": 1, "convex": 2, "non-monotone": 3,
                  "short": 4}
    mat = np.full((len(names), len(metrics.SPECTRUM_NAMES)), np.nan)
    for r in cls_rows:
        if r["regime"] != "calib":
            continue
        i = names.index(r["constellation"])
        j = metrics.SPECTRUM_NAMES.index(r["spectrum"])
        mat[i, j] = class_code[r["redundancy_curve_class"]]
    ax = fig.add_subplot(gs[0, 1])
    cmap = matplotlib.colors.ListedColormap(["#3d5a80", "#9ecae1", "#b2182b",
                                             "#f4a582", "0.8"])
    ax.imshow(mat, aspect="auto", cmap=cmap, vmin=-0.5, vmax=4.5,
              interpolation="nearest")
    ax.set_xticks(range(len(metrics.SPECTRUM_NAMES)))
    ax.set_xticklabels([metrics.SPECTRA[k]["short"] for k in metrics.SPECTRUM_NAMES],
                       rotation=40, ha="right")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=5.6)
    ax.axvline(len(metrics.ADMISSIBLE) - 0.5, color="k", lw=0.8)
    for side, x in (("admissible", len(metrics.ADMISSIBLE) / 2 - 0.5),
                    ("inadmissible", len(metrics.ADMISSIBLE)
                     + len(metrics.INADMISSIBLE) / 2 - 0.5)):
        ax.text(x, -0.9, side, ha="center", va="bottom", fontsize=6.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(metrics.SPECTRUM_NAMES), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(names), 1), minor=True)
    ax.grid(which="minor", color="w", lw=1.2)
    ax.tick_params(which="minor", length=0)
    panel(ax, "b")
    # (c) one example: predicted line vs measured markers
    ax = fig.add_subplot(gs[0, 2])
    ir = [r for r in rows if r["constellation"] == "iridium" and r["regime"] == "calib"]
    for spec, col, ls, mk in (("uniform", ADM_COLORS[0], "-", "o"),
                              ("linear_inc", INC_COLORS[0], "--", "s")):
        sel = [r for r in ir if r["spectrum"] == spec]
        lam = np.array([float(r["lambda"]) for r in sel])
        p = np.array([float(r["predicted_eps2"]) for r in sel])
        m = np.array([float(r["measured_eps2"]) for r in sel])
        cl = np.array([int(r["away_from_kink"]) for r in sel], dtype=bool)
        ax.plot(lam, p, ls=ls, color=col, lw=0.9)
        ax.plot(lam[cl], m[cl], ls="none", marker=mk, ms=2.2, color=col,
                label=spec.replace("_", " "))
    ax.set_xlabel("redundancy $\\lambda$")
    ax.set_ylabel("$\\varepsilon''(\\lambda)$")
    ax.legend(loc="lower left", frameon=False)
    grid(ax)
    panel(ax, "c")
    save(fig, "F3_criterion")


# ------------------------------------------------------------------- F7
def figure_F7():
    """96-epoch orbital scan: score spread, class invariance, shell scan."""
    rows = utils.read_csv(config.CSV_DIR / "time_epochs.csv")
    fig, axes = plt.subplots(2, 2, figsize=(W_DOUBLE, 2.05 * H_ROW))
    # (a) iridium24 trajectories
    for ax, setname, title in ((axes[0, 0], "iridium24", "iridium24, 4200 km"),
                               (axes[0, 1], "iridium80", "iridium80, 4200 km")):
        sel = [r for r in rows if r["set"] == setname and r["threshold"] == "nominal"]
        ep = np.array([int(r["epoch"]) for r in sel])
        for i, spec in enumerate(metrics.ADMISSIBLE):
            vals = np.array([float(r[f"eps_{spec}"]) for r in sel])
            ax.plot(ep, vals, color=ADM_COLORS[i], ls=ADM_STYLES[i], lw=0.9,
                    label=metrics.SPECTRA[spec]["short"] + "-")
        for i, spec in enumerate(metrics.INADMISSIBLE):
            vals = np.array([float(r[f"eps_{spec}"]) for r in sel])
            ax.plot(ep, vals, color=INC_COLORS[i], ls="--", lw=0.7)
        ax.set_xlabel("orbital epoch index")
        ax.set_ylabel("$\\varepsilon_\\varphi$")
        ax.set_xlim(0, ep.max())
        ax.legend(loc="center right", frameon=False, ncol=2, handlelength=1.6)
        grid(ax)
        panel(ax, "a" if setname == "iridium24" else "b")
    # (c) spread per spectrum across all four configurations
    stab = utils.read_csv(config.CSV_DIR / "time_stability.csv")
    ax = axes[1, 0]
    width = 0.2
    groups = ["iridium24", "iridium80", "starlink1584"]
    for gi, setname in enumerate(groups):
        for i, spec in enumerate(metrics.SPECTRUM_NAMES):
            sel = [s for s in stab if s["set"] == setname and s["spectrum"] == spec]
            if not sel:
                continue
            rel = max(float(s["eps_rel_spread"]) for s in sel)
            adm = spec in metrics.ADMISSIBLE
            ax.bar(i + (gi - 1) * width, 100.0 * rel, width=width,
                   color=ADM_COLORS[gi] if adm else "0.75",
                   edgecolor="0.3", lw=0.4,
                   hatch="" if adm else "///")
    ax.set_xticks(range(len(metrics.SPECTRUM_NAMES)))
    ax.set_xticklabels([metrics.SPECTRA[k]["short"] for k in metrics.SPECTRUM_NAMES],
                       rotation=40, ha="right")
    ax.set_ylabel("relative spread (%)")
    ax.set_xlabel("")
    grid(ax)
    panel(ax, "c")
    # (d) 1584 shell 12 epochs
    ax = axes[1, 1]
    sel = [r for r in rows if r["set"] == "starlink1584"]
    ep = np.array([int(r["epoch"]) for r in sel])
    for i, spec in enumerate(metrics.ADMISSIBLE[:2]):
        vals = np.array([float(r[f"eps_{spec}"]) for r in sel])
        ax.plot(ep, vals, marker=ADM_MARKERS[i], color=ADM_COLORS[i],
                ls=ADM_STYLES[i], label=metrics.SPECTRA[spec]["short"] + "-")
        ax.fill_between(ep, vals.min(), vals.max(), color=ADM_COLORS[i], alpha=0.12,
                        linewidth=0)
    ax.set_xlabel("orbital epoch index")
    ax.set_ylabel("$\\varepsilon_\\varphi$ (1584-node shell)")
    ax.set_xlim(0, ep.max())
    ax.legend(loc="center right", frameon=False)
    grid(ax)
    panel(ax, "d")
    fig.tight_layout(w_pad=1.6, h_pad=1.2)
    save(fig, "F7_time")


# ---------------------------------------------- manuscript-named deliverables
def _star_profile(n):
    rho = np.full(n + 1, 1.0 / n)
    rho[0] = 1.0
    rho[-1] = 0.0
    return rho


def figure_spectra_deliverable():
    """fig:spectra -- profiles, chord, R_lam shift, A4 measure shapes, star family."""
    fig, axes = plt.subplots(2, 2, figsize=(W_DOUBLE, 4.4))
    # (a) real Iridium-24 profile, its exact profile, the chord, the star
    ax = axes[0, 0]
    ir = _load("iridium24")
    rho = ir["rho"].astype(float)
    q = np.arange(rho.size) / (rho.size - 1)
    ax.plot(q, rho, color=ADM_COLORS[0], ls="-", lw=1.2,
            label="Iridium-24, adaptive")
    pex = ir["profile_exact_abs"].astype(float)
    if pex.size:
        ax.plot(q, pex / pex[0], color=ADM_COLORS[1], ls="--", lw=1.0,
                label="Iridium-24, exact")
    ax.plot([0, 1], [1, 0], ls=(0, (1, 2)), color="0.45", lw=1.0,
            label="chord $1-q$")
    star = _star_profile(12)
    ax.plot(np.arange(star.size) / 12.0, star, color=ADM_COLORS[2], ls="-.",
            lw=1.1, label="star $K_{1,11}$")
    ax.set_xlabel("deleted fraction $q$")
    ax.set_ylabel("retention $\\rho(q)$")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.02, 1.04)
    ax.legend(loc="upper right", frameon=False, handlelength=2.0)
    grid(ax)
    panel(ax, "a")
    # (b) standby-redundancy shift
    ax = axes[0, 1]
    for i, lam in enumerate((0.0, 0.1, 0.2, 0.35)):
        ax.plot(q, metrics.rho_shifted_values(rho, q, lam), color=ADM_COLORS[i],
                ls=ADM_STYLES[i], label=f"$\\lambda={lam:.2f}$")
    ax.set_xlabel("deleted fraction $q$")
    ax.set_ylabel("$(R_\\lambda\\rho)(q)$")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.02, 1.04)
    ax.legend(loc="upper right", frameon=False)
    grid(ax)
    panel(ax, "b")
    # (c) A4 at the level of the measure
    ax = axes[1, 0]
    data = np.load(config.DATA_DIR / "t2_measure_curves.npz")
    lam = data["lam"].astype(float)
    order = [("density_decreasing", "density $2(1-q)dq$", "-", ADM_COLORS[0]),
             ("origin_atom_mix", "$0.3\\delta_0+0.7\\,2(1-q)dq$", "--",
              ADM_COLORS[1]),
             ("interior_atom", "$\\delta_{0.5}$", "-.", INC_COLORS[1]),
             ("cantor_singular", "Cantor measure", ":", INC_COLORS[0])]
    for key, label, ls, col in order:
        vals = data[f"convex_additive|{key}"].astype(float)
        ax.plot(lam, vals, ls=ls, color=col, label=label)
    ax.set_xlabel("redundancy $\\lambda$")
    ax.set_ylabel("$\\varepsilon_\\mu(R_\\lambda\\rho)$")
    ax.set_xlim(0, 1)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.12), frameon=False,
              handlelength=2.4)
    grid(ax)
    panel(ax, "c")
    # (d) bottom-end star family
    ax = axes[1, 1]
    star = np.load(config.DATA_DIR / "t2_star_bottom.npz")
    Ns = star["N"].astype(float)
    for i, c in enumerate(("0.0", "0.2", "0.5", "0.8")):
        vals = star[c].astype(float)
        ax.semilogx(Ns, vals, marker=ADM_MARKERS[i], color=ADM_COLORS[i],
                    ls=ADM_STYLES[i], label=f"$c={c}$")
        ax.axhline(float(c), color=ADM_COLORS[i], ls=":", lw=0.7, alpha=0.8)
    ax.set_xlabel("star nodes $N$")
    ax.set_ylabel("$\\varepsilon_\\mu$ of $K_{1,N-1}$")
    ax.set_ylim(-0.03, 1.0)
    ax.legend(loc="center right", frameon=False)
    grid(ax)
    panel(ax, "d")
    fig.tight_layout(w_pad=1.4, h_pad=1.2)
    save(fig, "fig_spectra")


def _class_grid(ax, rows, spectra, setname, threshold, label):
    codes = {"concave": 0, "linear": 1, "convex": 2, "non-monotone": 3}
    colors = ["#3d5a80", "#9ecae1", "#b2182b", "#f4a582"]
    sel0 = [r for r in rows if r["set"] == setname and r["threshold"] == threshold]
    n_epoch = max(int(r["epoch"]) for r in sel0) + 1
    mat = np.zeros((len(spectra), n_epoch))
    for i, spec in enumerate(spectra):
        sel = [r for r in sel0]
        sel.sort(key=lambda r: int(r["epoch"]))
        for j, r in enumerate(sel):
            mat[i, j] = codes.get(r[f"cls_{spec}"], -1)
    ax.imshow(mat, aspect="auto", cmap=matplotlib.colors.ListedColormap(colors),
              vmin=-0.5, vmax=3.5, interpolation="nearest")
    ax.set_yticks(range(len(spectra)))
    ax.set_yticklabels([metrics.SPECTRA[s]["short"] for s in spectra], fontsize=6.5)
    ax.set_xlabel("orbital epoch index")
    ax.set_xticks([0, (n_epoch - 1) // 3, 2 * (n_epoch - 1) // 3, n_epoch - 1])
    ax.set_title("")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    panel(ax, label)


def figure_time_deliverable():
    """fig:time -- 96-epoch epsilon_uniform trajectories and class invariance."""
    rows = utils.read_csv(config.CSV_DIR / "time_epochs.csv")
    fig, axes = plt.subplots(2, 2, figsize=(W_DOUBLE, 4.2))
    for ax, setname, letter in ((axes[0, 0], "iridium24", "a"),
                                (axes[0, 1], "iridium80", "b")):
        for i, (thr, ls, mk) in enumerate((("nominal", "-", "o"),
                                           ("calib", "--", "s"))):
            sel = [r for r in rows if r["set"] == setname and r["threshold"] == thr]
            sel.sort(key=lambda r: int(r["epoch"]))
            ep = np.array([int(r["epoch"]) for r in sel])
            vals = np.array([float(r["eps_uniform"]) for r in sel])
            cls = [r["cls_uniform"] for r in sel]
            ax.plot(ep, vals, color=ADM_COLORS[i], ls=ls, lw=0.9,
                    label=f"{thr}, mean {vals.mean():.3f}")
            conc = np.array([c == "concave" for c in cls])
            ax.scatter(ep[conc], vals[conc], s=4, color=ADM_COLORS[i],
                       marker=mk, linewidths=0, alpha=0.7)
        ax.set_xlabel("orbital epoch index")
        ax.set_ylabel("$\\varepsilon_{\\rm unif}$")
        ax.set_xlim(0, 95)
        ax.legend(loc="center right", frameon=False)
        grid(ax)
        panel(ax, letter)
    _class_grid(axes[1, 0], rows, metrics.SPECTRUM_NAMES, "iridium24", "nominal", "c")
    _class_grid(axes[1, 1], rows, metrics.SPECTRUM_NAMES, "starlink1584", "nominal", "d")
    fig.tight_layout(w_pad=1.5, h_pad=1.1)
    save(fig, "fig_time")


def main():
    style()
    utils.ensure_dirs(config.FIG_DIR)
    if not (config.DATA_DIR / "graphs").exists():
        print("no data; run: python run_core.py --stages data,theory,time")
        return 1
    print("figures:")
    figure_F1()
    figure_F2()
    figure_F3()
    figure_F7()
    figure_spectra_deliverable()
    figure_time_deliverable()
    print("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
