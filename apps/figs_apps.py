# -*- coding: utf-8 -*-
"""Draft figures F4, F5, F8 of the RESS-v3 manuscript (application side).

F4  capture ladder + exact-vs-bracket panel (E6)
F5  decision: r*(kappa), saturation lines, implied kappa (E7 part A)
F8  allocation strategies vs budget: purchase rules + node protection (E7 parts A/B)

All numbers are read from 02_experiments/outputs/apps/*.csv; nothing is
hand-entered here.
"""
import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import apps_common as C
import figstyle_apps as F

OUT = C.OUT_DIR
FIG = C.FIG_DIR
COL3 = [F.C.ADM, F.C.INC, F.C.TIE, F.C.PURPLE, F.C.ORANGE, F.C.SKY]
STRAT_COL = {
    'ours_profile_greedy': F.C.ADM,
    'ours_quantile': F.C.ADM,
    'saturation_1pct': F.C.INC,
    'saturation_5pct': F.C.ORANGE,
    'fixed_50': F.C.TIE,
    'fixed_100': F.C.PURPLE,
    'degree': F.C.INC,
    'betweenness': F.C.ORANGE,
    'capability': F.C.TIE,
    'schneider': F.C.PURPLE,
    'efficiency': F.C.SKY,
    'random': F.C.GREY,
    'oracle': F.C.BLACK,
}
STRAT_LABEL = {
    'ours_profile_greedy': 'profile rule (this paper)',
    'ours_quantile': 'ours (quantile rule)',
    'saturation_1pct': 'saturation 1%',
    'saturation_5pct': 'saturation 5%',
    'fixed_50': 'fixed r=0.50',
    'fixed_100': 'fixed r=1.00',
    'degree': 'degree top-k',
    'betweenness': 'betweenness top-k',
    'capability': 'capability top-k',
    'schneider': 'Schneider damage',
    'efficiency': 'efficiency drop',
    'random': 'random',
    'oracle': 'oracle',
}


def fig_f4():
    d = pd.read_csv(os.path.join(OUT, 'e6_panel23.csv'))
    ex = pd.read_csv(os.path.join(OUT, 'e6_exact_vs_bracket.csv'))
    with open(os.path.join(OUT, 'e6_summary.json'), encoding='utf-8') as fh:
        summ = json.load(fh)
    stat = summ['statistics'][0]

    fig, axes = plt.subplots(1, 2, figsize=(F.W_FULL * F.FIG.CM, 7.2 * F.FIG.CM))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.86, bottom=0.175, wspace=0.30)
    ax = axes[0]
    fam_marker = {'star': ('*', 90, F.C.INC), 'cycle': ('s', 34, F.C.TIE),
                  'grid': ('^', 34, F.C.PURPLE), 'scale-free': ('D', 30, F.C.ORANGE),
                  'complete': ('P', 38, F.C.SKY)}
    const = d[d.family == 'constellation']
    ax.scatter(const.rho1Delta, const.capture_lb, s=22, facecolors='none',
               edgecolors=F.C.ADM, linewidths=1.0, marker='o', zorder=3,
               label='constellations (n=%d)' % len(const))
    for fam, (mk, sz, col) in fam_marker.items():
        g = d[d.family == fam]
        if len(g):
            ax.scatter(g.rho1Delta, g.capture_lb, s=sz, color=col, marker=mk,
                       zorder=4, label=fam.replace('scale-free', 'BA40').replace('complete', 'K20'))
    ax.axhline(1.0, ls='--', color=F.C.REF, lw=1.0)
    ax.set_xscale('log')
    ax.set_xlabel(r'theorem constant  $\rho_1\Delta$')
    ax.set_ylabel(r'capture lower bound  $\varepsilon_L/\varepsilon_{\rm greedy}$')
    ax.set_ylim(0, 0.78)
    F.grid_on(ax)
    ax.legend(loc='upper right', frameon=False, fontsize=6.4, handletextpad=0.3,
              labelspacing=0.25, borderaxespad=0.1)
    F.panel_label(ax, 'a', fs=9.0)

    ax2 = axes[1]
    g = ex.groupby('N')
    Ns = np.array(sorted(g.groups.keys()))
    meanL = np.array([g.get_group(n).eps_L.mean() for n in Ns])
    meanE = np.array([g.get_group(n).eps_exact.mean() for n in Ns])
    meanG = np.array([g.get_group(n).eps_greedy.mean() for n in Ns])
    minL = np.array([g.get_group(n).eps_L.min() for n in Ns])
    maxG = np.array([g.get_group(n).eps_greedy.max() for n in Ns])
    ax2.fill_between(Ns, minL, maxG, color=F.C.ADM, alpha=0.10, lw=0,
                     label='feasible band')
    ax2.plot(Ns, meanG, 's-', color=F.INC_RAMP[0], ms=3.6, lw=1.2,
             label=r'feasible $\varepsilon_{\mathrm{greedy}}$')
    ax2.plot(Ns, meanE, 'o-', color=F.C.ADM, ms=3.8, lw=1.3,
             label=r'exact $\varepsilon_{\mathrm{exact}}$')
    ax2.plot(Ns, meanL, '^-', color=F.C.TIE, ms=3.6, lw=1.2,
             label=r'certificate $\int L$')
    ax2.set_xlabel(r'graph size  $N$')
    ax2.set_ylabel(r'integrated score  $\varepsilon$')
    ax2.set_xlim(4.4, 24.8)
    ax2.set_ylim(0.0, 0.72)
    F.grid_on(ax2)
    ax2.legend(loc='upper center', bbox_to_anchor=(0.5, 0.99), ncol=2,
               frameon=False, fontsize=6.1, labelspacing=0.25,
               handlelength=1.1, columnspacing=1.0, borderaxespad=0.0)
    F.panel_label(ax2, 'b', fs=9.0)
    F.export(fig, 'fig_certificate', FIG)


def fig_f5():
    rs = pd.read_csv(os.path.join(OUT, 'e7_rstar.csv'))
    sat = pd.read_csv(os.path.join(OUT, 'e7_saturation.csv'))
    cur = pd.read_csv(os.path.join(OUT, 'e7_decision_curves.csv'))
    designs = sorted(rs.design.unique())
    fig, axes = plt.subplots(1, 2, figsize=(F.W_FULL * F.FIG.CM, 7.2 * F.FIG.CM))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.86, bottom=0.175, wspace=0.30)
    ax = axes[0]
    for i, dg in enumerate(designs):
        g = rs[rs.design == dg].sort_values('kappa')
        ax.plot(g.kappa, g.r_hi, 'o-', color=COL3[i], ms=3.4, lw=1.2,
                label=dg.replace('_', ' '))
        s = sat[sat.design == dg]
        for delta, ls, mk in ((0.01, '--', 'v'), (0.05, ':', '^')):
            row = s[np.isclose(s.delta, delta)].iloc[0]
            ax.axhline(row.r_sat, color=COL3[i], ls=ls, lw=0.8, alpha=0.55, zorder=1)
            ax.plot([row.kappa_imp], [row.r_sat], marker=mk, ms=4.6, color=COL3[i],
                    mec='white', mew=0.5, zorder=5)
    ax.plot([], [], '--', color=F.C.GREY, lw=0.9, label='saturation 1%')
    ax.plot([], [], ':', color=F.C.GREY, lw=0.9, label='saturation 5%')
    ax.plot([], [], 'v', color=F.C.GREY, ms=4.6, label=r'implied $\kappa_{\rm imp}$')
    ax.set_xlabel(r'survival threshold  $\kappa = 1 - p$')
    ax.set_ylabel(r'quantile rule  $r^* = 1 - q_\kappa$')
    ax.set_xlim(0.25, 1.0)
    ax.set_ylim(0, 1.03)
    F.grid_on(ax)
    ax.legend(loc='lower right', frameon=False, fontsize=6.4, ncol=2,
              labelspacing=0.25, handlelength=1.3)
    F.panel_label(ax, 'a', 'quantile rule vs cost-blind saturation', fs=9.0)

    ax2 = axes[1]
    for i, dg in enumerate(designs):
        g = cur[cur.design == dg].sort_values('r')
        ax2.plot(g.r, g.eps, color=COL3[i], lw=1.3, label=dg.replace('_', ' '))
        s = sat[sat.design == dg]
        for delta, mk in ((0.01, 'v'), (0.05, '^')):
            row = s[np.isclose(s.delta, delta)].iloc[0]
            ax2.plot([row.r_sat], [row.eps_sat], marker=mk, color=COL3[i], ms=4.6,
                     mec='white', mew=0.5, zorder=5)
            ax2.axhline(1.0 - delta, color=COL3[i], ls='--' if delta == 0.01 else ':',
                        lw=0.7, alpha=0.45, zorder=1)
    ax2.set_xlabel(r'stand-by fraction  $r$')
    ax2.set_ylabel(r'$\varepsilon_{\varphi\equiv1}(r)$')
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0.15, 1.04)
    F.grid_on(ax2)
    ax2.legend(loc='lower right', frameon=False, fontsize=6.6)
    F.panel_label(ax2, 'b', r'$\varepsilon(r)$ and saturation targets', fs=9.0)
    F.export(fig, 'fig_decision', FIG)


def fig_f8():
    pro = pd.read_csv(os.path.join(OUT, 'e7_protection.csv'))
    fig, axes = plt.subplots(1, 2, figsize=(F.W_FULL * F.FIG.CM, 7.6 * F.FIG.CM))
    fig.subplots_adjust(left=0.105, right=0.99, top=0.85, bottom=0.295, wspace=0.26)
    strategies = [
        ('ours_profile_greedy', 'profile rule (this paper)', F.C.ADM, 'o-'),
        ('degree', 'degree top-k', F.C.INC, 's-'),
        ('betweenness', 'betweenness top-k', F.C.ORANGE, '^--'),
        ('capability', 'capability top-k', F.C.TIE, 'D-'),
        ('schneider', 'Schneider damage', F.C.PURPLE, 'v-.'),
        ('efficiency', 'efficiency drop', F.C.SKY, 'p:'),
        ('random', 'random', F.C.GREY, '.-'),
    ]
    for ax, fam, tag, title in [
            (axes[0], 'constellation', 'a', 'constellations (n=17)'),
            (axes[1], 'SAGIN3', 'b', 'three-layer SAGIN (n=3)')]:
        s = pro[pro.family == fam]
        for name, label, col, sty in strategies:
            g = s[s.strategy == name]
            if not len(g):
                continue
            agg = g.groupby('lambda').eps_uniform.mean()
            ax.plot(agg.index, agg.values, sty, color=col, ms=3.6, lw=1.2, label=label)
        orc = s[s.strategy == 'oracle']
        if len(orc):
            agg = orc.groupby('lambda').eps_uniform.mean()
            ax.plot(agg.index, agg.values, '*', color=F.C.BLACK, ms=10, ls='none',
                    label='oracle / best computable')
        ax.set_xlabel(r'protection budget  $\lambda = |P|/N$')
        ax.set_ylabel(r'protected score  $\varepsilon_P$')
        ax.set_xlim(0.08, 0.32)
        F.grid_on(ax)
        F.panel_label(ax, tag, title, fs=9.0)
    handles, labels = axes[1].get_legend_handles_labels()
    h0, l0 = axes[0].get_legend_handles_labels()
    for h, l in zip(h0, l0):
        if l not in labels:
            handles.append(h)
            labels.append(l)
    fig.legend(handles, labels, loc='lower center', ncol=4, frameon=False,
               fontsize=7.2, handlelength=1.6, columnspacing=1.2,
               bbox_to_anchor=(0.5, 0.005))
    F.export(fig, 'fig_allocation', FIG)


if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if which in ('all', 'f4'):
        print('F4:')
        fig_f4()
    if which in ('all', 'f5'):
        print('F5:')
        fig_f5()
    if which in ('all', 'f8'):
        print('F8:')
        fig_f8()

