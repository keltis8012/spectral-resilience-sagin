# -*- coding: utf-8 -*-
"""make_fig_f6.py -- Figure F6 (ordering): Kendall tau heatmap + rank reversal.

(a) Kendall tau-b matrix between the candidate scores and the spectral score
    eps_{phi=1}, over 19 real constellations + 9 synthetic graphs (CALIB protocol).
(b) Rank-reversal instance: the nine synthetic graphs ranked by eps, degree
    entropy, global efficiency and natural connectivity.  The star (40 nodes,
    one hub) is LAST under eps and SECOND under global efficiency and natural
    connectivity -- the reversal a designer would act on.

Inputs : ../outputs/baselines/metric_matrix_calib.csv,
         ../outputs/baselines/tau_matrix_calib.csv
Outputs: ../outputs/baselines/fig_f6_ordering.pdf / .png

Run:  python make_fig_f6.py
"""
import csv
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding='utf-8')
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(os.path.join(HERE, '..', 'outputs', 'baselines'))

FIGSIZE = (7.0, 3.1)
BLUE, ORANGE, RED, GREY, TEAL = '#0072B2', '#D55E00', '#CC0000', '#808080', '#009E73'

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 7.5, 'axes.labelsize': 8.0, 'axes.titlesize': 8.0,
    'xtick.labelsize': 6.8, 'ytick.labelsize': 6.8,
    'axes.linewidth': 0.7, 'figure.dpi': 300, 'savefig.dpi': 300,
})


def load(path):
    with open(path, encoding='utf-8') as fh:
        return list(csv.DictReader(fh))


def main():
    rows = load(os.path.join(OUT, 'metric_matrix_calib.csv'))
    tmat = load(os.path.join(OUT, 'tau_matrix_calib.csv'))
    metrics = list(tmat[0].keys())[1:]
    short = {'eps': r'$\varepsilon$', 'R_profile': r'$R$ (profile)',
             'R_attack': r'$R$ (attack)', 'H_deg': r'$H_{\deg}$',
             'E_glob': r'$E_{\mathrm{glob}}$', 'VI_norm': r'$I_{\mathrm{norm}}$',
             'natconn': r'$\bar\lambda$', 'lambda2': r'$\lambda_2$',
             'zhou': 'Zhou*', 'guo': 'Guo*', 'xiao': 'Xiao*', 'gao': 'Gao*'}
    labels = [short.get(m, m) for m in metrics]
    M = np.array([[float(r[m2]) for m2 in metrics] for r in tmat], dtype=float)

    fig = plt.figure(figsize=FIGSIZE, constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0])

    # ---------------- (a) tau heatmap ----------------
    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(M, cmap='coolwarm', vmin=-1, vmax=1)
    ax.set_xticks(range(len(metrics)))
    ax.set_yticks(range(len(metrics)))
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.set_yticklabels(labels)
    for i in range(len(metrics)):
        for j in range(len(metrics)):
            ax.text(j, i, '%.2f' % M[i, j], ha='center', va='center',
                    fontsize=4.9, color='black' if abs(M[i, j]) < 0.62 else 'white')
    ax.set_title('(a) Kendall $\\tau_b$ between scores (28 graphs)', loc='left')
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=6)
    cb.set_label(r'$\tau_b$', fontsize=7)

    # ---------------- (b) rank reversal ----------------
    ax = fig.add_subplot(gs[0, 1])
    synth = [r for r in rows if r['kind'] == 'synth']
    names = [r['name'] for r in synth]
    show_metrics = ['eps', 'R_profile', 'H_deg', 'E_glob', 'natconn']
    show_labels = [r'$\varepsilon$', r'$R$', r'$H_{\deg}$', r'$E_{\mathrm{glob}}$',
                   r'$\bar\lambda$']
    ranks = {}
    for m in show_metrics:
        vals = np.array([float(r[m]) for r in synth])
        order = np.argsort(-vals)
        rk = np.empty(len(vals), dtype=int)
        rk[order] = np.arange(1, len(vals) + 1)
        ranks[m] = rk
    x = np.arange(len(show_metrics))
    for idx, nm in enumerate(names):
        y = np.array([ranks[m][idx] for m in show_metrics])
        if nm == 'star40':
            ax.plot(x, y, '-o', color=RED, lw=2.2, ms=4.2, zorder=5)
            ax.annotate('star (40 nodes)', xy=(x[-1], y[-1]), xytext=(x[-1] - 0.35, y[-1] + 1.5),
                        fontsize=6.8, color=RED, ha='right')
        elif nm in ('K20', 'K40'):
            ax.plot(x, y, '-o', color=BLUE, lw=1.2, ms=3.0, zorder=4)
            ax.annotate(nm, xy=(x[-1], y[-1]), xytext=(x[-1] + 0.06, y[-1]),
                        fontsize=6.3, color=BLUE, va='center')
        else:
            ax.plot(x, y, '-', color=GREY, lw=0.65, alpha=0.75, zorder=2)
            ax.plot(x, y, 'o', color=GREY, ms=2.0, alpha=0.9, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(show_labels)
    ax.set_ylim(len(names) + 0.6, 0.4)
    ax.set_ylabel('rank among the 9 synthetic graphs (1 = most resilient)')
    ax.set_title('(b) the star: last under $\\varepsilon$, third under efficiency',
                 loc='left')
    ax.grid(True, ls=':', color='#cccccc', lw=0.5, axis='y')
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    fig.savefig(os.path.join(OUT, 'fig_f6_ordering.pdf'))
    fig.savefig(os.path.join(OUT, 'fig_f6_ordering.png'), dpi=300)
    plt.close(fig)
    print('wrote fig_f6_ordering.pdf/.png')
    # console summary of the reversal
    for nm in ('star40', 'K20', 'path40'):
        idx = names.index(nm)
        print('%-8s eps rank %d, E_glob rank %d, H_deg rank %d, natconn rank %d'
              % (nm, ranks['eps'][idx], ranks['E_glob'][idx],
                 ranks['H_deg'][idx], ranks['natconn'][idx]))


if __name__ == '__main__':
    main()
