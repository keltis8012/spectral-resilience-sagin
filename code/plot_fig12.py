# 【已停用·已并入 plot_fig_robust.py（图幅精简）】
# -*- coding: utf-8 -*-
"""Fig. 13 12-seed 误差带图（数据驱动，读取 p12_seed_stats.csv）"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_common import C, FIG, W_FULL, style, export, check_fig, DATADIR

style(scale=1.0)
rows = list(csv.DictReader(open(os.path.join(DATADIR, 'p12_seed_stats.csv'), encoding='utf-8')))
stats = {}
for r in rows:
    stats.setdefault(r['spectrum'], []).append((float(r['r']), float(r['mean']), float(r['std'])))

rs = (0, 0.1, 0.2, 0.3, 0.4)
adm_names = ['decr_linear', 'decr_uniform', 'decr_convex', 'decr_concave']
inc_names = ['incr_linear', 'incr_convex', 'incr_exp']
adms = [C.ADM, '#B03A2E', '#943126', '#7B241C']
incs = [C.INC, '#1B4F72', '#154360']
adm_lab = [r'$2(1{-}q)$', r'$1$', r'$3(1{-}q)^2$', r'$1.5\sqrt{1-q}$']
inc_lab = [r'$2q$', r'$3q^2$', r'$e^{3q}$']

fig, ax = plt.subplots(figsize=(W_FULL * FIG.CM, 5.4 * FIG.CM))
for nm, lab, col, mk in zip(adm_names, adm_lab, adms, ['o', 's', '^', 'D']):
    pts = sorted(stats[nm])
    ys = [p[1] for p in pts]
    stds = [p[2] for p in pts]
    ax.plot(rs, ys, f'{mk}-', color=col, lw=1.4, ms=3.5, label=lab)
    ax.fill_between(rs, np.array(ys) - np.array(stds), np.array(ys) + np.array(stds),
                    color=col, alpha=0.12, lw=0)
for nm, lab, col, mk in zip(inc_names, inc_lab, incs, ['o', 's', '^']):
    pts = sorted(stats[nm])
    ys = [p[1] for p in pts]
    stds = [p[2] for p in pts]
    ax.plot(rs, ys, f'{mk}--', color=col, lw=1.4, ms=3.5, label=lab)
    ax.fill_between(rs, np.array(ys) - np.array(stds), np.array(ys) + np.array(stds),
                    color=col, alpha=0.10, lw=0)
ax.set_xlabel('Redundancy $r$')
ax.set_ylabel(r'$\varepsilon_\varphi(R_r(G))$ (mean $\pm$ std, 24 networks)')
ax.set_xlim(0, 0.4)
ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4])
ax.grid(True, ls=':', color=C.GRID, alpha=0.55, lw=0.7)
ax.legend(loc='upper left', frameon=False, fontsize=6.0, ncol=2)
ax.text(0.55, 0.18, 'admissible (solid): concave\nincreasing (dashed): anomalous',
        transform=ax.transAxes, fontsize=6.6, style='italic', color=C.REF)

fig.suptitle('Seed-level robustness: 12 ER + 12 SF networks, mean $\\pm$ std of redundancy curves',
             fontsize=8.5, y=1.02)
fig.tight_layout()
png, pdf = export(fig, '13_seed_robust', W_FULL)
ok, msgs = check_fig(png, pdf)
print('Fig. 13 saved:', msgs)
