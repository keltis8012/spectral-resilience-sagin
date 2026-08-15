# -*- coding: utf-8 -*-
"""Fig. S4 baseline 对比图（v2）：Zhou/Guo/Xiao vs 谱弹性散点
数据：f2_baseline_compare.csv + Spearman 重算
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_common import (C, FIG, W_FULL, style, export, check_fig, DATADIR,
                         panel_label, grid_on)

style()
rows = list(csv.DictReader(open(os.path.join(DATADIR, 'f2_baseline_compare.csv'), encoding='utf-8')))
eps = [float(r['spectral_eps']) for r in rows]
zhou = [float(r['zhou_entropy']) for r in rows]
guo = [float(r['guo_betweenness']) for r in rows]
xiao = [float(r['xiao_score']) for r in rows]

fig, axs = plt.subplots(1, 3, figsize=(W_FULL * FIG.CM, 5.2 * FIG.CM))
datasets = [('Zhou entropy', zhou, C.TIE, 'a'),
            ('Guo betweenness', guo, C.ADM, 'b'),
            ('Xiao phase score', xiao, C.ORANGE, 'c')]
for ax, (lab, vals, col, lbl) in zip(axs, datasets):
    ax.scatter(vals, eps, s=16, color=col, alpha=0.75, edgecolor='none')
    rho, p = spearmanr(eps, vals)
    sig = 'sig.' if p < 0.05 else 'n.s.'
    ax.set_xlabel(lab, fontsize=9)
    if lbl == 'a':
        ax.set_ylabel(r'$\varepsilon_{\varphi=1}$')
    ax.text(0.03, 0.95, f'$\\rho={rho:.2f}$ ({sig}, $p={p:.1e}$)',
            transform=ax.transAxes, fontsize=8, va='top', color='#333')
    grid_on(ax)
    panel_label(ax, lbl, color=col)

fig.tight_layout()
png, pdf = export(fig, 'S4_baseline_compare', W_FULL)
ok, msgs = check_fig(png, pdf)
print('Fig. S4 (baseline) saved:', msgs)
