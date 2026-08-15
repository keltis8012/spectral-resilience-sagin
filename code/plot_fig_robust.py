# -*- coding: utf-8 -*-
"""Fig. S3 稳健性验证（v2）：(a) ISL 边数演化 (b) 分类保持率 (c) 12-seed 误差带
数据：p11_multi_epoch.csv + p12_seed_stats.csv
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_common import (C, FIG, W_FULL, style, export, check_fig, DATADIR,
                         panel_label, grid_on, legend_inside, ADM_RAMP, INC_RAMP)

style()

rows11 = list(csv.DictReader(open(os.path.join(DATADIR, 'p11_multi_epoch.csv'), encoding='utf-8')))
minutes = [int(r['minute']) for r in rows11]
Es = [int(r['E']) for r in rows11]
adm_ok = [all(r[k] in ('concave', 'linear') for k in
               ['decr_linear', 'decr_uniform', 'decr_convex', 'decr_concave']) for r in rows11]
inc_ok = [any(r[k] not in ('concave', 'linear') for k in
               ['incr_linear', 'incr_convex', 'incr_exp']) for r in rows11]

rows12 = list(csv.DictReader(open(os.path.join(DATADIR, 'p12_seed_stats.csv'), encoding='utf-8')))
stats = {}
for r in rows12:
    stats.setdefault(r['spectrum'], []).append((float(r['r']), float(r['mean']), float(r['std'])))
rs = (0, 0.1, 0.2, 0.3, 0.4)
adm_names = ['decr_linear', 'decr_uniform', 'decr_convex', 'decr_concave']
inc_names = ['incr_linear', 'incr_convex', 'incr_exp']
adm_lab = [r'$2(1{-}q)$', r'$1$', r'$3(1{-}q)^2$', r'$1.5\sqrt{1-q}$']
inc_lab = [r'$2q$', r'$3q^2$', r'$e^{3q}$']

fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(W_FULL * FIG.CM, 5.0 * FIG.CM))

# (a) ISL 边数演化
a1.plot(minutes, Es, 'o-', color=C.ADM, lw=1.2, ms=3.2)
a1.set_xlabel('Time (min from research epoch)')
a1.set_ylabel('ISL edge count')
a1.set_xlim(0, 55)
a1.set_xticks([0, 15, 30, 45, 55])
grid_on(a1)
a1.text(0.5, 0.12, f'range {min(Es)}–{max(Es)} (time-varying)',
        transform=a1.transAxes, fontsize=8, style='italic', color=C.REF, ha='center')
panel_label(a1, 'a', desc='Time-varying topology', color=C.ADM)

# (b) 分类保持率
x = np.arange(len(minutes))
w = 0.35
a2.bar(x - w/2, [int(v) for v in adm_ok], w, color=C.ADM, label='Admissible 4/4 concave',
       edgecolor='white', lw=0.5)
a2.bar(x + w/2, [int(v) for v in inc_ok], w, color=C.INC, label='Increasing 3/3 anomalous',
       edgecolor='white', lw=0.5)
a2.set_xticks(x)
a2.set_xticklabels([str(m) for m in minutes], fontsize=7.5)
a2.set_xlabel('Epoch (min)')
a2.set_ylabel('Pass (1) / Fail (0)')
a2.set_ylim(0, 1.35)
a2.set_yticks([0, 1])
legend_inside(a2, loc='upper right', fs=7)
grid_on(a2, axis='y')
panel_label(a2, 'b', desc='Per-epoch classification (12/12)', color=C.ADM)

# (c) 12-seed 全 7 谱误差带
for nm, lab, col, mk in zip(adm_names, adm_lab, ADM_RAMP, ['o', 's', '^', 'D']):
    pts = sorted(stats[nm])
    ys = [p[1] for p in pts]; stds = [p[2] for p in pts]
    a3.plot(rs, ys, f'{mk}-', color=col, lw=1.1, ms=2.8, label=lab)
    a3.fill_between(rs, np.array(ys) - np.array(stds), np.array(ys) + np.array(stds),
                    color=col, alpha=0.12, lw=0)
for nm, lab, col, mk in zip(inc_names, inc_lab, INC_RAMP, ['o', 's', '^']):
    pts = sorted(stats[nm])
    ys = [p[1] for p in pts]; stds = [p[2] for p in pts]
    a3.plot(rs, ys, f'{mk}--', color=col, lw=1.1, ms=2.8, label=lab)
    a3.fill_between(rs, np.array(ys) - np.array(stds), np.array(ys) + np.array(stds),
                    color=col, alpha=0.10, lw=0)
a3.set_xlabel('Redundancy $r$')
a3.set_ylabel(r'$\varepsilon_\varphi(R_r(G))$ (mean $\pm$ std)')
a3.set_xlim(0, 0.4)
a3.set_xticks([0, 0.1, 0.2, 0.3, 0.4])
grid_on(a3)
a3.legend(loc='upper left', frameon=False, fontsize=6.5, ncol=2)
panel_label(a3, 'c', desc='Seed variability (24 networks)', color=C.ADM)

fig.tight_layout()
png, pdf = export(fig, 'S3_robustness', W_FULL)
ok, msgs = check_fig(png, pdf)
print('Fig. S3 (robustness) saved:', msgs)
