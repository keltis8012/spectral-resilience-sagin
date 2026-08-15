# 【已停用·已并入 plot_fig_cases.py（图幅精简）】
# -*- coding: utf-8 -*-
"""Fig. 15 真实故障案例图（P1-3）"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_common import C, FIG, W_FULL, style, export, check_fig, DATADIR

style(scale=1.0)
rows = []
with open(os.path.join(DATADIR, 'p13_real_scenarios.csv'), encoding='utf-8') as f:
    for r in csv.DictReader(f):
        rows.append(r)
scen = {}
for r in rows:
    scen.setdefault(r['scenario'], []).append((float(r['q']), float(r['retention'])))

fig, (a1, a2) = plt.subplots(1, 2, figsize=(W_FULL * FIG.CM, 5.6 * FIG.CM))

styles = [('worst', 'Worst-case (axiom core)', C.ADM, '-'),
          ('hub', 'Hub-targeted attack (military)', C.WARN, '--'),
          ('debris', 'Debris cloud (Iridium-33 type)', C.AUX2, '-.'),
          ('random', 'Random failure', C.AUX1, ':')]
for name, lab, col, ls in styles:
    qs = [x[0] for x in scen[name]]
    vals = [x[1] for x in scen[name]]
    a1.plot(qs, vals, ls, color=col, lw=1.5, label=lab)
a1.set_xlabel('Removal fraction $q$')
a1.set_ylabel(r'Performance retention $\rho(q)$')
a1.set_xlim(0, 1)
a1.set_ylim(0, 1.05)
a1.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
a1.grid(True, ls=':', color=C.GRID, alpha=0.55, lw=0.7)
a1.legend(loc='lower left', frameon=False, fontsize=6.6)
a1.text(0.03, 0.95, '(a)', transform=a1.transAxes, fontsize=10, fontweight='bold', va='top')
a1.text(0.03, 0.78, 'Worst-case is the\nsafety envelope', transform=a1.transAxes,
        fontsize=7, style='italic', color=C.ADM)

eps = {'worst': 0.1771, 'hub': 0.2361, 'debris': 0.3542, 'random': 0.3600}
names = ['Worst-case', 'Hub attack', 'Debris cloud', 'Random']
vals = [eps['worst'], eps['hub'], eps['debris'], eps['random']]
cols = [C.ADM, C.WARN, C.AUX2, C.AUX1]
a2.bar(names, vals, color=cols, width=0.6, edgecolor='white', lw=0.5)
a2.set_ylabel(r'Spectral resilience $\varepsilon$ (uniform)')
a2.set_ylim(0, 0.45)
a2.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
for i, v in enumerate(vals):
    a2.text(i, v + 0.008, f'{v:.3f}', ha='center', fontsize=7.5, va='bottom')
a2.annotate('+103% overestimate\nif random-only', xy=(3, 0.360), xytext=(1.7, 0.40),
            fontsize=6.6, arrowprops=dict(arrowstyle='->', lw=0.8), color=C.REF)
a2.text(0.03, 0.95, '(b)', transform=a2.transAxes, fontsize=10, fontweight='bold', va='top')
a2.grid(True, ls=':', color=C.GRID, alpha=0.55, lw=0.7, axis='y')

fig.suptitle('Real threat scenarios on Iridium (2009 Iridium-33 debris / military targeting)',
             fontsize=8.5, y=1.04)
fig.tight_layout()
png, pdf = export(fig, '15_real_cases', W_FULL)
ok, msgs = check_fig(png, pdf)
print('Fig. 15 saved:', msgs)
