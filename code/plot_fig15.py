# 【已停用·已并入 plot_main_figs.py fig4（图幅精简）】
# -*- coding: utf-8 -*-
"""Fig. 9 A2 权重比扫描图（第二轮评审问题 2）"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_common import C, FIG, W_HALF, style, export, check_fig, DATADIR

style(scale=0.95)
rows = []
with open(os.path.join(DATADIR, 'p2_weight_scan.csv'), encoding='utf-8') as f:
    for r in csv.DictReader(f):
        rows.append(r)
ratios = [float(r['ratio']) for r in rows]
delta = [float(r['delta']) for r in rows]
pct = [float(r['delta_pct']) * 100 for r in rows]

fig, (a1, a2) = plt.subplots(1, 2, figsize=(W_HALF * FIG.CM * 2.0, 6.0 * FIG.CM))
# (a) Δε vs 权重比
a1.plot(ratios, delta, 'o-', color=C.ADM, lw=1.5, ms=4)
a1.set_xscale('log')
a1.set_xlabel('Capability weight ratio $w_{\\mathrm{sat}}/w_{\\mathrm{gnd}}$')
a1.set_ylabel('$|\\Delta\\varepsilon|$ (cross-type swap)')
a1.set_xlim(min(ratios) * 0.8, max(ratios) * 1.2)
a1.grid(True, ls=':', color=C.GRID, alpha=0.55, lw=0.7)
a1.text(0.04, 0.95, '(a)', transform=a1.transAxes, fontsize=10, fontweight='bold', va='top')
a1.text(0.5, 0.15, 'Monotone increase, saturation', transform=a1.transAxes,
        fontsize=7, style='italic', color=C.ADM, ha='center')
# (b) 相对变化 %
a2.plot(ratios, pct, 's--', color=C.INC, lw=1.5, ms=4)
a2.set_xscale('log')
a2.set_xlabel('Capability weight ratio $w_{\\mathrm{sat}}/w_{\\mathrm{gnd}}$')
a2.set_ylabel('Relative change (%)')
a2.set_xlim(min(ratios) * 0.8, max(ratios) * 1.2)
a2.grid(True, ls=':', color=C.GRID, alpha=0.55, lw=0.7)
a2.text(0.04, 0.95, '(b)', transform=a2.transAxes, fontsize=10, fontweight='bold', va='top')
# 标注 10:1 和 100:1
for r, d in [(10, 62.7), (100, 169.9)]:
    a2.annotate(f'{r}:1 -> {d:.0f}%', xy=(r, d), xytext=(r * 1.8, d - 25),
                fontsize=6.6, arrowprops=dict(arrowstyle='->', lw=0.7), color=C.REF)
fig.suptitle('A2 sensitivity vs weight ratio: structural, not an artifact of 100:1',
             fontsize=8.5, y=1.03)
fig.tight_layout()
png, pdf = export(fig, '9_weight_scan', W_HALF * 2.0)
ok, msgs = check_fig(png, pdf)
print('Fig. 9 saved:', msgs)
