# 【已停用·已并入 plot_fig_robust.py（图幅精简，见一致性审查 2026-08-10）】
# -*- coding: utf-8 -*-
"""Fig. 12 多 epoch 时变验证图（数据驱动，读取 p11_multi_epoch.csv）"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_common import C, FIG, W_FULL, style, export, check_fig, DATADIR

style(scale=1.0)
rows = list(csv.DictReader(open(os.path.join(DATADIR, 'p11_multi_epoch.csv'), encoding='utf-8')))
minutes = [int(r['minute']) for r in rows]
Es = [int(r['E']) for r in rows]
adm_ok = [all(r[k] in ('concave', 'linear') for k in
               ['decr_linear', 'decr_uniform', 'decr_convex', 'decr_concave']) for r in rows]
inc_ok = [any(r[k] not in ('concave', 'linear') for k in
               ['incr_linear', 'incr_convex', 'incr_exp']) for r in rows]

fig, (a1, a2) = plt.subplots(1, 2, figsize=(W_FULL * FIG.CM, 5.4 * FIG.CM))

# (a) ISL 边数随 epoch 演化
a1.plot(minutes, Es, 'o-', color=C.ADM, lw=1.5, ms=4)
a1.set_xlabel('Time (min from research epoch)')
a1.set_ylabel('ISL edge count')
a1.set_xlim(0, 55)
a1.set_xticks([0, 15, 30, 45, 55])
a1.grid(True, ls=':', color=C.GRID, alpha=0.55, lw=0.7)
a1.text(0.03, 0.95, '(a)', transform=a1.transAxes, fontsize=10, fontweight='bold', va='top')
a1.text(0.55, 0.12, f'range {min(Es)}–{max(Es)} (time-varying)', transform=a1.transAxes,
        fontsize=6.8, style='italic', color=C.REF)

# (b) 分类保持率
x = np.arange(len(minutes))
w = 0.35
a2.bar(x - w/2, [int(v) for v in adm_ok], w, color=C.ADM, label='Admissible 4/4 concave',
       edgecolor='white', lw=0.5)
a2.bar(x + w/2, [int(v) for v in inc_ok], w, color=C.INC, label='Increasing 3/3 anomalous',
       edgecolor='white', lw=0.5)
a2.set_xticks(x)
a2.set_xticklabels([str(m) for m in minutes], fontsize=6.5)
a2.set_xlabel('Epoch (min)')
a2.set_ylabel('Pass (1) / Fail (0)')
a2.set_ylim(0, 1.35)
a2.set_yticks([0, 1])
a2.legend(loc='upper right', frameon=False, fontsize=6.6)
a2.grid(True, ls=':', color=C.GRID, alpha=0.55, lw=0.7, axis='y')
a2.text(0.03, 0.95, '(b)', transform=a2.transAxes, fontsize=10, fontweight='bold', va='top')
a2.text(0.5, -0.28, f'{sum(adm_ok)}/12 admissible all-concave, {sum(inc_ok)}/12 increasing all-anomalous',
        transform=a2.transAxes, fontsize=6.6, ha='center', color='#555')

fig.suptitle('Temporal robustness: Iridium over 12 epochs (60 min, research-epoch based)', fontsize=8.5, y=1.02)
fig.tight_layout()
png, pdf = export(fig, '12_multiepoch', W_FULL)
ok, msgs = check_fig(png, pdf)
print('Fig. 12 saved:', msgs)
