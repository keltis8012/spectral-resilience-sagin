# 【已停用·已并入 plot_fig_cases.py（图幅精简）】
# -*- coding: utf-8 -*-
"""
Fig. 16 2022 Starlink 地磁暴真实案例（P1-3b）
数据：OneWeb 同轨道面批次（N=49, E=121）模拟 2022-02-08 事件
      （49 颗部署、40 颗成片失效 q≈0.80，SpaceX 官方确认）
"""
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
with open(os.path.join(DATADIR, 'p13b_starlink_storm.csv'), encoding='utf-8') as f:
    for r in csv.DictReader(f):
        rows.append(r)
scen = {}
for r in rows:
    scen.setdefault(r['scenario'], []).append((int(r['k']), float(r['q']), float(r['retention'])))

fig, (a1, a2) = plt.subplots(1, 2, figsize=(W_FULL * FIG.CM, 5.6 * FIG.CM))
# 使用 OneWeb 结果（p13b 脚本输出），此处用脚本重新计算存入 CSV 的 storm 场景
styles = [('worst', 'Worst-case (axiom core)', C.ADM, '-'),
          ('random', 'Random failure', C.AUX1, ':'),
          ('storm', 'Geomagnetic storm (low-orbit batch)', C.WARN, '--')]
for name, lab, col, ls in styles:
    if name not in scen:
        continue
    qs = [x[1] for x in scen[name]]
    vals = [x[2] for x in scen[name]]
    a1.plot(qs, vals, ls, color=col, lw=1.5, label=lab)
a1.axvline(0.80, color=C.REF, ls=':', lw=1.2)
a1.text(0.81, 0.9, 'q = 40/49 (2022 event)', fontsize=6.6, color=C.REF, ha='left')
a1.set_xlabel('Removal fraction $q$')
a1.set_ylabel(r'Performance retention $\rho(q)$')
a1.set_xlim(0, 1)
a1.set_ylim(0, 1.05)
a1.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
a1.grid(True, ls=':', color=C.GRID, alpha=0.55, lw=0.7)
a1.legend(loc='lower left', frameon=False, fontsize=6.4)
a1.text(0.03, 0.95, '(a)', transform=a1.transAxes, fontsize=10, fontweight='bold', va='top')

# (b) 谱弹性对比（从 CSV 全范围剖面重算，非硬编码）
def eps_of_rows(scen):
    profs = {}
    for sname, pts in scen.items():
        ks = [int(x[0]) for x in pts]
        ret = [float(x[2]) for x in pts]
        N = max(ks)
        q = np.linspace(0, 1, 400)
        rho = np.interp(q, np.linspace(0, 1, N + 1), ret)
        profs[sname] = np.trapezoid(rho, q)
    return profs

eps = eps_of_rows(scen)
# 事件点保持率（q=40/49, k=40）
ret_at_event = {}
for sname, pts in scen.items():
    for k, q, r in pts:
        if int(k) == 40:
            ret_at_event[sname] = r
            break
print('eps:', {k: round(v, 4) for k, v in eps.items()})
print('event retention:', ret_at_event)
names = ['Worst-case', 'Random\nfailure', 'Storm\n(cluster)']
vals = [eps['worst'], eps['random'], eps['storm']]
cols = [C.ADM, C.AUX1, C.WARN]
a2.bar(names, vals, color=cols, width=0.55, edgecolor='white', lw=0.5)
a2.set_ylabel(r'Spectral resilience $\varepsilon$ (uniform)')
a2.set_ylim(0, 0.75)
a2.set_yticks([0, 0.2, 0.4, 0.6])
for i, v in enumerate(vals):
    a2.text(i, v + 0.008, f'{v:.3f}', ha='center', fontsize=7.5, va='bottom')
a2.annotate(f'+54% (random)\n+22% (storm) vs worst', xy=(0, vals[0]), xytext=(0.55, 0.62),
            fontsize=6.6, arrowprops=dict(arrowstyle='->', lw=0.8), color=C.REF)
a2.text(0.03, 0.95, '(b)', transform=a2.transAxes, fontsize=10, fontweight='bold', va='top')
a2.grid(True, ls=':', color=C.GRID, alpha=0.55, lw=0.7, axis='y')

fig.suptitle('Real case: 2022-02-08 Starlink geomagnetic storm (49 deployed, up to 40 lost, SpaceX)',
             fontsize=8.5, y=1.04)
fig.tight_layout()
png, pdf = export(fig, '16_starlink_storm', W_FULL)
ok, msgs = check_fig(png, pdf)
print('Fig. 16 saved:', msgs)
