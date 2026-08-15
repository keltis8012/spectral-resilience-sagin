# -*- coding: utf-8 -*-
"""Fig. 7 真实威胁案例（v2，Wong 配色）：2×2 四面板
(a) Iridium 威胁剖面  (b) Iridium ε 柱状  (c) Starlink 磁暴剖面  (d) Starlink ε 柱状
数据：p13_real_scenarios.csv + p13b_starlink_storm.csv
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_common import (C, FIG, W_FULL, style, export, check_fig, DATADIR,
                         panel_label, legend_inside, grid_on)

style()

def load_profiles(fn, key='scenario', qkey='q', rkey='retention'):
    scen = {}
    for r in csv.DictReader(open(os.path.join(DATADIR, fn), encoding='utf-8')):
        scen.setdefault(r[key], []).append((float(r[qkey]), float(r[rkey])))
    return scen

def eps_of_profiles(scen):
    out = {}
    for sname, pts in scen.items():
        qg = np.linspace(0, 1, 400)
        rho = np.interp(qg, [p[0] for p in sorted(pts)], [p[1] for p in sorted(pts)])
        out[sname] = np.trapezoid(rho, qg)
    return out

fig, ((a1, a2), (a3, a4)) = plt.subplots(2, 2, figsize=(W_FULL * FIG.CM, 8.4 * FIG.CM))

# ---- (a)(b) Iridium ----
scen14 = load_profiles('p13_real_scenarios.csv')
styles = [('worst',  'Worst-case (axiom core)',        C.ADM,    '-',  'o'),
          ('hub',    'Hub-targeted attack (military)', C.ORANGE, '--', 's'),
          ('debris', 'Debris cloud (Iridium-33 type)', C.PURPLE, '-.', '^'),
          ('random', 'Random failure',                 C.TIE,    ':',  'D')]
for name, lab, col, ls, mk in styles:
    if name not in scen14:
        continue
    qs = [x[0] for x in scen14[name]]
    vals = [x[1] for x in scen14[name]]
    a1.plot(qs, vals, ls, marker=mk, color=col, lw=1.2, ms=2.8,
            markevery=0.08, label=lab)
a1.set_xlabel('Removal fraction $q$')
a1.set_ylabel('Retention $\\rho(q)$')
a1.set_xlim(0, 1); a1.set_ylim(0, 1.05)
a1.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
grid_on(a1)
legend_inside(a1, loc='lower left', fs=7.2)
panel_label(a1, 'a', desc='Iridium failure profiles', color=C.ADM)

eps14 = eps_of_profiles(scen14)
names14 = ['Worst', 'Hub', 'Debris', 'Random']
vals14 = [eps14['worst'], eps14['hub'], eps14['debris'], eps14['random']]
cols14 = [C.ADM, C.ORANGE, C.PURPLE, C.TIE]
a2.bar(names14, vals14, color=cols14, width=0.6, edgecolor='white', lw=0.5)
a2.set_ylabel('$\\varepsilon$ (uniform)')
a2.set_ylim(0, 0.45)
a2.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
for i, v in enumerate(vals14):
    a2.text(i, v + 0.008, f'{v:.3f}', ha='center', fontsize=8, va='bottom')
a2.annotate('+103% if\nrandom-only', xy=(3, 0.360), xytext=(1.55, 0.40),
            fontsize=8, arrowprops=dict(arrowstyle='->', lw=0.8), color=C.REF)
grid_on(a2, axis='y')
panel_label(a2, 'b', desc='Iridium: worst-case safety envelope', color=C.ADM)

# ---- (c)(d) Starlink ----
scen16 = load_profiles('p13b_starlink_storm.csv')
styles16 = [('worst',  'Worst-case (axiom core)',        C.ADM,    '-',  'o'),
            ('storm',  'Geomagnetic storm (low-orbit)',  C.ORANGE, '--', 's'),
            ('random', 'Random failure',                 C.TIE,    ':',  'D')]
for name, lab, col, ls, mk in styles16:
    if name not in scen16:
        continue
    qs = [x[0] for x in scen16[name]]
    vals = [x[1] for x in scen16[name]]
    a3.plot(qs, vals, ls, marker=mk, color=col, lw=1.2, ms=2.8,
            markevery=0.08, label=lab)
a3.axvline(40/49, color=C.REF, ls=':', lw=1.1)
a3.text(40/49 + 0.01, 0.92, '$q = 40/49$ (2022 event)', fontsize=8,
        color=C.REF, ha='left')
a3.set_xlabel('Removal fraction $q$')
a3.set_ylabel('Retention $\\rho(q)$')
a3.set_xlim(0, 1); a3.set_ylim(0, 1.05)
a3.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
grid_on(a3)
legend_inside(a3, loc='lower left', fs=7.2)
panel_label(a3, 'c', desc='Starlink geomagnetic-storm profiles', color=C.ADM)

eps16 = eps_of_profiles(scen16)
names16 = ['Worst', 'Storm', 'Random']
vals16 = [eps16['worst'], eps16['storm'], eps16['random']]
cols16 = [C.ADM, C.ORANGE, C.TIE]
a4.bar(names16, vals16, color=cols16, width=0.55, edgecolor='white', lw=0.5)
a4.set_ylabel('$\\varepsilon$ (uniform)')
a4.set_ylim(0, 0.75)
a4.set_yticks([0, 0.2, 0.4, 0.6])
for i, v in enumerate(vals16):
    a4.text(i, v + 0.008, f'{v:.3f}', ha='center', fontsize=8, va='bottom')
a4.annotate('+54% (random)\n+22% (storm)', xy=(0, vals16[0]), xytext=(0.6, 0.62),
            fontsize=8, arrowprops=dict(arrowstyle='->', lw=0.8), color=C.REF)
grid_on(a4, axis='y')
panel_label(a4, 'd', desc='Starlink: safety margins', color=C.ADM)

fig.tight_layout()
png, pdf = export(fig, '7_real_cases', W_FULL)
ok, msgs = check_fig(png, pdf)
print('Fig. 7 (real cases) saved:', msgs)
