# -*- coding: utf-8 -*-
"""Fig. S7 能力向量实际使用（多维加权 Φ-A，v2）：(a) A2 分量敏感性 (b) 冗余曲线 (c) 权重扫描
数据：p15_cap_vector.csv
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_common import (C, FIG, W_FULL, style, export, check_fig, DATADIR,
                         panel_label, grid_on, ADM_RAMP, INC_RAMP)

style()

A2, curves, scan = {}, {}, []
with open(os.path.join(DATADIR, 'p15_cap_vector.csv'), encoding='utf-8') as f:
    rd = csv.reader(f)
    section = None
    for row in rd:
        if not row:
            continue
        if row[0].startswith('=='):
            section = row[0].strip('= ')
            continue
        if section == 'A2' and row[1] == 'orig':
            e_orig = float(row[2])
        elif section == 'A2':
            A2[row[1]] = (float(row[2]), float(row[3]))
        elif section == 'redundancy':
            curves[row[1]] = ([float(x) for x in row[2:7]], row[7])
        elif section == 'scan':
            scan.append((float(row[1]), float(row[2]), float(row[3]), float(row[4]), float(row[5])))

fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(W_FULL * FIG.CM, 5.4 * FIG.CM))

# (a) A2 分量级敏感性
cases = [('isomorphic', 'Type-preserving\nisomorphism'),
         ('full_swap', 'Full vector\nswap'),
         ('swap_cov', 'cov only'),
         ('swap_lat', 'lat only'),
         ('swap_en', 'en only'),
         ('swap_mob', 'mob only')]
cols = [C.TIE, C.ADM, C.PURPLE, C.PURPLE, C.PURPLE, C.PURPLE]
vals = [A2[k][1] for k, _ in cases]
x = np.arange(len(cases))
a1.bar(x, vals, 0.62, color=cols, edgecolor='white', lw=0.5)
a1.axhline(0, color=C.REF, lw=0.8, ls='-')
for i, v in enumerate(vals):
    a1.text(i, v + (0.004 if v >= 0 else -0.012), f'{v:+.2f}', ha='center',
            fontsize=7.5, va='bottom' if v >= 0 else 'top')
a1.set_xticks(x)
a1.set_xticklabels([l.replace('\n', ' ') for l in [c[1] for c in cases]],
                   fontsize=7, rotation=18)
a1.set_ylabel(r'$\Delta\varepsilon$ (cross-type swap, $\varphi=2(1-q)$)')
a1.set_ylim(-0.35, 0.3)
a1.set_yticks([-0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3])
grid_on(a1, axis='y')
panel_label(a1, 'a', desc='Component-level sensitivity', color=C.ADM)

# (b) 冗余曲线
rs = (0, 0.1, 0.2, 0.3, 0.4)
adm_names = ['decr_linear', 'decr_uniform', 'decr_convex', 'decr_concave']
inc_names = ['incr_linear', 'incr_convex', 'incr_exp']
adm_lab = [r'$2(1{-}q)$', r'$1$', r'$3(1{-}q)^2$', r'$1.5\sqrt{1-q}$']
inc_lab = [r'$2q$', r'$3q^2$', r'$e^{3q}$']
for nm, lab, col, mk in zip(adm_names, adm_lab, ADM_RAMP, ['o', 's', '^', 'D']):
    a2.plot(rs, curves[nm][0], f'{mk}-', color=col, lw=1.1, ms=2.8, label=lab)
for nm, lab, col, mk in zip(inc_names, inc_lab, INC_RAMP, ['o', 's', '^']):
    a2.plot(rs, curves[nm][0], f'{mk}--', color=col, lw=1.1, ms=2.8, label=lab)
a2.set_xlabel('Redundancy $r$')
a2.set_ylabel(r'$\varepsilon_\varphi(R_r(G))$')
a2.set_xlim(0, 0.4); a2.set_ylim(0.3, 1.0)
a2.set_xticks([0, 0.1, 0.2, 0.3, 0.4])
grid_on(a2)
a2.legend(loc='upper left', frameon=False, fontsize=6.2)
panel_label(a2, 'b', desc='Redundancy curves ($\\Phi$-A)', color=C.ADM)

# (c) 权重向量扫描
vc = [s[0] for s in scan]
d = [s[3] for s in scan]
dpct = [s[4] * 100 for s in scan]
a3.plot(vc, dpct, 'o-', color=C.ADM, lw=1.2, ms=3.2)
a3.axhline(0, color=C.REF, lw=0.8, ls=':')
a3.set_xlabel(r'Coverage exponent $v_{\mathrm{cov}}$ (weight vector)')
a3.set_ylabel(r'$\Delta\varepsilon$ of full vector swap (%)')
a3.set_xlim(0.15, 0.85)
a3.set_xticks([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
grid_on(a3)
for i in (0, 3, 6):
    a3.text(vc[i], dpct[i] + 4, f'{dpct[i]:.0f}%', ha='center', fontsize=7.5)
panel_label(a3, 'c', desc='Full-swap vs coverage exponent', color=C.ADM)

fig.tight_layout()
png, pdf = export(fig, 'S7_cap_vector', W_FULL)
ok, msgs = check_fig(png, pdf)
print('Fig. S7 (cap vector) saved:', msgs)
