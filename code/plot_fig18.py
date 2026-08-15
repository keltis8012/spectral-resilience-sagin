# -*- coding: utf-8 -*-
"""Fig. S6 Air 层（UAV）三层 SAGIN toy 网络实验（v2，Wong 配色）
依赖 p14_air_layer 模块与 p14_air_layer.csv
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
from p14_air_layer import build_sagin3, layer_nodes, spectra, redundancy_curve

style()
G0, layers0 = build_sagin3(8, 6, 10, 42)
sp = spectra()

eps_scen, overest, most_critical, prof_scen, inst_curves, inst_pass = {}, {}, None, {}, {}, {}
with open(os.path.join(DATADIR, 'p14_air_layer.csv'), encoding='utf-8') as f:
    rd = csv.reader(f)
    section = None
    for row in rd:
        if not row:
            continue
        if row[0].startswith('=='):
            section = row[0].strip('= ')
            continue
        if section == 'layer_attack_eps':
            if row[0] == 'attack':
                eps_scen[row[1]] = float(row[2])
            elif row[0] == 'attack_note' and row[1] == 'most_critical_layer':
                most_critical = row[2]
            elif row[0] == 'attack_note' and row[1] == 'random_overest_worst_pct':
                overest['worst'] = float(row[2])
        elif section == 'layer_attack_profiles':
            prof_scen.setdefault(row[1], []).append((int(row[2]), float(row[3])))
        elif section == 'main_instance_curves':
            inst_curves[row[1]] = [float(x) for x in row[2:7]]
        elif section == 'instance_pass':
            inst_pass[row[1]] = {'mono': row[4] == 'True', 'adm': row[5] == 'True', 'inc': row[6] == 'True'}

fig = plt.figure(figsize=(W_FULL * FIG.CM, 7.2 * FIG.CM))
axa = fig.add_axes([0.055, 0.62, 0.43, 0.32])   # 拓扑
axb = fig.add_axes([0.55, 0.62, 0.42, 0.32])    # 冗余曲线
axc = fig.add_axes([0.16, 0.08, 0.68, 0.42])    # 层定向攻击

# --- (a) 拓扑示意 ---
n_s, n_g, n_a = 8, 10, 6
pos = {}
cx, cy, R = 1.0, 2.2, 0.5
for i in range(n_s):
    th = np.pi / 2 - i * 2 * np.pi / n_s
    pos[i] = (cx + R * np.cos(th), cy + R * np.sin(th))
for i in range(n_a):
    pos[n_s + n_g + i] = (0.22 + i * 0.24, 1.0)
for c in range(2):
    ccx, ccy = 0.5 + 1.1 * c, 0.18
    for j in range(n_g // 2):
        th = np.pi / 2 + j * 2 * np.pi / (n_g // 2) - 0.9
        pos[n_s + c * (n_g // 2) + j] = (ccx + 0.16 * np.cos(th), ccy + 0.16 * np.sin(th))

col_layer = {'space': C.ADM, 'air': C.ORANGE, 'ground': C.TIE}
for (u, v) in G0.edges():
    lu, lv = layers0[u], layers0[v]
    if lu == lv:
        ec = col_layer[lu]; ls = '-'; alpha = 0.55
    else:
        ec = C.GREY; ls = ':'; alpha = 0.75
    axa.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], ls, color=ec, lw=0.9, alpha=alpha, zorder=1)
for v in G0.nodes():
    axa.scatter(*pos[v], s=34, color=col_layer[layers0[v]], edgecolors='white', lw=0.5, zorder=3)
axa.text(-0.62, 2.2, 'Space (8 LEO)', fontsize=8, color=C.ADM, ha='left', va='center', style='italic')
axa.text(-0.62, 1.0, 'Air (6 UAV)', fontsize=8, color=C.ORANGE, ha='left', va='center', style='italic')
axa.text(-0.62, 0.18, 'Ground (2$\\times$5 BS)', fontsize=8, color=C.TIE, ha='left', va='center', style='italic')
axa.set_xlim(-0.7, 1.85); axa.set_ylim(-0.1, 2.9)
axa.set_aspect('equal')
axa.axis('off')
panel_label(axa, 'a', desc='Three-layer toy SAGIN ($N{=}24$, $E{=}45$)', color=C.ADM)

# --- (b) 冗余曲线：4 可容许 vs 3 递增 ---
rs = (0, 0.1, 0.2, 0.3, 0.4)
adm_names = ['decr_linear', 'decr_uniform', 'decr_convex', 'decr_concave']
inc_names = ['incr_linear', 'incr_convex', 'incr_exp']
adm_lab = [r'$2(1{-}q)$', r'$1$', r'$3(1{-}q)^2$', r'$1.5\sqrt{1-q}$']
inc_lab = [r'$2q$', r'$3q^2$', r'$e^{3q}$']
for nm, lab, col, mk in zip(adm_names, adm_lab, ADM_RAMP, ['o', 's', '^', 'D']):
    axb.plot(rs, inst_curves[nm], f'{mk}-', color=col, lw=1.1, ms=2.8, label=lab)
for nm, lab, col, mk in zip(inc_names, inc_lab, INC_RAMP, ['o', 's', '^']):
    axb.plot(rs, inst_curves[nm], f'{mk}--', color=col, lw=1.1, ms=2.8, label=lab)
axb.set_xlabel('Redundancy $r$')
axb.set_ylabel(r'$\varepsilon_\varphi(R_r(G))$')
axb.set_xlim(0, 0.4); axb.set_ylim(0, 1.0)
axb.set_xticks([0, 0.1, 0.2, 0.3, 0.4])
grid_on(axb)
axb.legend(loc='upper left', frameon=False, fontsize=6.2, ncol=1)
panel_label(axb, 'b', desc='Redundancy curves', color=C.ADM)

# --- (c) 层定向攻击 ε ---
scen_order = ['worst', 'air', 'space', 'ground', 'random']
scen_lab = ['Worst-case\n(axiom core)', 'Air\n(UAV loss)', 'Space\n(sat loss)', 'Ground\n(BS loss)', 'Random\nfailure']
scen_col = [C.ADM, C.ORANGE, C.SKY, C.TIE, C.GREY]
vals = [eps_scen[s] for s in scen_order]
x = np.arange(len(scen_order))
axc.bar(x, vals, 0.58, color=scen_col, edgecolor='white', lw=0.5)
for i, v in enumerate(vals):
    axc.text(i, v + 0.008, f'{v:.3f}', ha='center', fontsize=8, va='bottom')
axc.set_xticks(x)
axc.set_xticklabels(scen_lab, fontsize=7.5)
axc.set_ylabel(r'$\varepsilon_{\mathrm{unif}}(G)$, full range')
axc.set_ylim(0, 0.75)
axc.set_yticks([0, 0.2, 0.4, 0.6])
grid_on(axc, axis='y')
panel_label(axc, 'c', desc='Layer-targeted attack', color=C.ADM)
axc.annotate('worst = safety envelope\n(random +34%)', xy=(0, 0.318), xytext=(0.55, 0.62),
             fontsize=7.5, color=C.REF, arrowprops=dict(arrowstyle='->', lw=0.8))
axc.annotate('air = most critical\nsingle layer', xy=(1, 0.434), xytext=(1.55, 0.55),
             fontsize=7.5, color=C.ORANGE, arrowprops=dict(arrowstyle='->', lw=0.8))

png, pdf = export(fig, 'S6_air_layer', W_FULL)
ok, msgs = check_fig(png, pdf)
print('Fig. S6 (air layer) saved:', msgs)
