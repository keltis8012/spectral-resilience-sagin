# -*- coding: utf-8 -*-
"""Fig. S5 通信 Φ 可行性对比（v2）：(a) GCC vs throughput 冗余曲线 (b) 34 网络性质一致性
依赖 f_comm_phi 模块与 f_comm_phi.csv
"""
import os, sys
import numpy as np
import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_common import (C, FIG, W_FULL, style, export, check_fig, DATADIR,
                         panel_label, grid_on, legend_inside)
from f_comm_phi import (Phi_comm_sum, failure_profile_greedy, redundancy_curve,
                        spectra, load_iridium, edge_capacity)

def Phi_gcc(G, pos=None):
    if G.number_of_nodes() == 0:
        return 0.0
    return float(max((len(c) for c in nx.connected_components(G)), default=0))

style()
G_ir, pos_ir = load_iridium(24)
sp = spectra()
rs = (0, 0.1, 0.2, 0.3, 0.4)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(W_FULL * FIG.CM, 5.6 * FIG.CM))

# (a) Iridium 冗余曲线：GCC vs COMM（可容许谱 φ=2(1-q)）
prof_gcc = failure_profile_greedy(G_ir, Phi_gcc, max_k=G_ir.number_of_nodes())
prof_comm = failure_profile_greedy(G_ir, Phi_comm_sum, pos=pos_ir, max_k=G_ir.number_of_nodes())
phi_adm = lambda x: 2 * (1 - x)
vals_gcc = redundancy_curve(prof_gcc, phi_adm)
vals_comm = redundancy_curve(prof_comm, phi_adm)
a1.plot(rs, vals_gcc, 'o-', color=C.ADM, lw=1.2, ms=3.6, label=r'$\Phi$ = GCC (connectivity)')
a1.plot(rs, vals_comm, 's--', color=C.TIE, lw=1.2, ms=3.6, label=r'$\Phi$ = throughput (comm.)')
a1.set_xlabel('Redundancy $r$')
a1.set_ylabel(r'$\varepsilon_\varphi(R_r(G))$, $\varphi=2(1-q)$')
a1.set_xlim(0, 0.4); a1.set_ylim(0, 1.05)
a1.set_xticks([0, 0.1, 0.2, 0.3, 0.4])
grid_on(a1)
legend_inside(a1, loc='lower right', fs=8)
a1.text(0.5, 0.12, 'Both concave (admissible)', transform=a1.transAxes,
        fontsize=8, style='italic', color=C.ADM, ha='center')
panel_label(a1, 'a', desc='Redundancy under GCC vs throughput', color=C.ADM)

# (b) 34 网络 × 3 性质一致性条形图
rows = []
with open(os.path.join(DATADIR, 'f_comm_phi.csv'), encoding='utf-8') as f:
    for r in csv.reader(f):
        if not r or len(r) < 6:
            continue
        if r[0] in ('net',) or r[0].startswith('=='):
            continue
        if r[0].startswith(('Iridium', 'ER', 'SF', 'SW', 'RG')):
            rows.append(r)
n_er = len({r[0] for r in rows if r[0].startswith('ER')})
n_sf = len({r[0] for r in rows if r[0].startswith('SF')})
n_sw = len({r[0] for r in rows if r[0].startswith('SW')})
n_rg = len({r[0] for r in rows if r[0].startswith('RG')})
n_total = len({r[0] for r in rows})

def pass_rate(phi):
    sub = [r for r in rows if r[1] == phi]
    mono = sum(1 for r in sub if r[3] == 'True') / len(sub)
    adm = sum(1 for r in sub if r[4] == 'True') / len(sub)
    inc = sum(1 for r in sub if r[5] == 'True') / len(sub)
    return mono, adm, inc

gcc_stats = pass_rate('GCC')
comm_stats = pass_rate('COMM')
x = np.arange(3)
w = 0.35
a2.bar(x - w/2, gcc_stats, w, color=C.ADM, label='$\\Phi$ = GCC', edgecolor='white', lw=0.5)
a2.bar(x + w/2, comm_stats, w, color=C.TIE, label='$\\Phi$ = throughput', edgecolor='white', lw=0.5)
a2.set_xticks(x)
a2.set_xticklabels(['Monotonicity\n(A1 premise)', 'Admissible\n4/4 concave', 'Increasing\n3/3 anomalous'], fontsize=8)
a2.set_ylim(0, 1.3)
a2.set_yticks([0, 1])
a2.set_ylabel(f'Pass rate ({n_total} networks:\nIridium + {n_er} ER + {n_sf} SF + {n_sw} SW + {n_rg} RG)', fontsize=8)
legend_inside(a2, loc='upper right', fs=8)
grid_on(a2, axis='y')
panel_label(a2, 'b', desc='Regularities preserved (34/34)', color=C.ADM)

fig.tight_layout()
png, pdf = export(fig, 'S5_comm_phi', W_FULL)
ok, msgs = check_fig(png, pdf)
print('Fig. S5 (comm) saved:', msgs)
