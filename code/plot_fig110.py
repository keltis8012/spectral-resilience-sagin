# -*- coding: utf-8 -*-
"""
论文图表重绘 v2（Wong/Okabe-Ito 色盲友好版）：
Fig. 1  系统模型示意（(a) 异构图 (b) min 语义 (c) 积分几何）—— 横排 15cm
Fig. S8 设计准则应用（(a) 饱和点 (b) 边际收益）—— 双栏 17cm
"""
import os, sys
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from sgp4.api import Satrec

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_common import (C, FIG, W_FULL, W_LAND, style, export, panel_label,
                         legend_top, legend_inside, grid_on, ref_line, ref_annot,
                         check_fig, FIGDIR, PDFDIR, epoch_jd)

# ================= Fig. 1 系统模型示意（横排 15cm） =================
def fig_1():
    style()
    fig = plt.figure(figsize=(W_LAND * FIG.CM, 5.2 * FIG.CM), layout='constrained')
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1, 1], wspace=0.4)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    # (a) 异构标记图：space 蓝 / air 绿 / ground 橙
    G = nx.Graph()
    sat = ['S1', 'S2', 'S3']; air = ['A1', 'A2']; gnd = ['G1', 'G2', 'G3']
    nodes = sat + air + gnd
    G.add_edges_from([('S1', 'S2'), ('S2', 'S3'), ('S1', 'S3'), ('S1', 'A1'),
                      ('S2', 'A2'), ('A1', 'G1'), ('A1', 'G2'), ('A2', 'G3'),
                      ('G1', 'G2'), ('G2', 'G3')])
    pos = {'S1': (0, 1), 'S2': (1, 1), 'S3': (0.5, 1.4), 'A1': (-0.25, 0.5),
           'A2': (1.25, 0.5), 'G1': (-0.5, 0), 'G2': (0.5, -0.2), 'G3': (1.5, 0)}
    colors = {'S1': C.ADM, 'S2': C.ADM, 'S3': C.ADM,
              'A1': C.TIE, 'A2': C.TIE,
              'G1': C.ORANGE, 'G2': C.ORANGE, 'G3': C.ORANGE}
    nx.draw_networkx_nodes(G, pos, nodelist=nodes, node_color=[colors[n] for n in nodes],
                           node_size=520, ax=ax1)
    nx.draw_networkx_edges(G, pos, ax=ax1, edge_color=C.GREY, alpha=0.6, width=1.2)
    nx.draw_networkx_labels(G, pos, font_size=7.5, ax=ax1, font_color='white')
    ax1.axis('off')
    ax1.set_xlim(-1.0, 2.0); ax1.set_ylim(-0.5, 1.8)
    panel_label(ax1, 'a', desc='Heterogeneous labeled graph', color=C.ADM)

    # (b) 失效剖面 min 语义
    q = np.linspace(0, 1, 200)
    rho = np.clip(1 - q ** 1.3, 0, 1)
    ax2.plot(q, rho, color=C.ADM, lw=1.3)
    ax2.fill_between(q, 0, rho, alpha=0.12, color=C.ADM)
    q0, q1 = 0.35, 0.55
    ax2.plot([q0, q0], [0, 0.62], color=C.TIE, ls='--', lw=1.1)
    ax2.plot([q0], [0.62], 'o', color=C.TIE, ms=4)
    ax2.plot([q1], [0.36], '^', color=C.INC, ms=4.5)
    ax2.text(q0 + 0.02, 0.63, 'worst-case $S^*$', fontsize=8, color=C.TIE, va='bottom')
    ax2.set_xlabel('$q$ (removal fraction)')
    ax2.set_ylabel('$\\rho_G(q)$')
    ax2.set_xlim(0, 1); ax2.set_ylim(0, 1.0)
    ax2.set_xticks([0, 0.5, 1.0]); ax2.set_yticks([0, 0.5, 1.0])
    grid_on(ax2)
    panel_label(ax2, 'b', desc='Failure profile $\\rho_G(q)$', color=C.ADM)

    # (c) 谱弹性积分几何
    phi = 2 * (1 - q)
    ax3.plot(q, rho, color=C.ADM, lw=1.3, label='$\\rho_G(q)$')
    ax3.plot(q, phi, color=C.INC, lw=1.2, ls='--', label='$\\varphi(q)$')
    ax3.fill_between(q, 0, rho * phi, alpha=0.18, color=C.PURPLE)
    ax3.set_xlabel('$q$')
    ax3.set_ylabel('value')
    ax3.set_xlim(0, 1); ax3.set_ylim(0, 2.0)
    ax3.set_xticks([0, 0.5, 1.0]); ax3.set_yticks([0, 0.5, 1.0, 1.5, 2.0])
    ax3.legend(loc='upper right', frameon=False, fontsize=8)
    grid_on(ax3)
    panel_label(ax3, 'c', desc='Spectral integral $\\varepsilon_\\varphi$', color=C.ADM)

    png, pdf = export(fig, '1_system_model', W_LAND)
    return png, pdf

# ================= Fig. S8 设计准则应用（双栏 17cm） =================
def fig_S8():
    style()
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tle", "iridium.tle")
    sats = []
    with open(path, encoding='utf-8', errors='ignore') as f:
        lines = [l.strip() for l in f if l.strip()]
    for i in range(0, len(lines) - 2, 3):
        n, l1, l2 = lines[i], lines[i + 1], lines[i + 2]
        if l1.startswith('1 ') and l2.startswith('2 '):
            sats.append((n, l1, l2))
            if len(sats) >= 24:
                break
    jd, fr = epoch_jd()
    pos = []
    for n, l1, l2 in sats:
        s = Satrec.twoline2rv(l1, l2)
        e, r, v = s.sgp4(jd, fr)
        pos.append(r if e == 0 else None)
    G = nx.Graph()
    valid = [(i, p) for i, p in enumerate(pos) if p is not None]
    for i, p in valid:
        G.add_node(i)
    for a, pa in valid:
        for b, pb in valid:
            if a < b and np.linalg.norm(np.array(pa) - np.array(pb)) < 4200:
                G.add_edge(a, b)

    def Phi_gcc(H):
        if H.number_of_nodes() == 0:
            return 0.0
        return float(max((len(c) for c in nx.connected_components(H)), default=0))

    def profile(G):
        N = G.number_of_nodes()
        phi0 = Phi_gcc(G)
        prof = np.zeros(N + 1); prof[0] = 1.0
        H = G.copy()
        for k in range(1, N + 1):
            victim, we = None, None
            for v in list(H.nodes()):
                Hh = H.copy(); Hh.remove_node(v)
                ev = Phi_gcc(Hh)
                if we is None or ev < we:
                    we, victim = ev, v
            if victim is None:
                break
            H.remove_node(victim)
            prof[k] = Phi_gcc(H) / phi0
        return prof

    prof = profile(G)

    def eps_shift(r, phi_fn, M=300):
        N = len(prof) - 1
        q = np.linspace(0, 1, M)
        rho = np.interp(q, np.linspace(0, 1, N + 1), prof)
        sh = int(r * M)
        s = np.roll(rho, sh); s[:sh] = 1.0
        return np.trapezoid(s * phi_fn(q), q) / np.trapezoid(phi_fn(q), q)

    rs = np.linspace(0, 0.5, 21)
    phi_adm = lambda x: 2 * (1 - x)
    phi_inc = lambda x: 2 * x
    eps_adm = np.array([eps_shift(r, phi_adm) for r in rs])
    eps_inc = np.array([eps_shift(r, phi_inc) for r in rs])

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W_FULL * FIG.CM, 5.6 * FIG.CM))

    # (a) 饱和点标注
    a1.plot(rs, eps_adm, 'o-', color=C.ADM, lw=1.2, ms=2.8, label='Admissible $\\varphi{=}2(1{-}q)$')
    a1.plot(rs, eps_inc, 's--', color=C.INC, lw=1.2, ms=2.8, label='Increasing $\\varphi{=}2q$')
    gains = np.diff(eps_adm)
    sat_idx = (np.argmax(gains[3:] < 0.3 * gains[0]) + 3
               if np.any(gains[3:] < 0.3 * gains[0]) else len(rs) - 1)
    ref_line(a1, x=rs[sat_idx], color=C.ORANGE, ls=':', lw=1.2)
    ref_annot(a1, 'saturation point', rs[sat_idx] + 0.012, 0.40, fs=8.5,
              color=C.ORANGE, ha='left')
    a1.set_xlabel('Redundancy fraction $r$')
    a1.set_ylabel('$\\varepsilon_\\varphi(R_r(G))$')
    a1.set_xlim(0, 0.5); a1.set_ylim(0.35, 1.0)
    a1.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    grid_on(a1)
    legend_inside(a1, loc='lower right', fs=7.5)
    panel_label(a1, 'a', desc='Saturation point (admissible)', color=C.ADM)

    # (b) 边际收益对比
    inc_gains = np.diff(eps_inc)
    a2.plot(rs[1:], gains, 'o-', color=C.ADM, ms=2.8, lw=1.2,
            label='Marginal gain (admissible)')
    a2.plot(rs[1:], inc_gains, 's--', color=C.INC, ms=2.8, lw=1.2,
            label='Marginal gain (increasing)')
    ref_line(a2, y=0, color=C.REF, ls='-', lw=0.8)
    a2.set_xlabel('Redundancy fraction $r$')
    a2.set_ylabel('Marginal resilience gain')
    a2.set_xlim(0, 0.5)
    a2.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    grid_on(a2)
    legend_inside(a2, loc='upper right', fs=7.5)
    panel_label(a2, 'b', desc='Marginal returns', color=C.ADM)

    fig.tight_layout()
    png, pdf = export(fig, 'S8_design_guideline', W_FULL)
    return png, pdf

if __name__ == '__main__':
    ok_all = True
    for fn in (fig_1, fig_S8):
        png, pdf = fn()
        ok, msgs = check_fig(png, pdf)
        print(f"  check: {msgs}")
        ok_all = ok_all and ok
    print('All saved | OK' if ok_all else 'FAIL')
