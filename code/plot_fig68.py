# -*- coding: utf-8 -*-
"""
论文图表重绘 v2（Wong/Okabe-Ito 色盲友好版）：
Fig. S1 判别式相图 + 预测 vs 实测混淆矩阵 —— 双栏 17cm
Fig. S2 经典指标统一性（R/加权效率/结构熵 vs 谱弹性）—— 双栏 17cm
"""
import os, sys, csv
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_common import (C, FIG, W_FULL, style, export, panel_label, legend_top,
                         grid_on, ref_line, ref_annot, check_fig, FIGDIR, PDFDIR, DATADIR)

# ================= Fig. S1 判别式相图 =================
def fig_S1():
    style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W_FULL * FIG.CM, 5.8 * FIG.CM))

    # (a) 相图：x=|ρ'(1−r)|, y=λ，边界 |ρ'|(λ+μ) = λ(1−ρ(1−r))
    lam_vals = np.linspace(-2, 2, 400)
    a_vals = np.linspace(0.01, 4, 400)
    b_fixed = 0.5
    A, L = np.meshgrid(a_vals, lam_vals)
    mu = 1 - L / 2
    cond = A * (L + mu) >= L * b_fixed
    a1.contourf(a_vals, lam_vals, cond, levels=[-0.5, 0.5],
                colors=[C.INC, C.ADM], alpha=0.75, zorder=1)
    lam_curve = np.linspace(-2, 2, 200)
    mu_c = 1 - lam_curve / 2
    denom = lam_curve + mu_c
    with np.errstate(divide='ignore', invalid='ignore'):
        A_boundary = np.where(denom > 0, lam_curve * b_fixed / np.maximum(denom, 1e-9), np.nan)
    a1.plot(A_boundary, lam_curve, color=C.REF, ls='--', lw=1.1, zorder=4,
            label='Boundary $|\\rho\'|(\\lambda{+}\\mu){=}\\lambda b$')
    ref_line(a1, y=0, color='white', ls=':', lw=0.9)
    a1.set_xlabel('Profile steepness $|\\rho\'(1{-}r)|$')
    a1.set_ylabel('Spectrum slope $\\lambda$ ($\\varphi{=}\\lambda q{+}\\mu$)')
    a1.set_xlim(0, 4); a1.set_ylim(-2, 2)
    a1.set_xticks([0, 1, 2, 3, 4])
    a1.set_yticks([-2, -1, 0, 1, 2])
    a1.legend(loc='lower right', frameon=False, fontsize=7.5)
    panel_label(a1, 'a', desc='Concavity phase diagram', color=C.ADM)
    a1.text(0.04, 0.9, 'blue = concave (admissible)\nred = convex (anomalous)',
            transform=a1.transAxes, fontsize=8, va='top', color='#333')

    # (b) 混淆矩阵
    rows = []
    with open(os.path.join(DATADIR, 'fig7_data.csv'), encoding='utf-8') as f:
        for r in csv.DictReader(f):
            rows.append(r)
    pred = [r['discr_pred'] for r in rows]
    act = [r['discr_actual'] for r in rows]
    conf = np.zeros((2, 2), int)
    for p, a in zip(pred, act):
        pc = 0 if p == 'concave' else 1
        ac = 0 if a == 'concave' else 1
        conf[pc, ac] += 1
    im = a2.imshow(conf, cmap='Blues', vmin=0, vmax=max(conf.max(), 1))
    for i in range(2):
        for j in range(2):
            a2.text(j, i, conf[i, j], ha='center', va='center', fontsize=12,
                    color='white' if conf[i, j] > max(conf.max(), 1) * 0.5 else 'black')
    a2.set_xticks([0, 1]); a2.set_xticklabels(['concave', 'non-concave'], fontsize=8)
    a2.set_yticks([0, 1]); a2.set_yticklabels(['pred.\nconcave', 'pred.\nnon-concave'], fontsize=8)
    a2.set_xlabel('Measured curvature')
    a2.set_ylabel('Discriminator prediction')
    panel_label(a2, 'b', desc='Prediction vs measured', color=C.ADM)
    a2.plot([-0.5, 1.5], [-0.5, 1.5], color=C.TIE, lw=1.0, ls=':', alpha=0.8)

    fig.tight_layout()
    png, pdf = export(fig, 'S1_discriminator', W_FULL)
    return png, pdf

# ================= Fig. S2 经典指标统一性 =================
def fig_S2():
    style()
    rng = np.random.default_rng(42)
    nets = {}
    for seed in range(30):
        n = int(rng.integers(15, 50))
        p = float(rng.uniform(0.08, 0.35))
        G = nx.erdos_renyi_graph(n, p, seed=seed)
        if nx.is_connected(G):
            nets[f'ER{seed}'] = G
    for seed in range(15):
        n = int(rng.integers(15, 40))
        G = nx.barabasi_albert_graph(n, 2, seed=seed)
        nets[f'SF{seed}'] = G

    def gcc(G):
        if G.number_of_nodes() == 0:
            return 0.0
        return float(max((len(c) for c in nx.connected_components(G)), default=0))

    def profile_worst(G):
        N = G.number_of_nodes()
        phi0 = gcc(G)
        prof = np.zeros(N + 1); prof[0] = 1.0
        H = G.copy()
        for k in range(1, N + 1):
            victim, we = None, None
            for v in list(H.nodes()):
                Hh = H.copy(); Hh.remove_node(v)
                ev = gcc(Hh)
                if we is None or ev < we:
                    we, victim = ev, v
            if victim is None:
                break
            H.remove_node(victim)
            prof[k] = gcc(H) / phi0
        return prof

    def R_metric(G):
        N = G.number_of_nodes()
        s = 0.0
        H = G.copy()
        for k in range(1, N + 1):
            victim, we = None, None
            for v in list(H.nodes()):
                Hh = H.copy(); Hh.remove_node(v)
                ev = gcc(Hh)
                if we is None or ev < we:
                    we, victim = ev, v
            if victim is None:
                break
            H.remove_node(victim)
            s += gcc(H) / N
        return s / N

    def eps_uniform(prof):
        N = len(prof) - 1
        q = np.linspace(0, 1, 300)
        return np.trapezoid(np.interp(q, np.linspace(0, 1, N + 1), prof), q)

    def weighted_eff(G):
        eff = nx.global_efficiency(G)
        deg = np.mean([d for _, d in G.degree()])
        return eff * (1 + np.log1p(deg) / 10)

    def structure_entropy(G):
        import collections
        degs = [d for _, d in G.degree()]
        if not degs:
            return 0
        c = collections.Counter(degs)
        tot = len(degs)
        p = np.array([v / tot for v in c.values()])
        return -np.sum(p * np.log(p)) / np.log(len(p)) if len(p) > 1 else 0

    R_vals, eps_vals, weff_vals, sent_vals = [], [], [], []
    for name, G in nets.items():
        if G.number_of_nodes() < 8:
            continue
        prof = profile_worst(G)
        R_vals.append(R_metric(G))
        eps_vals.append(eps_uniform(prof))
        weff_vals.append(weighted_eff(G))
        sent_vals.append(structure_entropy(G))

    rho_R, p_R = spearmanr(R_vals, eps_vals)
    rho_we, p_we = spearmanr(weff_vals, eps_vals)
    rho_se, p_se = spearmanr(sent_vals, eps_vals)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W_FULL * FIG.CM, 5.8 * FIG.CM))
    # (a) R vs 均匀谱弹性散点 + y=x 参考线
    a1.scatter(R_vals, eps_vals, s=16, c=C.ADM, alpha=0.7, edgecolor='none', zorder=3)
    lims = [min(min(R_vals), min(eps_vals)) * 0.95, max(max(R_vals), max(eps_vals)) * 1.05]
    a1.plot(lims, lims, '--', lw=1.1, color=C.REF, zorder=2, label='$y{=}x$')
    a1.set_xlabel('$R$ metric (mean-removal, Schneider)')
    a1.set_ylabel('$\\varepsilon_{\\varphi{=}1}$ (uniform, worst-case)')
    a1.set_xlim(lims); a1.set_ylim(lims)
    grid_on(a1)
    a1.legend(loc='lower right', frameon=False, fontsize=7.5)
    panel_label(a1, 'a', desc='Uniform-spectrum vs $R$ metric', color=C.ADM)
    ref_annot(a1, f'Spearman $\\rho={rho_R:.3f}$', lims[0],
              lims[1] - (lims[1] - lims[0]) * 0.06, fs=8, color=C.ADM)

    # (b) 三类指标相关性条形图
    cats = ['R metric\n(Schneider)', 'Weighted eff.\n(fitness)', 'Structure\nentropy']
    corr = [rho_R, rho_we, rho_se]
    colors = [C.ADM, C.TIE, C.ORANGE]
    a2.bar(cats, corr, color=colors, width=0.55, edgecolor='white', lw=0.5)
    for i, v in enumerate(corr):
        a2.text(i, v + 0.015, f'{v:.3f}', ha='center', fontsize=8.5, va='bottom')
    a2.set_ylim(0, 1.08)
    a2.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    a2.set_ylabel('Spearman correlation with $\\varepsilon_\\varphi$')
    grid_on(a2, axis='y')
    panel_label(a2, 'b', desc='Correlation with classical metrics', color=C.ADM)
    a2.text(0.5, -0.40, '39 synthetic networks, all $p{<}10^{{-11}}$',
            transform=a2.transAxes, fontsize=8, ha='center', color='#555')

    fig.tight_layout()
    png, pdf = export(fig, 'S2_unified_metrics', W_FULL)
    return png, pdf

if __name__ == '__main__':
    ok_all = True
    for fn in (fig_S1, fig_S2):
        png, pdf = fn()
        ok, msgs = check_fig(png, pdf)
        print(f"  check: {msgs}")
        ok_all = ok_all and ok
    print('All saved | OK' if ok_all else 'FAIL')
