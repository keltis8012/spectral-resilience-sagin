# -*- coding: utf-8 -*-
"""
论文图表重绘 v2（Wong/Okabe-Ito 色盲友好版）：
Fig. 2  失效剖面曲线族（Iridium + ER/SF/Star）    —— 单栏 8.5cm
Fig. 4  冗余-弹性曲线（4 可容许蓝系明度 vs 3 递增红系明度）—— 双栏 17cm
Fig. 5  异质敏感性 D1（跨类型置换）              —— 双栏 17cm
Fig. 6  19 星座曲率分类热图 + 判别器精度          —— 双栏 17cm
输出：figures/*.png (300dpi) + figures_pdf/*.pdf
"""
import os, sys, csv
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from sgp4.api import Satrec

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_common import (C, FIG, W_HALF, W_FULL, style, export, panel_label,
                         legend_top, legend_inside, grid_on, ref_line, ref_annot,
                         check_fig, FIGDIR, PDFDIR, DATADIR, epoch_jd,
                         ADM_RAMP, INC_RAMP, HEATMAP_3)

# ================= 数据准备（与验证脚本一致，可复现） =================
def load_iridium_graph(limit=24):
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tle", "iridium.tle")
    sats = []
    with open(path, encoding='utf-8', errors='ignore') as f:
        lines = [l.strip() for l in f if l.strip()]
    for i in range(0, len(lines) - 2, 3):
        n, l1, l2 = lines[i], lines[i + 1], lines[i + 2]
        if l1.startswith('1 ') and l2.startswith('2 '):
            sats.append((n, l1, l2))
            if len(sats) >= limit:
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
    return G

def failure_profile_greedy(G, Phi, max_k=None):
    N = G.number_of_nodes()
    phi0 = Phi(G)
    if phi0 <= 0:
        return np.ones(N + 1) * 1e-9
    prof = np.zeros(N + 1)
    prof[0] = 1.0
    H = G.copy()
    max_k = max_k or N
    for k in range(1, max_k + 1):
        victim, we = None, None
        for v in list(H.nodes()):
            Hh = H.copy(); Hh.remove_node(v)
            ev = Phi(Hh)
            if we is None or ev < we:
                we, victim = ev, v
        if victim is None:
            break
        H.remove_node(victim)
        prof[k] = Phi(H) / phi0
    for k in range(max_k + 1, N + 1):
        prof[k] = prof[max_k]
    return prof

def Phi_gcc(G):
    if G.number_of_nodes() == 0:
        return 0.0
    return float(max((len(c) for c in nx.connected_components(G)), default=0))

def redundancy_curve(prof, phi_fn, r_grid=(0, 0.1, 0.2, 0.3, 0.4), M=300):
    N = len(prof) - 1
    q = np.linspace(0, 1, M)
    rho = np.interp(q, np.linspace(0, 1, N + 1), prof)
    vals = []
    for r in r_grid:
        sh = int(r * M)
        s = np.roll(rho, sh); s[:sh] = 1.0
        phi = phi_fn(q)
        vals.append(np.trapezoid(s * phi, q) / np.trapezoid(phi, q))
    return np.array(vals)

# ================= Fig. 2 失效剖面曲线族（单栏 8.5cm） =================
def fig_2():
    style()
    G = load_iridium_graph(24)
    prof_irid = failure_profile_greedy(G, Phi_gcc)
    G_er = nx.erdos_renyi_graph(40, 0.08, seed=0)
    G_sf = nx.barabasi_albert_graph(40, 2, seed=0)
    G_st = nx.star_graph(39)
    profs = [
        ('Iridium (24 sats)', failure_profile_greedy(G, Phi_gcc), '-', 'o', C.ADM),
        ('ER (40, p=0.08)',   failure_profile_greedy(G_er, Phi_gcc), '--', 's', C.TIE),
        ('SF (40, m=2)',      failure_profile_greedy(G_sf, Phi_gcc), '-.', '^', C.ORANGE),
        ('Star (40)',         failure_profile_greedy(G_st, Phi_gcc), ':', 'D', C.GREY),
    ]
    fig, ax = plt.subplots(figsize=(W_HALF * FIG.CM, 5.4 * FIG.CM))
    for lab, p, ls, mk, c in profs:
        q = np.linspace(0, 1, len(p))
        ax.plot(q, p, ls, marker=mk, color=c, lw=1.1, ms=2.8,
                markevery=0.08, label=lab)
    ax.set_xlabel('Removal fraction $q = k/N$')
    ax.set_ylabel('Retention $\\rho_G(q)$')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.0)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    grid_on(ax)
    legend_top(ax, ncol=2)
    fig.tight_layout()
    png, pdf = export(fig, '2_failure_profiles', W_HALF)
    return png, pdf

# ================= Fig. 4 冗余-弹性曲线（双栏 17cm，1×2） =================
def fig_4():
    style()
    G = load_iridium_graph(24)
    prof = failure_profile_greedy(G, Phi_gcc)
    rs = (0, 0.1, 0.2, 0.3, 0.4)
    sp_adm = [('$2(1{-}q)$',       lambda x: 2 * (1 - x)),
              ('$1$',              lambda x: np.ones_like(x)),
              ('$3(1{-}q)^2$',     lambda x: 3 * (1 - x) ** 2),
              ('$1.5\\sqrt{1{-}q}$', lambda x: 1.5 * np.sqrt(1 - x))]
    sp_inc = [('$2q$',     lambda x: 2 * x),
              ('$3q^2$',   lambda x: 3 * x ** 2),
              ('$e^{3q}$', lambda x: np.exp(3 * x))]
    mk_adm = ['o', 's', '^', 'D']
    mk_inc = ['o', 's', '^']

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W_FULL * FIG.CM, 6.0 * FIG.CM))
    for k, (lab, fn) in enumerate(sp_adm):
        a1.plot(rs, redundancy_curve(prof, fn), ls='-', marker=mk_adm[k],
                color=ADM_RAMP[k], lw=1.2, ms=3.2, label=lab)
    a1.set_xlabel('Redundancy $r$')
    a1.set_ylabel('$\\varepsilon_\\varphi(R_r(G))$')
    a1.set_ylim(0.3, 1.05)
    a1.set_xticks([0, 0.1, 0.2, 0.3, 0.4])
    grid_on(a1)
    legend_inside(a1, loc='lower right', fs=7.5, ncol=2)
    panel_label(a1, 'a', desc='Admissible (concave)', color=C.ADM)

    for k, (lab, fn) in enumerate(sp_inc):
        a2.plot(rs, redundancy_curve(prof, fn), ls='--', marker=mk_inc[k],
                color=INC_RAMP[k], lw=1.2, ms=3.2, label=lab)
    a2.set_xlabel('Redundancy $r$')
    a2.set_ylabel('$\\varepsilon_\\varphi(R_r(G))$')
    a2.set_ylim(0.3, 1.05)
    a2.set_xticks([0, 0.1, 0.2, 0.3, 0.4])
    grid_on(a2)
    legend_inside(a2, loc='lower left', fs=7.5, ncol=1)
    panel_label(a2, 'b', desc='Increasing (convex, anomalous)', color=C.INC)

    fig.tight_layout()
    png, pdf = export(fig, '4_redundancy_curves', W_FULL)
    return png, pdf

# ================= Fig. 5 异质敏感性 D1（双栏 17cm，1×3） =================
def fig_5():
    style()
    G = nx.Graph()
    sat, gnd = [0, 1, 2], list(range(3, 12))
    for i in range(3):
        for j in range(i + 1, 3):
            G.add_edge(sat[i], sat[j])
    for gi in gnd:
        G.add_edge(gi, sat[gi % 3])

    def profile_w(weights):
        w = np.array([weights[v] for v in G.nodes()], float)
        total = w.sum()
        prof = [1.0]
        for k in range(1, G.number_of_nodes() + 1):
            w2 = w.copy()
            for _ in range(k):
                w2[np.argmax(w2)] = 0
            prof.append(w2.sum() / total)
        return np.array(prof)

    def eps(prof, phi_fn, M=300):
        N = len(prof) - 1
        q = np.linspace(0, 1, M)
        return np.trapezoid(np.interp(q, np.linspace(0, 1, N + 1), prof) * phi_fn(q), q)

    w_orig = {v: (100.0 if v in sat else 1.0) for v in G.nodes()}
    w_swap = {v: (1.0 if v in sat else 100.0) for v in G.nodes()}
    spectra = [('$\\varphi{=}2(1{-}q)$', lambda x: 2 * (1 - x)),
               ('$\\varphi{=}1$', lambda x: np.ones_like(x)),
               ('$\\varphi{=}2q$', lambda x: 2 * x)]
    e_orig, e_swap = [], []
    for name, fn in spectra:
        po, ps = profile_w(w_orig), profile_w(w_swap)
        e_orig.append(eps(po, fn))
        e_swap.append(eps(ps, fn))

    fig, axs = plt.subplots(1, 3, figsize=(W_FULL * FIG.CM, 5.0 * FIG.CM),
                            gridspec_kw={'wspace': 0.32})
    # (a) 柱状对比
    ax = axs[0]
    x = np.arange(len(spectra))
    width = 0.36
    ax.bar(x - width / 2, e_orig, width, label='Original ($w_{sat}{=}100$, $w_{gnd}{=}1$)',
           color=C.ADM, edgecolor='white', lw=0.5)
    ax.bar(x + width / 2, e_swap, width, label='Cross-type swap',
           color=C.INC, edgecolor='white', lw=0.5)
    for i, (a, b) in enumerate(zip(e_orig, e_swap)):
        ax.annotate(f'$\\Delta={b - a:.2f}$', (i, max(a, b) + 0.03),
                    ha='center', fontsize=8, va='bottom')
    ax.set_xticks(x)
    ax.set_xticklabels([s for s, _ in spectra], fontsize=8.5)
    ax.set_ylabel('Spectral resilience $\\varepsilon_\\varphi$')
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    grid_on(ax, axis='y')
    legend_inside(ax, loc='upper left', fs=7.2)
    panel_label(ax, 'a')

    # (b)(c) 权重扫描
    wscan = []
    with open(os.path.join(DATADIR, 'p2_weight_scan.csv'), encoding='utf-8') as f:
        for r in csv.DictReader(f):
            wscan.append((float(r['ratio']), float(r['delta']), float(r['delta_pct']) * 100))
    ratios = [r for r, _, _ in wscan]
    d_abs = [d for _, d, _ in wscan]
    d_pct = [p for _, _, p in wscan]

    ax = axs[1]
    ax.plot(ratios, d_abs, 'o-', color=C.ADM, lw=1.2, ms=3.2)
    ax.set_xlabel('Weight ratio $w_{\\mathrm{sat}}:w_{\\mathrm{gnd}}$')
    ax.set_ylabel('Absolute $|\\Delta\\varepsilon|$')
    ax.set_xscale('log')
    grid_on(ax)
    panel_label(ax, 'b')

    ax = axs[2]
    ax.plot(ratios, d_pct, 's-', color=C.INC, lw=1.2, ms=3.2)
    ax.set_xlabel('Weight ratio $w_{\\mathrm{sat}}:w_{\\mathrm{gnd}}$')
    ax.set_ylabel('Relative change (%)')
    ax.set_xscale('log')
    grid_on(ax)
    panel_label(ax, 'c')

    fig.tight_layout()
    png, pdf = export(fig, '5_A2_sensitivity', W_FULL)
    return png, pdf

# ================= Fig. 6 19 星座曲率分类热图（双栏 17cm，1×2） =================
def fig_6():
    style()
    rows = []
    with open(os.path.join(DATADIR, 'fig7_data.csv'), encoding='utf-8') as f:
        for r in csv.DictReader(f):
            rows.append(r)
    rows.sort(key=lambda r: int(r['N']))
    names = [r['constellation'] for r in rows]
    spectra_keys = ['decr_linear', 'decr_uniform', 'decr_convex', 'decr_concave',
                    'incr_linear', 'incr_convex', 'incr_exp']
    sp_labels = ['$2(1{-}q)$', '$1$', '$3(1{-}q)^2$',
                 '$1.5\\sqrt{1{-}q}$', '$2q$', '$3q^2$', '$e^{3q}$']
    cmap_map = {'concave': 0, 'convex': 1, 'non-monotone': 2}
    M = np.zeros((len(spectra_keys), len(names)))
    for j, r in enumerate(rows):
        for i, k in enumerate(spectra_keys):
            M[i, j] = cmap_map.get(r[k], 2)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W_FULL * FIG.CM, 6.4 * FIG.CM),
                                 gridspec_kw={'width_ratios': [3, 1.1]})
    cmap = plt.matplotlib.colors.ListedColormap(HEATMAP_3)
    im = a1.imshow(M, aspect='auto', cmap=cmap, vmin=0, vmax=2)
    a1.set_xticks(range(len(names)))
    a1.set_xticklabels(names, rotation=45, fontsize=7.5, ha='right')
    a1.set_yticks(range(len(spectra_keys)))
    a1.set_yticklabels(sp_labels, fontsize=8.5)
    a1.axhline(3.5, color='white', lw=1.3)      # 可容许/递增分隔
    a1.set_xlabel('Constellation')
    panel_label(a1, 'a')
    cbar = fig.colorbar(im, ax=a1, fraction=0.035, ticks=[0, 1, 2], pad=0.02)
    cbar.ax.set_yticklabels(['concave', 'convex', 'non-monotone'], fontsize=7.5)

    match = sum(1 for r in rows if r['discr_match'] == 'True')
    total = len(rows)
    a2.bar(['Match', 'Mismatch'], [match, total - match],
           color=[C.ADM, C.INC], width=0.55, edgecolor='white', lw=0.5)
    a2.set_ylim(0, total * 1.15)
    a2.set_yticks(np.arange(0, total + 1, 2))
    for i, v in enumerate([match, total - match]):
        a2.text(i, v + 0.3, str(v), ha='center', fontsize=9, va='bottom')
    a2.set_ylabel('# constellations')
    a2.tick_params(axis='x', labelsize=8)
    grid_on(a2, axis='y')
    panel_label(a2, 'b')

    fig.tight_layout()
    png, pdf = export(fig, '6_constellations', W_FULL)
    return png, pdf

if __name__ == '__main__':
    ok_all = True
    for fn in (fig_2, fig_4, fig_5, fig_6):
        png, pdf = fn()
        ok, msgs = check_fig(png, pdf)
        print(f"  check: {msgs}")
        ok_all = ok_all and ok
    print('All saved ->', FIGDIR, '/', PDFDIR, '| OK' if ok_all else '| FAIL')
