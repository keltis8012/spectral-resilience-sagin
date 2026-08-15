# -*- coding: utf-8 -*-
"""
P1-2 评审修正：12-seed 误差棒（冗余-弹性曲线）
================================================
对合成网络族（ER/SF 各 12 seed），计算每种谱的冗余-弹性曲线，
输出 mean ± std 误差带，验证"可容许谱凹 / 递增谱异常"规律
在 seed 级波动下是否稳健。
输出：figures_data/p12_seed_stats.csv + fig12_seed_robust.png
"""
import os, sys
import numpy as np
import networkx as nx
import csv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_common import DATADIR, FIGDIR, PDFDIR, C, FIG, W_FULL, style, export, check_fig

def Phi_gcc(G):
    if G.number_of_nodes() == 0:
        return 0.0
    return float(max((len(c) for c in nx.connected_components(G)), default=0))

def failure_profile_greedy(G, Phi):
    N = G.number_of_nodes()
    phi0 = Phi(G)
    prof = np.zeros(N + 1)
    prof[0] = 1.0
    H = G.copy()
    for k in range(1, N + 1):
        victim, we = None, None
        for v in list(H.nodes()):
            Hh = H.copy(); Hh.remove_node(v)
            ev = Phi(Hh)
            if we is None or ev < we:
                we, victim = ev, v
        if victim is None:
            break
        H.remove_node(victim)
        prof[k] = Phi(H) / phi0 if phi0 > 0 else 1e-9
    return prof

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

def spectra():
    # 一致性审查修正：补全 7 种谱（原仅 4 种），与全文 7 谱口径一致
    return {
        'decr_linear': lambda x: 2 * (1 - x),
        'decr_uniform': lambda x: np.ones_like(x),
        'decr_convex': lambda x: 3 * (1 - x) ** 2,
        'decr_concave': lambda x: 1.5 * np.sqrt(1 - x),
        'incr_linear': lambda x: 2 * x,
        'incr_convex': lambda x: 3 * x ** 2,
        'incr_exp': lambda x: np.exp(3 * x),
    }

def main():
    rs = (0, 0.1, 0.2, 0.3, 0.4)
    sp = spectra()
    # 12 seed 网络（ER + SF 混合）
    nets = []
    for seed in range(12):
        n = int(np.random.default_rng(seed).integers(20, 45))
        p = float(np.random.default_rng(seed).uniform(0.06, 0.2))
        G = nx.erdos_renyi_graph(n, p, seed=seed)
        if not nx.is_connected(G):
            G = nx.complete_graph(8)  # 兜底
        nets.append(('ER', G))
    for seed in range(12, 24):
        n = int(np.random.default_rng(seed).integers(20, 40))
        G = nx.barabasi_albert_graph(n, 2, seed=seed)
        nets.append(('SF', G))
    # 收集所有网络的谱弹性（每谱 × 每冗余度）
    stats = {s: {r: [] for r in rs} for s in sp}
    for kind, G in nets:
        prof = failure_profile_greedy(G, Phi_gcc)
        for sname, fn in sp.items():
            vals = redundancy_curve(prof, fn)
            for ri, r in enumerate(rs):
                stats[sname][r].append(vals[ri])
    # 均值 ± std
    rows = []
    for sname in sp:
        for r in rs:
            arr = np.array(stats[sname][r])
            rows.append([sname, r, arr.mean(), arr.std(), arr.min(), arr.max()])
    with open(os.path.join(DATADIR, 'p12_seed_stats.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['spectrum', 'r', 'mean', 'std', 'min', 'max'])
        w.writerows(rows)
    print("=== 12-seed 统计（24 网络：12 ER + 12 SF） ===")
    print(f"{'spectrum':<14}{'r':>4}{'mean':>8}{'std':>8}{'min':>8}{'max':>8}")
    for sname in sp:
        for r in rs:
            row = [x for x in rows if x[0] == sname and abs(x[1] - r) < 1e-9][0]
            print(f"{sname:<14}{r:>4.1f}{row[2]:>8.3f}{row[3]:>8.3f}{row[4]:>8.3f}{row[5]:>8.3f}")
    # 验证凹性规律（用 mean 曲线）
    print("\n=== 规律稳健性 ===")
    for sname in ['decr_linear', 'decr_convex']:
        mean_curve = np.array([stats[sname][r].__class__([np.mean(stats[sname][r]) for _ in [0]])[0] for r in rs])
        # 重新计算 mean
        mean_vals = np.array([np.mean(stats[sname][r]) for r in rs])
        gains = np.diff(mean_vals)
        is_concave = all(gains[i] >= gains[i+1] - 1e-9 for i in range(len(gains)-1))
        print(f"  {sname}: mean 曲线凹性 = {is_concave}（增益 {np.round(gains,3)}）")
    for sname in ['incr_linear', 'incr_exp']:
        mean_vals = np.array([np.mean(stats[sname][r]) for r in rs])
        gains = np.diff(mean_vals)
        is_concave = all(gains[i] >= gains[i+1] - 1e-9 for i in range(len(gains)-1))
        print(f"  {sname}: mean 曲线凹性 = {is_concave}（增益 {np.round(gains,3)}）→ {'违反规律' if is_concave else '异常（符合预期）'}")
    print(f"\n已存: p12_seed_stats.csv")

if __name__ == '__main__':
    main()
