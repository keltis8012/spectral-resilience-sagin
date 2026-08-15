# -*- coding: utf-8 -*-
"""
F3 评审修正：min（穷举最坏）vs greedy（贪心近似）误差量化
==========================================================
小网络（N<=10）上穷举所有 k-子集求真最坏剖面 ρ_exact(k)，
与贪心删除剖面 ρ_greedy(k) 对比：
  - 逐 k 点误差（绝对/相对）
  - 谱弹性 ε 的误差（多个谱）
  - 结论：误差上界经验值 + 何时 greedy 失效
输出：paper/05_论文初稿/figures_data/f3_minmax_greedy.csv
"""
import os, sys, csv, itertools
import numpy as np
import networkx as nx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_common import DATADIR

def Phi_gcc(G):
    if G.number_of_nodes() == 0:
        return 0.0
    return float(max((len(c) for c in nx.connected_components(G)), default=0))

def exact_profile(G, Phi, max_k=None):
    """穷举所有 k-子集，取最坏（最小）保持率"""
    N = G.number_of_nodes()
    phi0 = Phi(G)
    prof = np.ones(N + 1)
    nodes = list(G.nodes())
    for k in range(1, N + 1):
        if max_k and k > max_k:
            break
        worst = phi0
        for S in itertools.combinations(nodes, k):
            H = G.copy()
            H.remove_nodes_from(S)
            worst = min(worst, Phi(H))
        prof[k] = worst / phi0 if phi0 > 0 else 1e-9
    return prof

def greedy_profile(G, Phi):
    """贪心最坏删除：每步删最大损伤节点"""
    N = G.number_of_nodes()
    phi0 = Phi(G)
    prof = np.ones(N + 1)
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

def eps_uniform(prof, M=300):
    N = len(prof) - 1
    q = np.linspace(0, 1, M)
    return np.trapezoid(np.interp(q, np.linspace(0, 1, N + 1), prof), q)

def eps_linear(prof, M=300):
    N = len(prof) - 1
    q = np.linspace(0, 1, M)
    phi = 2 * (1 - q)
    return np.trapezoid(np.interp(q, np.linspace(0, 1, N + 1), prof) * phi, q)

def main():
    rng = np.random.default_rng(42)
    rows = []
    print(f"{'net':<10}{'N':>3} | {'max|Δρ|':>8}{'mean|Δρ|':>9}{'max ε-err(unif)':>16}{'max ε-err(lin)':>15}")
    trial = 0
    while len(rows) < 40:   # 收集满 40 个连通小网络（一致性审查修正：原循环 40 次仅得 28 个连通）
        n = int(rng.integers(5, 10))
        p = float(rng.uniform(0.25, 0.6))
        G = nx.erdos_renyi_graph(n, p, seed=int(trial))
        trial += 1
        if not nx.is_connected(G):
            continue
        name = f"ER{n}_{trial - 1}"
        pe = exact_profile(G, Phi_gcc)
        pg = greedy_profile(G, Phi_gcc)
        N = G.number_of_nodes()
        d = np.abs(pe - pg)
        max_d = d.max()
        mean_d = d.mean()
        e_unif = abs(eps_uniform(pe) - eps_uniform(pg))
        e_lin = abs(eps_linear(pe) - eps_linear(pg))
        rows.append([name, N, max_d, mean_d, e_unif, e_lin])
        print(f"{name:<10}{N:>3} | {max_d:>8.4f}{mean_d:>9.4f}{e_unif:>16.4f}{e_lin:>15.4f}")
    # 汇总
    arr = np.array([[r[2], r[3], r[4], r[5]] for r in rows])
    print(f"\n=== 汇总（{len(rows)} 个连通小网络, N=5-9） ===")
    print(f"max|Δρ|   : mean={arr[:,0].mean():.4f}, max={arr[:,0].max():.4f}, 95%={np.percentile(arr[:,0],95):.4f}")
    print(f"mean|Δρ|  : mean={arr[:,1].mean():.4f}, max={arr[:,1].max():.4f}")
    print(f"ε-err(unif): mean={arr[:,2].mean():.4f}, max={arr[:,2].max():.4f}")
    print(f"ε-err(lin) : mean={arr[:,3].mean():.4f}, max={arr[:,3].max():.4f}")
    # 保存
    with open(os.path.join(DATADIR, 'f3_minmax_greedy.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['net', 'N', 'max_abs_diff', 'mean_abs_diff', 'eps_err_uniform', 'eps_err_linear'])
        w.writerows(rows)
    print(f"\n已存: {os.path.join(DATADIR, 'f3_minmax_greedy.csv')}")

if __name__ == '__main__':
    main()
