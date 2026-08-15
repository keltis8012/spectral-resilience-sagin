# -*- coding: utf-8 -*-
"""
第二轮评审问题 2：A2 异质敏感性 vs 权重比扫描
=============================================
验证：跨类型置换的弹性变化是否只由 100:1 极端权重造成？
对权重比 w_sat:w_gnd ∈ {2, 5, 10, 20, 50, 100, 200, 500} 扫描，
观察跨类型置换 Δε 的演化——若 Δε 随权重比单调增长且在小比值下已显著，
则敏感性是 Φ 对 w(c_i) 非线性的结构性后果，而非数字假象。
输出：figures_data/p2_weight_scan.csv + Fig.15（可并入 Fig.4 附录或独立小图）
"""
import os, sys
import numpy as np
import networkx as nx
import csv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_common import DATADIR

def build_hetero_net():
    G = nx.Graph()
    sat, gnd = [0, 1, 2], list(range(3, 12))
    for i in range(3):
        for j in range(i + 1, 3):
            G.add_edge(sat[i], sat[j])
    for gi in gnd:
        G.add_edge(gi, sat[gi % 3])
    return G, sat

def profile_w(G, weights):
    w = np.array([weights[v] for v in G.nodes()], float)
    total = w.sum()
    prof = [1.0]
    for k in range(1, G.number_of_nodes() + 1):
        w2 = w.copy()
        for _ in range(k):
            w2[np.argmax(w2)] = 0
        prof.append(w2.sum() / total)
    return np.array(prof)

def eps(prof, M=300):
    N = len(prof) - 1
    q = np.linspace(0, 1, M)
    return np.trapezoid(np.interp(q, np.linspace(0, 1, N + 1), prof), q)

def main():
    G, sat = build_hetero_net()
    ratios = [2, 5, 10, 20, 50, 100, 200, 500]
    rows = []
    print(f"{'ratio':>6}{'eps_orig':>10}{'eps_swap':>10}{'delta':>10}{'delta_pct':>10}")
    for r in ratios:
        w_orig = {v: (float(r) if v in sat else 1.0) for v in G.nodes()}
        w_swap = {v: (1.0 if v in sat else float(r)) for v in G.nodes()}
        e0 = eps(profile_w(G, w_orig))
        e1 = eps(profile_w(G, w_swap))
        d = abs(e1 - e0)
        rows.append([r, e0, e1, d, d / e0])
        print(f"{r:>6}{e0:>10.4f}{e1:>10.4f}{d:>10.4f}{d/e0:>10.1%}")
    with open(os.path.join(DATADIR, 'p2_weight_scan.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['ratio', 'eps_orig', 'eps_swap', 'delta', 'delta_pct'])
        w.writerows(rows)
    print(f"\n已存: p2_weight_scan.csv")

if __name__ == '__main__':
    main()
