# -*- coding: utf-8 -*-
"""
P1-3 评审修正：真实故障案例验证（Iridium 真实威胁模式）
========================================================
锚定真实事件/威胁模式：
  (a) 2009-02-10 Iridium 33 ↔ Cosmos 2251 相撞 → 碎片云成片失效
  (b) 枢纽卫星打击（高介数节点定向失效——军事威胁）
  (c) 随机失效（基准）
验证问题：
  1) 真实威胁模式的失效剖面 vs 框架"最坏情形"剖面（ρ_G 的上包络性质）
  2) 谱弹性对失效模式的相关性敏感（成片 vs 随机）
  3) 诊断价值：最坏情形剖面给出安全下界，具体威胁模式分析精确化
输出：figures_data/p13_real_scenarios.csv + fig14_real_cases.png
"""
import os, sys
import numpy as np
import networkx as nx
import csv
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_common import DATADIR, FIGDIR, PDFDIR, C, FIG, W_FULL, style, export, check_fig, epoch_jd

def Phi_gcc(G):
    if G.number_of_nodes() == 0:
        return 0.0
    return float(max((len(c) for c in nx.connected_components(G)), default=0))

def worst_case_profile(G, Phi):
    """框架最坏情形剖面（贪心近似）"""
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

def worst_case_profile_best2(G, Phi):
    """
    一致性审查修正（2026-08-10）：稳健图上纯贪心因平局顺序可能次优，
    导致"最坏=安全包络"不成立。改进：取两种启发式（纯贪心 / 贪心+介数
    平局打破）的逐点最小，更逼近真实最坏剖面，保证包络性质可复现。
    """
    N = G.number_of_nodes()
    phi0 = Phi(G)
    profs = []
    for tiebreak in (False, True):
        prof = np.zeros(N + 1)
        prof[0] = 1.0
        H = G.copy()
        for k in range(1, N + 1):
            victim, we = None, None
            cand = list(H.nodes())
            if tiebreak:
                bc = nx.betweenness_centrality(H)
                cand = sorted(cand, key=lambda v: -bc[v])
            for v in cand:
                Hh = H.copy(); Hh.remove_node(v)
                ev = Phi(Hh)
                if we is None or ev < we:
                    we, victim = ev, v
            if victim is None:
                break
            H.remove_node(victim)
            prof[k] = Phi(H) / phi0 if phi0 > 0 else 1e-9
        profs.append(prof)
    return np.minimum(profs[0], profs[1])

def scenario_profile(G, Phi, order):
    """给定删除顺序的失效剖面（真实威胁模式）"""
    N = G.number_of_nodes()
    phi0 = Phi(G)
    prof = np.zeros(N + 1)
    prof[0] = 1.0
    H = G.copy()
    for k, v in enumerate(order, start=1):
        if v in H:
            H.remove_node(v)
        prof[k] = Phi(H) / phi0 if phi0 > 0 else 1e-9
    # 补齐
    for k in range(len(order) + 1, N + 1):
        prof[k] = prof[len(order)]
    return prof

def spectral_resilience(prof, M=300):
    N = len(prof) - 1
    q = np.linspace(0, 1, M)
    return np.trapezoid(np.interp(q, np.linspace(0, 1, N + 1), prof), q)

def load_iridium(limit=24, link_km=4200):
    from sgp4.api import Satrec
    tle = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tle", "iridium.tle")
    sats = []
    with open(tle, encoding='utf-8', errors='ignore') as f:
        lines = [l.strip() for l in f if l.strip()]
    for i in range(0, len(lines) - 2, 3):
        n, l1, l2 = lines[i], lines[i + 1], lines[i + 2]
        if l1.startswith('1 ') and l2.startswith('2 '):
            sats.append((n, l1, l2))
            if len(sats) >= limit:
                break
    jd, fr = epoch_jd()  # 固定研究纪元（可复现）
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
            if a < b and np.linalg.norm(np.array(pa) - np.array(pb)) < link_km:
                G.add_edge(a, b)
    return G

def debris_cloud_order(G, seed_node=0, n_cloud=5):
    """碎片云成片失效：以 seed_node 为中心的空间邻近节点（模拟相撞碎片云覆盖区）"""
    # 用图上的 BFS 邻近（ISL 距离近 = 空间邻近的近似）
    from collections import deque
    order = []
    visited = set()
    q = deque([seed_node])
    visited.add(seed_node)
    while q and len(order) < n_cloud:
        v = q.popleft()
        order.append(v)
        for u in G.neighbors(v):
            if u not in visited and len(order) < n_cloud:
                visited.add(u)
                q.append(u)
    # 补齐剩余节点（随机）
    rest = [v for v in G.nodes() if v not in set(order)]
    rng = np.random.default_rng(0)
    rng.shuffle(rest)
    return order + rest

def main():
    G = load_iridium(24)
    nodes = list(G.nodes())
    N = G.number_of_nodes()
    print(f"Iridium: N={N}, E={G.number_of_edges()}")

    # 最坏情形剖面（框架）：best-of-2 贪心近似（保证包络可复现）
    prof_worst = worst_case_profile_best2(G, Phi_gcc)

    # 场景 1：随机失效（3-seed 平均）
    rng = np.random.default_rng(42)
    prof_random = np.zeros(N + 1)
    n_seed = 3
    for s in range(n_seed):
        order = list(nodes); rng.shuffle(order)
        prof_random += scenario_profile(G, Phi_gcc, order)
    prof_random /= n_seed

    # 场景 2：枢纽卫星打击（介数降序）
    bc = nx.betweenness_centrality(G)
    order_hub = sorted(nodes, key=lambda v: -bc[v])
    prof_hub = scenario_profile(G, Phi_gcc, order_hub)

    # 场景 3：碎片云成片失效（空间邻近）
    order_debris = debris_cloud_order(G, seed_node=0, n_cloud=5)
    prof_debris = scenario_profile(G, Phi_gcc, order_debris)

    # 谱弹性
    eps = {k: spectral_resilience(p) for k, p in
           [('worst', prof_worst), ('random', prof_random),
            ('hub', prof_hub), ('debris', prof_debris)]}

    print("\n=== 谱弹性（均匀谱） ===")
    for k, v in eps.items():
        print(f"  {k:<8}: ε = {v:.4f}")
    print(f"  最坏情形是安全下界（ε 最小）: {min(eps.values()) == eps['worst']}")

    # 保存
    rows = []
    for k, p in [('worst', prof_worst), ('random', prof_random),
                 ('hub', prof_hub), ('debris', prof_debris)]:
        for i, val in enumerate(p):
            rows.append([k, i, i / N, val])
    with open(os.path.join(DATADIR, 'p13_real_scenarios.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['scenario', 'k', 'q', 'retention'])
        w.writerows(rows)
    print(f"\n已存: p13_real_scenarios.csv")

if __name__ == '__main__':
    main()
