# -*- coding: utf-8 -*-
"""A3' 在 Φ-B（GCC）下的数值验证: ε(G^{⊔m}) ≥ ε(G) 是否成立？
G^{⊔m} = m 个副本 + 环桥接（副本 i 的桥节点连副本 i+1 的对应节点）。
若普遍成立 → 可给充分条件；若有反例 → A3' 在 Φ-B 下甚至不一致。
"""
import sys, os, numpy as np, networkx as nx
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from f_comm_phi import Phi_gcc, failure_profile_greedy, spectra, redundancy_curve, classify_curve
from p14_air_layer import eps_of_profile

def scaled_graph(G, m):
    """G^{⊔m}: m 副本 + 环桥（每副本取节点0为桥节点）"""
    S = nx.Graph()
    n = G.number_of_nodes()
    nodes = list(G.nodes())
    idx = {v: i for i, v in enumerate(nodes)}
    for c in range(m):
        for (u, v) in G.edges():
            S.add_edge((c, idx[u]), (c, idx[v]))
    for c in range(m):
        c2 = (c + 1) % m
        S.add_edge((c, 0), (c2, 0))   # 桥: 副本 c 的节点 0 连副本 c+1 的节点 0
    return S

rng = np.random.default_rng(42)
nets = {}
# 星 / 路径 / 团 / 环
for i in range(4):
    nets[f'star{i}'] = nx.star_graph(8 + i)
    nets[f'path{i}'] = nx.path_graph(10 + i)
    nets[f'clique{i}'] = nx.complete_graph(6 + i)
    nets[f'cycle{i}'] = nx.cycle_graph(12 + i)
# ER / SF
for i in range(4):
    nets[f'ER{i}'] = nx.erdos_renyi_graph(int(rng.integers(10, 20)), float(rng.uniform(0.15, 0.35)), seed=i)
    nets[f'SF{i}'] = nx.barabasi_albert_graph(int(rng.integers(10, 18)), 2, seed=i)
    nets[f'SW{i}'] = nx.connected_watts_strogatz_graph(int(rng.integers(12, 20)), 4, 0.2, seed=i)

phi_u = lambda x: 2 * (1 - x)
print(f"{'net':<12}{'N':>4} | {'ε(G)':>8}{'ε(G^⊔2)':>9}{'ε(G^⊔3)':>9} | A3' m=2: {'':<5} m=3:")
viol2, viol3 = [], []
for name, G in nets.items():
    N = G.number_of_nodes()
    e1 = eps_of_profile(failure_profile_greedy(G, Phi_gcc, max_k=N), phi_u)
    row = f'{name:<12}{N:>4} | {e1:>8.4f}'
    for m in [2, 3]:
        S = scaled_graph(G, m)
        e = eps_of_profile(failure_profile_greedy(S, Phi_gcc, max_k=S.number_of_nodes()), phi_u)
        row += f'{e:>9.4f}'
        if e < e1 - 1e-6:
            (viol2 if m == 2 else viol3).append(name)
    print(row + f' | {("OK" if name not in viol2 else "VIOL")}')
print()
print('m=2 违反:', viol2 if viol2 else '无')
print('m=3 违反:', viol3 if viol3 else '无')
print('结论: Φ-B(GCC) 下 ε(G^⊔m) ≥ ε(G) 普遍成立' if not viol2 and not viol3 else '发现反例!')
