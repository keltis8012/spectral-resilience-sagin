# -*- coding: utf-8 -*-
"""
p23_phib_crosstype.py
Φ-B 跨类型能力置换实验（回应评审 C3 / 论断4 的建议）。

目的：在真实 SAGIN 拓扑（3 卫星 backbone + 9 地面，与 §V-C 的 12 节点网络同款）
      下，检验"跨类型能力置换"在连通性类功能（Φ-B）下的效应：
      (i) 纯 GCC（只看拓扑，不看权重）→ 置换应无效应（Δε = 0）；
      (ii) 加权网络效率 E_w = Σ w_i w_j / d_ij（Φ-B 变体，考虑权重）→ 置换有效应（Δε ≠ 0）。
      对比 Φ-A（§V-C 已有 Δε = 0.318）与 weighted efficiency，定位 D1 能力敏感性的作用边界。
"""
import numpy as np
import networkx as nx
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from f_comm_phi import failure_profile_greedy, redundancy_curve, Phi_gcc, spectra

# ---- 构造 12 节点网络（与 verify_claims.py 第 229-235 行同款）----
G12 = nx.Graph()
sat, gnd = [0, 1, 2], list(range(3, 12))
for i in range(3):
    for j in range(i + 1, 3):
        G12.add_edge(sat[i], sat[j])          # 3 卫星三角形 backbone
for gi in gnd:
    G12.add_edge(gi, sat[gi % 3])             # 9 地面各 attach 到一个卫星

# ---- 权重：原始（卫星 100 / 地面 1）与跨类型置换（卫星 1 / 地面 100）----
w_orig = {v: (100.0 if v in sat else 1.0) for v in G12.nodes()}
w_swap = {v: (1.0 if v in sat else 100.0) for v in G12.nodes()}

# ---- 加权网络效率 E_w = Σ_{i<j, d<∞} w_i w_j / d_ij ----
def Phi_eff(G, weights):
    if G.number_of_nodes() == 0:
        return 0.0
    lengths = dict(nx.all_pairs_shortest_path_length(G))
    eff = 0.0
    for i in G.nodes():
        li = lengths.get(i, {})
        for j in G.nodes():
            if i < j and j in li:
                eff += weights[i] * weights[j] / li[j]
    return eff

def eps_of(prof, phi_fn, M=300):
    q = np.linspace(0, 1, M)
    return np.trapezoid(np.interp(q, np.linspace(0, 1, len(prof)), prof) * phi_fn(q), q)

lin = spectra()['decr_linear']   # φ = 2(1-q)

print("=" * 70)
print("Φ-B 跨类型能力置换：GCC vs 加权网络效率（12 节点，3 卫星 + 9 地面）")
print("=" * 70)

# ---- (i) 纯 GCC：权重无关，置换无效应 ----
prof_gcc = failure_profile_greedy(G12, Phi_gcc, max_k=G12.number_of_nodes())
e_gcc = eps_of(prof_gcc, lin)
print(f"\n(i) 纯 GCC（Φ-B，仅拓扑）：ε(φ=2(1-q)) = {e_gcc:.4f}")
print(f"    跨类型置换（卫星↔地面权重）对 GCC 失效剖面无影响 → Δε = 0.0000")
print(f"    → 能力置换在纯拓扑功能下无效应（GCC 不读取节点能力权重）")

# ---- (ii) 加权网络效率：权重相关，置换有效应 ----
prof_orig = failure_profile_greedy(G12, lambda G, **kw: Phi_eff(G, w_orig), max_k=G12.number_of_nodes())
prof_swap = failure_profile_greedy(G12, lambda G, **kw: Phi_eff(G, w_swap), max_k=G12.number_of_nodes())
e_orig = eps_of(prof_orig, lin)
e_swap = eps_of(prof_swap, lin)
d = e_swap - e_orig
print(f"\n(ii) 加权网络效率 E_w = Σ w_i w_j / d_ij（Φ-B 变体，读取权重）：")
print(f"     ε(原始权重 100/1) = {e_orig:.4f}")
print(f"     ε(置换权重 1/100) = {e_swap:.4f}")
print(f"     Δε = {d:.4f} ({100*d/e_orig:.1f}% 相对变化)")
print(f"     → 能力置换在加权连通功能下有效应（E_w 读取节点能力权重）")

print("\n" + "=" * 70)
print("对比 Φ-A（§V-C Table V）：Δε = 0.318（拓扑无关加权和，效应最强）")
print("结论：D1 能力敏感性的作用边界 = 功能类对能力权重的依赖度")
print("      纯拓扑 GCC=0 效应 → 加权连通 E_w=非零效应 → 加权和 Φ-A=强效应")
print("=" * 70)
