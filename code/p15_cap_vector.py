# -*- coding: utf-8 -*-
"""
p15_cap_vector.py —— 能力向量实际使用（多维加权 Φ）
====================================================
目标：补上"能力向量仅标量使用"短板——能力 c_i 是 4 维向量
(c_cov, c_lat, c_en, c_mob)，Φ-A 用多维加权（Cobb-Douglas 能力指数）
   w(c) = Π_j c_j^{v_j},  v = (0.5, 0.2, 0.2, 0.1)
Φ(G) = Σ_i w(c_i)   （加性能力类）

验证项：
1. A2 向量语义：type-preserving 同构 → ε 不变；整向量跨型置换 → 敏感
2. **分量级敏感性**（标量做不到的新内容）：只置换 cov / lat / en / mob 单一分量
   → 各分量的 Δε 不同 → 度量能指出"哪个能力维度是异构关键"
3. 冗余凹性二分在多维 Φ-A 下成立（可容许 4 凹 / 递增 3 异常）
4. 权重向量扫描：主导指数 v_cov 从 0.2→0.8，整向量置换 Δε 单调递增 → 结构性敏感

网络：12 节点测试网（3 卫星 + 9 地面，与 §V-C 同构型）
  卫星 c = (100, 5, 3, 1)；地面 c = (1, 20, 50, 10)

输出：figures_data/p15_cap_vector.csv
"""
import os, sys
import numpy as np
import networkx as nx
import csv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_common import DATADIR

# ================= 网络与能力向量 =================
DIMS = ['cov', 'lat', 'en', 'mob']

def build_12net():
    """3 卫星骨干 + 9 地面节点（与 §V-C 同构）"""
    G = nx.Graph()
    for i in range(3):          # 卫星骨干（三角）
        G.add_node(i, type='sat')
    G.add_edges_from([(0, 1), (1, 2), (2, 0)])
    for i in range(3, 12):      # 地面节点挂到最近卫星
        G.add_node(i, type='gnd')
        G.add_edge(i, (i - 3) % 3)
    return G

def cap_vectors():
    """默认能力向量：卫星 vs 地面（覆盖/延迟/能量/机动）"""
    sat = {'cov': 100.0, 'lat': 5.0, 'en': 3.0, 'mob': 1.0}
    gnd = {'cov': 1.0, 'lat': 20.0, 'en': 50.0, 'mob': 10.0}
    return sat, gnd

def w_cd(c, v=None):
    """Cobb-Douglas 能力指数 w(c) = Π c_j^{v_j}"""
    if v is None:
        v = {'cov': 0.5, 'lat': 0.2, 'en': 0.2, 'mob': 0.1}
    w = 1.0
    for d in DIMS:
        w *= max(c[d], 1e-9) ** v[d]
    return w

def Phi_A_vec(G, vecs, v=None, **kw):
    """Φ-A 多维：总加权能力 Σ w(c_i)"""
    return sum(w_cd(vecs[node], v) for node in G.nodes())

# ================= 失效剖面（Φ-A = 排序累积） =================
def profile_PhiA(vecs, v=None, normalize=True):
    """Φ-A 失效剖面 = 最坏情形（先移除最高 w 节点）的累积保持率"""
    ws = sorted([w_cd(vecs[node], v) for node in vecs], reverse=True)
    W = sum(ws)
    if W <= 0:
        return np.ones(len(ws) + 1) * 1e-9
    cum = np.cumsum([0.0] + ws)
    prof = 1.0 - cum / W if normalize else cum
    return prof

def eps_of_profile(prof, phi_fn, M=400):
    N = len(prof) - 1
    q = np.linspace(0, 1, M)
    rho = np.interp(q, np.linspace(0, 1, N + 1), prof)
    phi = phi_fn(q)
    return np.trapezoid(rho * phi, q) / np.trapezoid(phi, q)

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

def classify_curve(vals, tol=1e-9):
    # 一致性审查修正：常增益（线性曲线）此前被同时判为凹+凸 → 误归 non-monotone。
    # 现语义：凹=增益非增（含恒等）；凸=增益非降；两方向皆否=non-monotone。
    gains = np.diff(vals)
    if len(gains) < 3:
        return 'short'
    is_concave = all(gains[i] >= gains[i+1] - tol for i in range(len(gains)-1))
    is_convex = all(gains[i] <= gains[i+1] + tol for i in range(len(gains)-1))
    if is_concave and not is_convex:
        return 'concave'
    if is_convex and not is_concave:
        return 'convex'
    if is_concave and is_convex:
        return 'linear'
    return 'non-monotone'

def spectra():
    return {
        'decr_linear':  lambda x: 2 * (1 - x),
        'decr_uniform': lambda x: np.ones_like(x),
        'decr_convex':  lambda x: 3 * (1 - x) ** 2,
        'decr_concave': lambda x: 1.5 * np.sqrt(1 - x),
        'incr_linear':  lambda x: 2 * x,
        'incr_convex':  lambda x: 3 * x ** 2,
        'incr_exp':     lambda x: np.exp(3 * x),
    }

def make_vecs(sat, gnd, G, swap_comp=None, swap_full=False):
    """构造能力向量分配。swap_comp='cov' 表示仅置换该分量；swap_full 整向量置换"""
    vecs = {}
    for node in G.nodes():
        if G.nodes[node]['type'] == 'sat':
            base, other = sat, gnd
        else:
            base, other = gnd, sat
        if swap_full:
            vecs[node] = dict(other)
        elif swap_comp is not None:
            v = dict(base)
            v[swap_comp] = other[swap_comp]
            vecs[node] = v
        else:
            vecs[node] = dict(base)
    return vecs

def main():
    G = build_12net()
    sat, gnd = cap_vectors()
    v0 = {'cov': 0.5, 'lat': 0.2, 'en': 0.2, 'mob': 0.1}
    phi_lin = lambda x: 2 * (1 - x)
    phi_unif = lambda x: np.ones_like(x)
    sp = spectra()

    # ---- 0) 权重与 Φ0 ----
    w_sat = w_cd(sat, v0); w_gnd = w_cd(gnd, v0)
    print(f"默认能力指数: w(sat) = {w_sat:.4f}, w(gnd) = {w_gnd:.4f}, 比值 = {w_sat/w_gnd:.2f}")

    # ---- 1) A2：同构不变 + 整向量置换 + 分量级置换 ----
    prof_orig = profile_PhiA(make_vecs(sat, gnd, G), v0)
    e_orig = eps_of_profile(prof_orig, phi_lin)
    # 同构（type-preserving relabel：卫星 0↔1、地面 4↔7）
    G2 = G.copy()
    rel = {0: 1, 1: 0, 4: 7, 7: 4}
    G2 = nx.relabel_nodes(G2, rel)
    prof_iso = profile_PhiA(make_vecs(sat, gnd, G2), v0)
    e_iso = eps_of_profile(prof_iso, phi_lin)
    # 整向量置换
    prof_full = profile_PhiA(make_vecs(sat, gnd, G, swap_full=True), v0)
    e_full = eps_of_profile(prof_full, phi_lin)
    d_full = e_full - e_orig
    # 分量级置换
    comp_res = {}
    for comp in DIMS:
        prof_c = profile_PhiA(make_vecs(sat, gnd, G, swap_comp=comp), v0)
        e_c = eps_of_profile(prof_c, phi_lin)
        comp_res[comp] = e_c - e_orig

    print("\n=== A2 能力向量语义（φ=2(1-q)）===")
    print(f"  ε(原始) = {e_orig:.4f}")
    print(f"  ε(同构) = {e_iso:.4f}  |Δ| = {abs(e_iso-e_orig):.2e}  (law-invariance ✓)")
    print(f"  ε(整向量置换) = {e_full:.4f}  Δ = {d_full:+.4f} ({d_full/e_orig*100:+.1f}%)")
    for comp in DIMS:
        print(f"  ε(仅置换 {comp:>3}) = {e_orig+comp_res[comp]:.4f}  Δ = {comp_res[comp]:+.4f} ({comp_res[comp]/e_orig*100:+.1f}%)")

    # ---- 2) 冗余凹性二分（多维 Φ-A）----
    print("\n=== 冗余凹性二分（多维 Φ-A）===")
    cls = {}
    for sname, fn in sp.items():
        vals = redundancy_curve(prof_orig, fn)
        cls[sname] = classify_curve(vals)
        print(f"  {sname:<14}: {cls[sname]}")
    adm_ok = all(cls[k] in ('concave','linear') for k in ['decr_linear','decr_uniform','decr_convex','decr_concave'])
    inc_bad = any(cls[k] != 'concave' for k in ['incr_linear','incr_convex','incr_exp'])
    print(f"  可容许全凹: {adm_ok} | 递增非凹: {inc_bad}")

    # ---- 3) 权重向量扫描：v_cov 0.2→0.8，整向量置换 Δε ----
    print("\n=== 权重向量扫描（整向量置换 Δε vs v_cov）===")
    scan = []
    for vc in np.arange(0.2, 0.81, 0.1):
        vl = {'cov': vc, 'lat': (1-vc)/3, 'en': (1-vc)/3, 'mob': (1-vc)/3}
        p0 = profile_PhiA(make_vecs(sat, gnd, G), vl)
        e0 = eps_of_profile(p0, phi_unif)
        p1 = profile_PhiA(make_vecs(sat, gnd, G, swap_full=True), vl)
        e1 = eps_of_profile(p1, phi_unif)
        scan.append((vc, e0, e1, e1 - e0, (e1 - e0) / max(e0, 1e-9)))
        print(f"  v_cov={vc:.1f}: ε0={e0:.4f} ε1={e1:.4f} Δ={e1-e0:+.4f} ({scan[-1][4]*100:+.1f}%)")
    mono_scan = all(scan[i][3] <= scan[i+1][3] + 1e-9 for i in range(len(scan)-1))
    print(f"  Δε 单调递增: {mono_scan}")

    # ---- 保存 CSV ----
    with open(os.path.join(DATADIR, 'p15_cap_vector.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['== setup ==', 'dim', 'sat_default', 'gnd_default', 'w_sat', 'w_gnd', 'ratio'])
        for d in DIMS:
            w.writerow(['dim', d, sat[d], gnd[d], '', '', ''])
        w.writerow(['weight', 'v0_cov', v0['cov'], 'v0_lat', v0['lat'], 'v0_en', v0['en'], 'v0_mob', v0['mob']])
        w.writerow(['w_index', 'w_sat', f"{w_sat:.6f}", 'w_gnd', f"{w_gnd:.6f}", 'ratio', f"{w_sat/w_gnd:.4f}"])
        w.writerow(['== A2 ==', 'case', 'eps', 'delta', 'delta_pct'])
        w.writerow(['A2', 'orig', f"{e_orig:.6f}", '0', '0'])
        w.writerow(['A2', 'isomorphic', f"{e_iso:.6f}", f"{e_iso-e_orig:.6e}", '0'])
        w.writerow(['A2', 'full_swap', f"{e_full:.6f}", f"{d_full:.6f}", f"{d_full/e_orig*100:.2f}"])
        for comp in DIMS:
            w.writerow(['A2', f'swap_{comp}', f"{e_orig+comp_res[comp]:.6f}",
                        f"{comp_res[comp]:.6f}", f"{comp_res[comp]/e_orig*100:.2f}"])
        w.writerow(['== redundancy ==', 'spectrum', 'r0', 'r0.1', 'r0.2', 'r0.3', 'r0.4', 'class'])
        for sname, fn in sp.items():
            vals = redundancy_curve(prof_orig, fn)
            w.writerow(['curve', sname, *[f"{x:.6f}" for x in vals], cls[sname]])
        w.writerow(['== scan ==', 'v_cov', 'eps_orig', 'eps_swap', 'delta', 'delta_pct'])
        for vc, e0, e1, d, dp in scan:
            w.writerow(['scan', f"{vc:.1f}", f"{e0:.6f}", f"{e1:.6f}", f"{d:.6f}", f"{dp*100:.2f}"])
    print(f"\n已存: p15_cap_vector.csv")

if __name__ == '__main__':
    main()
