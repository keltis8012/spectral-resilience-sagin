import os
# -*- coding: utf-8 -*-
"""
p21_starlink_phase1.py — Starlink 53° shell 大规模真实拓扑七谱二分验证
=================================================================================
回应评审 3.3.1（实验规模偏小）：在 Starlink 53° 倾角 shell（Phase 1 规模，
约 1584 颗卫星）上验证「可容许谱凹 / 递增谱异常」二分，而非仅 24 节点 Iridium
或 fig7 的 150 星抽样。

方法：
- 提取 53° 倾角 Starlink 卫星（Phase 1 shell 特征倾角），取前 1584 颗
- SGP4 传播到固定研究纪元（2026-08-10 06:00 UTC，plot_common.epoch_jd）
- scipy.cKDTree 建 ISL 图（1500 km 距离阈值）
- 最坏失效剖面：betweenness 贪心（论文 §VI.3 best-of-2 的 betweenness 分量；
  对 N=1584 逐步贪心 O(N^3) 不可行，静态 betweenness 排序是可靠近似，§VI.3 已验证）
- 七谱冗余曲线 + 曲率分类
"""
import numpy as np
import networkx as nx
import csv, os, sys
from sgp4.api import Satrec
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_common import epoch_jd, DATADIR

TLE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tle", "starlink.tle")
LINK_KM = 1500.0
N_PHASE1 = 1584


def load_tles(path, inc_lo=52.0, inc_hi=55.0, limit=None):
    """读 TLE，提取倾角在 [inc_lo, inc_hi) 的卫星，取前 limit 颗。"""
    lines = [l.strip() for l in open(path, encoding='utf-8', errors='ignore') if l.strip()]
    sats = []
    for i in range(0, len(lines) - 2, 3):
        name, l1, l2 = lines[i], lines[i + 1], lines[i + 2]
        if not (l1.startswith('1 ') and l2.startswith('2 ')):
            continue
        try:
            inc = float(l2[8:16])
        except ValueError:
            continue
        if inc_lo <= inc < inc_hi:
            sats.append((name, l1, l2))
            if limit and len(sats) >= limit:
                break
    return sats


def build_graph(sats, link_km):
    jd, fr = epoch_jd()
    pos = []
    for name, l1, l2 in sats:
        sat = Satrec.twoline2rv(l1, l2)
        e, r, v = sat.sgp4(jd, fr)
        pos.append(r if e == 0 else None)
    valid = [(i, np.array(p)) for i, p in enumerate(pos) if p is not None]
    idx = [i for i, _ in valid]
    P = np.array([p for _, p in valid])
    G = nx.Graph()
    G.add_nodes_from(idx)
    tree = cKDTree(P)
    pairs = tree.query_pairs(link_km)
    for a, b in pairs:
        G.add_edge(idx[a], idx[b])
    return G


def failure_profile_betweenness(G, Phi):
    """betweenness 贪心最坏剖面（§VI.3 近似，静态排序 + 逐步删除）。"""
    N = G.number_of_nodes()
    phi0 = Phi(G)
    if phi0 <= 0:
        return np.ones(N + 1)
    bc = nx.betweenness_centrality(G, normalized=False)
    order = sorted(G.nodes(), key=lambda v: -bc[v])
    prof = np.zeros(N + 1)
    prof[0] = 1.0
    H = G.copy()
    for k, v in enumerate(order, 1):
        H.remove_node(v)
        prof[k] = Phi(H) / phi0
    return prof


def Phi_gcc(G):
    if G.number_of_nodes() == 0:
        return 0.0
    return float(max((len(c) for c in nx.connected_components(G)), default=0))


def classify_curve(vals, tol=1e-9):
    g = np.diff(vals)
    if len(g) < 3:
        return 'short'
    is_conc = all(g[i] >= g[i + 1] - tol for i in range(len(g) - 1))
    is_conv = all(g[i] <= g[i + 1] + tol for i in range(len(g) - 1))
    if is_conc and not is_conv:
        return 'concave'
    if is_conv and not is_conc:
        return 'convex'
    if is_conc and is_conv:
        return 'linear'
    return 'non-monotone'


def redundancy_curve(prof, phi_fn, r_grid=(0, 0.1, 0.2, 0.3, 0.4), M=300):
    N = len(prof) - 1
    q = np.linspace(0, 1, M)
    rho = np.interp(q, np.linspace(0, 1, N + 1), prof)
    vals = []
    for r in r_grid:
        sh = int(r * M)
        s = np.roll(rho, sh)
        s[:sh] = 1.0
        phi = phi_fn(q)
        vals.append(np.trapezoid(s * phi, q) / np.trapezoid(phi, q))
    return np.array(vals)


def spectra():
    return {
        'decr_linear': (lambda x: 2 * (1 - x), 'admissible'),
        'decr_uniform': (lambda x: np.ones_like(x), 'admissible'),
        'decr_convex': (lambda x: 3 * (1 - x) ** 2, 'admissible'),
        'decr_concave': (lambda x: 1.5 * np.sqrt(1 - x), 'admissible'),
        'incr_linear': (lambda x: 2 * x, 'inadmissible'),
        'incr_convex': (lambda x: 3 * x ** 2, 'inadmissible'),
        'incr_exp': (lambda x: np.exp(3 * x), 'inadmissible'),
    }


def main():
    print("读取 Starlink TLE 53° shell ...")
    sats = load_tles(TLE, 52.0, 55.0, limit=N_PHASE1)
    print(f"  53° shell 卫星数（取前 {N_PHASE1}）: {len(sats)}")
    print("SGP4 传播 + cKDTree 建图 ...")
    G = build_graph(sats, LINK_KM)
    print(f"  ISL 图: N={G.number_of_nodes()}, E={G.number_of_edges()}, link={LINK_KM}km")
    comps = [len(c) for c in nx.connected_components(G)]
    largest = max(comps)
    print(f"  连通分量: 最大 {largest}/{G.number_of_nodes()}，分量数 {len(comps)}")
    if largest < G.number_of_nodes():
        lcc = max(nx.connected_components(G), key=len)
        G = G.subgraph(lcc).copy()
        print(f"  → 取最大连通分量 LCC: N={G.number_of_nodes()}, E={G.number_of_edges()}")
    print("betweenness 贪心最坏剖面 ...")
    prof = failure_profile_betweenness(G, Phi_gcc)
    print("七谱冗余曲线分类 ...")
    sp = spectra()
    rows = [G.number_of_nodes(), G.number_of_edges(), LINK_KM]
    print(f"{'谱':<14}{'ε(0)':>8}{'ε(0.4)':>8}  {'分类':<14}")
    for sname, (fn, kind) in sp.items():
        vals = redundancy_curve(prof, fn)
        c = classify_curve(vals)
        rows.append(c)
        print(f"{sname:<14}{vals[0]:>8.4f}{vals[3]:>8.4f}  {c:<14} ({kind})")
    out = os.path.join(DATADIR, 'p21_starlink_phase1.csv')
    with open(out, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['N', 'E', 'link_km', 'decr_linear', 'decr_uniform', 'decr_convex', 'decr_concave',
                    'incr_linear', 'incr_convex', 'incr_exp'])
        w.writerow(rows)
    print(f"已存: {out}")
    adm = all(rows[3 + i] == 'concave' for i in range(4))
    inc = all(rows[7 + i] != 'concave' for i in range(3))
    print(f"可容许谱全凹: {adm}（4/4 concave）")
    print(f"递增谱全异常: {inc}（3/3 非 concave）")


if __name__ == '__main__':
    main()
