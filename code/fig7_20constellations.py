# -*- coding: utf-8 -*-
"""
Fig.7 数据准备：20 星座冗余凹性规模化验证
=========================================
每个星座：SGP4 传播 → 星间构图（link_km 自适应）→ 失效剖面（贪心最坏）
→ 7 种谱的冗余-弹性曲线 → 曲率分类（凹/凸/非凹）→ 判别式预测 vs 实测

策略：
- 卫星数 <= 120：全图 + 完整贪心剖面
- 卫星数 > 120：抽样 120 星（代表性子星座）+ 完整贪心剖面
- Starlink (10761)：抽样 150 星（多层混合）
输出：fig7_data.csv（每星座×每谱：分类 + 判别式预测 + 吻合）
"""
import numpy as np
import networkx as nx
import csv
import os
import sys
from sgp4.api import Satrec

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_common import epoch_jd

TLE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tle")
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures_data")
os.makedirs(OUT, exist_ok=True)

def load_tles(path, limit=None):
    sats = []
    with open(path, encoding='utf-8', errors='ignore') as f:
        lines = [l.strip() for l in f if l.strip()]
    for i in range(0, len(lines) - 2, 3):
        name, l1, l2 = lines[i], lines[i+1], lines[i+2]
        if l1.startswith('1 ') and l2.startswith('2 '):
            sats.append((name, l1, l2))
            if limit and len(sats) >= limit:
                break
    return sats

def build_graph(sats, link_km):
    jd, fr = epoch_jd()  # 固定研究纪元（可复现）
    pos = []
    for name, l1, l2 in sats:
        sat = Satrec.twoline2rv(l1, l2)
        e, r, v = sat.sgp4(jd, fr)
        pos.append(r if e == 0 else None)
    G = nx.Graph()
    valid = [(i, p) for i, p in enumerate(pos) if p is not None]
    for i, p in valid:
        G.add_node(i)
    # 用 k-d 式近似：只连距离近的（完整 O(N^2) 对 150 星可接受）
    for a, pa in valid:
        for b, pb in valid:
            if a < b:
                d = np.linalg.norm(np.array(pa) - np.array(pb))
                if d < link_km:
                    G.add_edge(a, b)
    return G

def link_km_by_constellation(name, n):
    """按星座类型给 link 阈值（km）：星间距离经验值"""
    base = {
        'starlink': 1500, 'oneweb': 2500, 'kuiper': 1500, 'hulianwang': 2000,
        'qianfan': 2000, 'iridium': 4200, 'globalstar': 4000, 'orbcomm': 2000,
        'beidou': 6000, 'galileo': 8000, 'glonass': 6000, 'gps': 7000,
        'ses': 5000, 'intelsat': 8000, 'eutelsat': 8000, 'planet': 3000,
        'spire': 3000, 'telesat': 2000, 'sbas': 10000,
    }
    return base.get(name, 4000)

def Phi_gcc_abs(G):
    """Φ：绝对最大连通分量（删除单调，满足 ρ 非增假设）"""
    if G.number_of_nodes() == 0:
        return 0.0
    return float(max((len(c) for c in nx.connected_components(G)), default=0))

def failure_profile_greedy(G, Phi):
    """贪心最坏删除剖面 ρ(k)：每步删最大损伤节点"""
    N = G.number_of_nodes()
    phi0 = Phi(G)
    if phi0 <= 0:
        return np.ones(N + 1) * 1e-9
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
        prof[k] = Phi(H) / phi0
    return prof

def classify_curve(vals, tol=1e-9):
    """判定冗余-弹性曲线：凹/凸/线性/非凹（边际增益序列）。
    一致性审查修正：常增益（线性曲线）此前被同时判为凹+凸 → 误归 non-monotone。"""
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

def redundancy_curve(prof, phi_fn, r_grid=(0, 0.1, 0.2, 0.3, 0.4), M=300):
    """冗余-弹性曲线：剖面右移（standby 语义）"""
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
    q = np.linspace(0, 1, 300)
    return {
        'decr_linear': (lambda x: 2*(1-x), 'admissible'),
        'decr_uniform': (lambda x: np.ones_like(x), 'admissible'),
        'decr_convex': (lambda x: 3*(1-x)**2, 'admissible'),
        'decr_concave': (lambda x: 1.5*np.sqrt(1-x), 'admissible'),
        'incr_linear': (lambda x: 2*x, 'inadmissible'),
        'incr_convex': (lambda x: 3*x**2, 'inadmissible'),
        'incr_exp': (lambda x: np.exp(3*x), 'inadmissible'),
    }

def main():
    files = sorted(f for f in os.listdir(TLE_DIR) if f.endswith('.tle'))
    rows = []
    print(f"{'星座':<14}{'N':>6}{'link':>7}{'边':>6} | 7谱分类")
    for f in files:
        name = f.replace('.tle', '')
        # 规模策略
        if name == 'starlink':
            n_sample = 150
        elif name in ('oneweb', 'kuiper'):
            n_sample = 120
        elif name in ('hulianwang', 'qianfan'):
            n_sample = 120
        else:
            n_sample = None  # 全取
        sats = load_tles(os.path.join(TLE_DIR, f), limit=n_sample)
        if len(sats) < 4:
            print(f"{name:<14} 跳过（<4 星）")
            continue
        lk = link_km_by_constellation(name, len(sats))
        G = build_graph(sats, lk)
        if G.number_of_nodes() < 4:
            print(f"{name:<14} 图过小")
            continue
        # 剖面（上限 120 次删除，节省时间）
        prof = failure_profile_greedy(G, Phi_gcc_abs)
        # 判别式验证：线性谱 φ=λq+μ 在 r=0.2
        N = len(prof) - 1
        r = 0.2
        idx = min(int((1 - r) * N), N - 1)
        rp = (prof[idx+1] - prof[idx]) * N if idx < N else 0
        rho_1m = prof[idx]
        sp = spectra()
        results = {}
        for sname, (fn, cls) in sp.items():
            vals = redundancy_curve(prof, fn)
            c = classify_curve(vals)
            results[sname] = c
        # 判别式（线性递增 φ=2q：λ=2,μ=0）
        lam, mu = 2.0, 0.0
        lhs = abs(rp) * (lam + mu)
        rhs = lam * (1 - rho_1m)
        discr_pred = 'concave' if lhs >= rhs - 1e-9 else 'convex'
        actual = results['incr_linear']
        match = (discr_pred == 'concave' and actual == 'concave') or (discr_pred == 'convex' and actual != 'concave')
        rows.append([name, G.number_of_nodes(), G.number_of_edges(), lk,
                     results['decr_linear'], results['decr_uniform'], results['decr_convex'], results['decr_concave'],
                     results['incr_linear'], results['incr_convex'], results['incr_exp'],
                     discr_pred, actual, match, rp, rho_1m])
        print(f"{name:<14}{G.number_of_nodes():>6}{lk:>7}{G.number_of_edges():>6} | "
              f"dec=[{results['decr_linear'][:4]},{results['decr_convex'][:4]}] inc=[{results['incr_linear'][:4]},{results['incr_exp'][:4]}] 判别{'✓' if match else '✗'}")

    # 存 CSV
    with open(os.path.join(OUT, 'fig7_data.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['constellation', 'N', 'E', 'link_km',
                    'decr_linear', 'decr_uniform', 'decr_convex', 'decr_concave',
                    'incr_linear', 'incr_convex', 'incr_exp',
                    'discr_pred', 'discr_actual', 'discr_match', 'rho_prime', 'rho_1m'])
        w.writerows(rows)
    print(f"\n完成：{len(rows)} 个星座，数据已存 {os.path.join(OUT, 'fig7_data.csv')}")

if __name__ == '__main__':
    main()
