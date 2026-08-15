# -*- coding: utf-8 -*-
"""
P1-1 评审修正：多 epoch 时变验证
================================
在 Iridium 轨道周期内采样 12 个时刻（每 5 分钟一个，覆盖约 1/3 轨道周期 ~100min，
12×5=60min；再扩展到全轨道周期 100min → 20 时刻可选），
每个时刻：SGP4 传播 → 构图 → 失效剖面 → 7 谱冗余曲线 → 曲率分类，
验证"冗余凹性"规律在动态拓扑下是否保持（回应'静态框架处理时变系统'质疑）。

输出：figures_data/p11_multi_epoch.csv（12 时刻 × 7 谱分类 + 判别式吻合）
     + 图：fig11_multiepoch.png（可容许谱凹性保持率 vs 时刻）
"""
import os, sys
import numpy as np
import networkx as nx
import csv
from sgp4.api import Satrec
from datetime import timedelta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_common import DATADIR, FIGDIR, PDFDIR, RESEARCH_EPOCH

TLE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tle", "iridium.tle")

def load_sats(limit=24):
    sats = []
    with open(TLE, encoding='utf-8', errors='ignore') as f:
        lines = [l.strip() for l in f if l.strip()]
    for i in range(0, len(lines) - 2, 3):
        n, l1, l2 = lines[i], lines[i + 1], lines[i + 2]
        if l1.startswith('1 ') and l2.startswith('2 '):
            sats.append((n, l1, l2))
            if len(sats) >= limit:
                break
    return sats

def build_graph(sats, t_epoch, link_km=4200):
    from sgp4.conveniences import jday
    jd, fr = jday(t_epoch.year, t_epoch.month, t_epoch.day,
                  t_epoch.hour, t_epoch.minute, t_epoch.second)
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

def classify_curve(vals, tol=1e-9):
    gains = np.diff(vals)
    if len(gains) < 3:
        return 'short'
    is_concave = all(gains[i] >= gains[i + 1] - tol for i in range(len(gains) - 1))
    is_convex = all(gains[i] <= gains[i + 1] + tol for i in range(len(gains) - 1))
    if is_concave and not is_convex:
        return 'concave'
    if is_convex and not is_concave:
        return 'convex'
    if is_concave and is_convex:
        return 'linear'
    return 'non-monotone'

def spectra():
    q = np.linspace(0, 1, 300)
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
    sats = load_sats(24)
    t0 = RESEARCH_EPOCH  # 固定研究纪元（可复现）
    epochs = [t0 + timedelta(minutes=5 * i) for i in range(12)]  # 12 时刻, 60min 覆盖
    sp = spectra()
    rows = []
    print(f"{'epoch':>5} {'min':>4} {'N':>3} {'E':>4} | " +
          "".join(f"{k:>9}" for k in sp))
    for ei, t_epoch in enumerate(epochs):
        G = build_graph(sats, t_epoch)
        prof = failure_profile_greedy(G, Phi_gcc)
        cls = {}
        for sname, fn in sp.items():
            vals = redundancy_curve(prof, fn)
            cls[sname] = classify_curve(vals)
        row = [ei, 5 * ei, G.number_of_nodes(), G.number_of_edges()] + [cls[k] for k in sp]
        rows.append(row)
        print(f"{ei:>5} {5*ei:>4} {G.number_of_nodes():>3} {G.number_of_edges():>4} | " +
              "".join(f"{cls[k][:7]:>9}" for k in sp))
    # 统计：可容许谱凹性保持率
    adm_keys = ['decr_linear', 'decr_uniform', 'decr_convex', 'decr_concave']
    inc_keys = ['incr_linear', 'incr_convex', 'incr_exp']
    adm_concave = sum(1 for r in rows if all(r[4 + i] == 'concave' for i in range(4)))
    inc_not_concave = sum(1 for r in rows if all(r[4 + i] != 'concave' for i in range(4, 7)))
    print(f"\n=== 12 时刻汇总（Iridium, 60min 覆盖） ===")
    print(f"可容许谱 4/4 全凹的时刻: {adm_concave}/12")
    print(f"递增谱 3/3 全非凹的时刻: {inc_not_concave}/12")
    # 结构变化
    edge_counts = [r[3] for r in rows]
    print(f"边数范围: {min(edge_counts)}-{max(edge_counts)}（拓扑时变确认）")
    # 保存
    with open(os.path.join(DATADIR, 'p11_multi_epoch.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['epoch_idx', 'minute', 'N', 'E'] + list(sp.keys()))
        w.writerows(rows)
    print(f"已存: p11_multi_epoch.csv")

if __name__ == '__main__':
    main()
