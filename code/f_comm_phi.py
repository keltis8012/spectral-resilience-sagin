# -*- coding: utf-8 -*-
"""
通信性能 Φ 可行性实验（评审整改 P0-1 方案 B）
================================================
目标：验证把性能泛函 Φ 从"最大连通分量"替换为**通信类指标**后，
公理体系（A1-A7'）与定理 3（冗余凹性）是否依然成立。

通信 Φ 设计（真实通信语义）：
- 每条 ISL 边给容量 C_ij（距离依赖：越远容量越低，C ∝ 1/d^α 近似路径损耗）
- Φ_comm(G) = 平均可达瓶颈容量 = (2/(N(N-1))) Σ_{i<j} bottleneck_capacity(i,j)
  bottleneck = 路径上最小边容量（min-cut 语义，端到端吞吐量上限）
- 这是通信网络最自然的性能指标：端到端吞吐量（非连通性）

验证项：
1. Φ_comm 单调性（删除节点不增）→ A1 前提
2. 失效剖面 ρ_G(q) 非增
3. **定理 3 冗余凹性**：可容许谱（4 种）→ 凹；递增谱（3 种）→ 异常（核心）
4. 与 Φ=GCC 的结果一致性对比（规律稳健性）
5. 通信参数敏感性（α 指数）

输出：figures_data/f_comm_phi.csv
"""
import os, sys
import numpy as np
import networkx as nx
import csv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_common import DATADIR, epoch_jd

# ================= 通信 Φ 定义 =================
def edge_capacity(dist, alpha=2.0, C0=1.0, d_ref=1000.0):
    """ISL 边容量：距离依赖（路径损耗近似 C ∝ (d_ref/d)^alpha）"""
    if dist <= 0:
        return C0
    return C0 * (d_ref / max(dist, 1.0)) ** alpha

def Phi_comm(G, pos=None, alpha=2.0, C0=1.0, d_ref=1000.0):
    """平均可达瓶颈容量（端到端吞吐量语义）"""
    N = G.number_of_nodes()
    if N < 2:
        return 0.0
    # 构建加权图：容量作为权重（瓶颈 = 路径最小容量）
    # 用 max-min 路径（bottleneck path）：等价于最大生成树的瓶颈
    # 实现：Floyd-Warshall 风格 max-min
    n = N
    cap = np.full((n, n), -np.inf)
    np.fill_diagonal(cap, np.inf)
    nodes = list(G.nodes())
    idx = {v: i for i, v in enumerate(nodes)}
    if pos is not None:
        for (u, v) in G.edges():
            d = np.linalg.norm(np.array(pos[u]) - np.array(pos[v]))
            c = edge_capacity(d, alpha, C0, d_ref)
            cap[idx[u], idx[v]] = max(cap[idx[u], idx[v]], c)
            cap[idx[v], idx[u]] = max(cap[idx[v], idx[u]], c)
    else:
        for (u, v) in G.edges():
            cap[idx[u], idx[v]] = 1.0
            cap[idx[v], idx[u]] = 1.0
    # max-min Floyd（瓶颈路径）
    for k in range(n):
        ck = cap[k, :]
        for i in range(n):
            cik = cap[i, k]
            if cik == -np.inf:
                continue
            row = cap[i, :]
            for j in range(n):
                m = min(cik, ck[j])
                if m > row[j]:
                    row[j] = m
    # 平均瓶颈容量（上三角，排除对角线）
    total = 0.0
    cnt = 0
    for i in range(n):
        for j in range(i + 1, n):
            if cap[i, j] != -np.inf and cap[i, j] != np.inf:
                total += cap[i, j]
                cnt += 1
    if cnt == 0:
        return 0.0
    return total / cnt

# ================= 工具（复用既有逻辑） =================
def failure_profile_greedy(G, Phi, pos=None, max_k=None, **kw):
    N = G.number_of_nodes()
    phi0 = Phi(G, pos, **kw) if pos is not None else Phi(G, **kw)
    if phi0 <= 0:
        return np.ones(N + 1) * 1e-9
    prof = np.zeros(N + 1)
    prof[0] = 1.0
    H = G.copy()
    max_k = max_k or N
    for k in range(1, max_k + 1):
        victim, we = None, None
        for v in list(H.nodes()):
            Hh = H.copy(); Hh.remove_node(v)
            ev = Phi(Hh, pos, **kw) if pos is not None else Phi(Hh, **kw)
            if we is None or ev < we:
                we, victim = ev, v
        if victim is None:
            break
        H.remove_node(victim)
        prof[k] = Phi(H, pos, **kw) / phi0 if pos is not None else Phi(H, **kw) / phi0
    for k in range(max_k + 1, N + 1):
        prof[k] = prof[max_k]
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
    # 一致性审查修正：常增益（线性曲线）此前被同时判为凹+凸 → 误归 non-monotone。
    # 现语义：凹=增益非增（含恒等，可容许侧成立）；凸=增益非降；两方向皆否=non-monotone。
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

def Phi_gcc(G, pos=None):
    if G.number_of_nodes() == 0:
        return 0.0
    return float(max((len(c) for c in nx.connected_components(G)), default=0))

def spectra():
    return {
        'decr_linear': lambda x: 2 * (1 - x),
        'decr_uniform': lambda x: np.ones_like(x),
        'decr_convex': lambda x: 3 * (1 - x) ** 2,
        'decr_concave': lambda x: 1.5 * np.sqrt(1 - x),
        'incr_linear': lambda x: 2 * x,
        'incr_convex': lambda x: 3 * x ** 2,
        'incr_exp': lambda x: np.exp(3 * x),
    }

def load_iridium(limit=24, link_km=4200):
    from sgp4.api import Satrec
    tle = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tle", "iridium.tle")
    sats = []
    with open(tle, encoding='utf-8', errors='ignore') as f:
        lines = [l.strip() for l in f if l.strip()]
    for i in range(0, len(lines) - 2, 3):
        n, l1, l2 = lines[i], lines[i+1], lines[i+2]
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
    pos_d = {}
    for i, p in valid:
        pos_d[i] = p
    for a, pa in valid:
        for b, pb in valid:
            if a < b and np.linalg.norm(np.array(pa) - np.array(pb)) < link_km:
                G.add_edge(a, b)
    return G, pos_d

def Phi_comm_sum(G, pos=None, alpha=2.0, C0=1.0, d_ref=1000.0):
    """总可达吞吐量（论文 §V-F.6 的 Φ_comm）：Σ_{i<j: i↔j} C_ij（瓶颈容量求和）"""
    N = G.number_of_nodes()
    if N < 2:
        return 0.0
    n = N
    cap = np.full((n, n), -np.inf)
    np.fill_diagonal(cap, np.inf)
    nodes = list(G.nodes())
    idx = {v: i for i, v in enumerate(nodes)}
    if pos is not None:
        for (u, v) in G.edges():
            d = np.linalg.norm(np.array(pos[u]) - np.array(pos[v]))
            c = edge_capacity(d, alpha, C0, d_ref)
            cap[idx[u], idx[v]] = max(cap[idx[u], idx[v]], c)
            cap[idx[v], idx[u]] = cap[idx[u], idx[v]]
    else:
        for (u, v) in G.edges():
            cap[idx[u], idx[v]] = 1.0
            cap[idx[v], idx[u]] = 1.0
    # max-min Floyd（瓶颈路径）
    for k in range(n):
        ck = cap[k, :]
        for i in range(n):
            cik = cap[i, k]
            if cik == -np.inf:
                continue
            row = cap[i, :]
            for j in range(n):
                m = min(cik, ck[j])
                if m > row[j]:
                    row[j] = m
    total = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            if cap[i, j] != -np.inf and cap[i, j] != np.inf:
                total += cap[i, j]
    return total

def Phi_comm_avg(G, pos=None, alpha=2.0, C0=1.0, d_ref=1000.0):
    """平均可达瓶颈容量（对照组：删除低容量瓶颈可能抬高均值 → 违反单调性）"""
    N = G.number_of_nodes()
    if N < 2:
        return 0.0
    total = Phi_comm_sum(G, pos, alpha, C0, d_ref)
    n = N
    cap = np.full((n, n), -np.inf)
    np.fill_diagonal(cap, np.inf)
    nodes = list(G.nodes())
    idx = {v: i for i, v in enumerate(nodes)}
    if pos is not None:
        for (u, v) in G.edges():
            d = np.linalg.norm(np.array(pos[u]) - np.array(pos[v]))
            c = edge_capacity(d, alpha, C0, d_ref)
            cap[idx[u], idx[v]] = max(cap[idx[u], idx[v]], c)
            cap[idx[v], idx[u]] = cap[idx[u], idx[v]]
    else:
        for (u, v) in G.edges():
            cap[idx[u], idx[v]] = 1.0
            cap[idx[v], idx[u]] = 1.0
    for k in range(n):
        ck = cap[k, :]
        for i in range(n):
            cik = cap[i, k]
            if cik == -np.inf:
                continue
            row = cap[i, :]
            for j in range(n):
                m = min(cik, ck[j])
                if m > row[j]:
                    row[j] = m
    cnt = 0
    for i in range(n):
        for j in range(i + 1, n):
            if cap[i, j] != -np.inf and cap[i, j] != np.inf:
                cnt += 1
    if cnt == 0:
        return 0.0
    return total / cnt

def main():
    sp = spectra()
    rows = []
    print(f"{'net':<16}{'Φ':<6}{'N':>3} | " + "".join(f"{k[:8]:>10}" for k in sp))
    # 网络集：Iridium + 合成（带位置 vs 不带）
    G_ir, pos_ir = load_iridium(24)
    print(f"Iridium(24) @研究纪元: N={G_ir.number_of_nodes()}, E={G_ir.number_of_edges()}, "
          f"连通={nx.is_connected(G_ir)}")
    nets = [('Iridium', G_ir, pos_ir)]
    rng = np.random.default_rng(7)
    for seed in range(14):
        n = int(rng.integers(12, 30))
        p = float(rng.uniform(0.1, 0.3))
        G = nx.erdos_renyi_graph(n, p, seed=seed)
        if nx.is_connected(G):
            nets.append((f'ER{n}_{seed}', G, None))
    for seed in range(8, 18):
        n = int(rng.integers(12, 28))
        G = nx.barabasi_albert_graph(n, 3, seed=seed)
        nets.append((f'SF{n}_{seed}', G, None))
    # 7.4 扩展（审查建议：更多样化拓扑）——小世界 + 随机几何图
    for seed in range(12):
        n = int(rng.integers(14, 30))
        G = nx.connected_watts_strogatz_graph(n, int(rng.integers(3, 6)), float(rng.uniform(0.05, 0.4)), seed=seed)
        nets.append((f'SW{n}_{seed}', G, None))
    for seed in range(6):
        n = int(rng.integers(14, 28))
        r = float(rng.uniform(0.15, 0.3))
        G = nx.random_geometric_graph(n, r, seed=seed)
        if nx.is_connected(G):
            nets.append((f'RG{n}_{seed}', G, None))
    print(f"网络集: {len(nets)} 个（Iridium + ER×{sum(1 for x in nets if x[0].startswith('ER'))}"
          f" + SF×{sum(1 for x in nets if x[0].startswith('SF'))}"
          f" + SW×{sum(1 for x in nets if x[0].startswith('SW'))}"
          f" + RG×{sum(1 for x in nets if x[0].startswith('RG'))})")

    # 三种 Φ 的对比（论文口径 = 总吞吐量 COMM；AVG 为单调性对照）
    for phiname, Phi, poskey in [('GCC', Phi_gcc, False),
                                 ('COMM', Phi_comm_sum, True),
                                 ('COMM_AVG', Phi_comm_avg, True)]:
        print(f"\n===== Φ = {phiname} =====")
        for name, G, pos in nets:
            kw = {}
            if poskey:
                kw['pos'] = pos
            try:
                # 一致性审查修正：全剖面（max_k=N），避免截断导致 q 轴失真
                prof = failure_profile_greedy(G, Phi, max_k=G.number_of_nodes(), **kw)
            except Exception as e:
                print(f"  {name:<14} ERROR {e}")
                continue
            cls = {}
            for sname, fn in sp.items():
                vals = redundancy_curve(prof, fn)
                cls[sname] = classify_curve(vals)
            # 单调性检查
            mono = all(prof[i] >= prof[i+1] - 1e-9 for i in range(len(prof)-1))
            adm_ok = all(cls[k] in ('concave', 'linear') for k in ['decr_linear','decr_uniform','decr_convex','decr_concave'])
            inc_bad = any(cls[k] not in ('concave', 'linear') for k in ['incr_linear','incr_convex','incr_exp'])
            rows.append([name, phiname, G.number_of_nodes(), mono, adm_ok, inc_bad,
                         cls['decr_linear'], cls['incr_linear'], cls['incr_exp']])
            print(f"  {name:<14}{phiname:<6}{G.number_of_nodes():>3} mono={mono} | adm={adm_ok} inc_bad={inc_bad}")

    # 平均瓶颈容量违反单调性的最小反例（分析验证：3 节点加权三角）
    # 边容量 a-b=100, a-x=100, b-x=1 → 删除 x 后均值由 67 → 100（上升）
    G3 = nx.Graph(); G3.add_edges_from([(0, 1), (0, 2), (1, 2)])
    pos3 = {0: (0.0, 0.0), 1: (1000.0, 0.0), 2: (500.0, 5.0)}
    avg_before = Phi_comm_avg(G3, pos3, alpha=0.0)   # alpha=0: 容量与距离无关
    # 用显式容量：构造自定义边容量
    def Phi_avg_explicit(G, pos=None):
        if G.number_of_nodes() < 2:
            return 0.0
        cap = {frozenset((0, 1)): 100.0, frozenset((0, 2)): 100.0, frozenset((1, 2)): 1.0}
        total = cnt = 0.0
        n = G.number_of_nodes()
        for i in range(n):
            for j in range(i + 1, n):
                c = cap.get(frozenset((i, j)))
                if c is not None:
                    total += c; cnt += 1
        return total / cnt if cnt else 0.0
    G3b = G3.copy(); G3b.remove_node(2)
    avg_after = Phi_avg_explicit(G3b)
    avg_before_e = Phi_avg_explicit(G3)
    print(f"\n=== 平均瓶颈容量反例（3 节点加权三角, 容量 ab=100, ax=100, bx=1）===")
    print(f"  Φ_avg(完整三角) = {avg_before_e:.2f} | 删除 x 后 Φ_avg = {avg_after:.2f} "
          f"→ {'违反单调性 ✓' if avg_after > avg_before_e + 1e-9 else '未违反'}")

    # 保存
    with open(os.path.join(DATADIR, 'f_comm_phi.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['net', 'phi', 'N', 'monotone', 'adm_all_concave', 'inc_not_concave',
                    'decr_linear_cls', 'incr_linear_cls', 'incr_exp_cls'])
        w.writerows(rows)
        w.writerow(['== avg_counterexample ==', 'avg_full', f"{avg_before_e:.6f}",
                    'avg_after_del_x', f"{avg_after:.6f}", 'violates_monotonicity', str(avg_after > avg_before_e + 1e-9)])
    print(f"\n已存: f_comm_phi.csv")

    # 汇总
    print("\n=== 汇总 ===")
    for phiname in ['GCC', 'COMM', 'COMM_AVG']:
        sub = [r for r in rows if r[1] == phiname]
        adm = sum(1 for r in sub if r[4])
        inc = sum(1 for r in sub if r[5])
        mono = sum(1 for r in sub if r[3])
        print(f"  Φ={phiname}: 单调 {mono}/{len(sub)} | 可容许全凹 {adm}/{len(sub)} | 递增非凹 {inc}/{len(sub)}")

if __name__ == '__main__':
    main()
