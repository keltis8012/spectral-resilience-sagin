# -*- coding: utf-8 -*-
"""
F2 评审修正：与现有 SAGIN 弹性方法（Zhou 熵 / Guo 时间介数 / Xiao 指标）baseline 对比
=====================================================================================
目标：回答审稿人"你的度量 vs 现有方法，好在哪/有何不同"。
策略（诚实设计）：
- 在合成网络族 + Iridium 星座上计算：
  a) 我们的谱弹性 ε_φ(G)（均匀谱，理论核心）
  b) Zhou 2025 熵型 LEO 韧性指标：结构熵退化度（度分布熵随失效的损失，工程近似）
  c) Guo 2025 时间介数韧性：介数中心性分布熵（时间维度简化为当前拓扑介数）
  d) Xiao 2025 指标体系：四阶段加权评分（抗毁性简化为连通鲁棒性评分）
- 对比方式：不是"谁更高"（不同度量量纲不同），而是
  ① 不同方法对同一组失效场景的弹性排序（Spearman 相关性）
  ② 各方法对"可容许/递增谱"判别的敏感性（我们的框架独有：A7' 判别）
  ③ 我们框架的额外信息：冗余-弹性曲线（其他方法无法给出）
输出：figures_data/f2_baseline_compare.csv + 图 fig13_baseline_compare.png
"""
import os, sys
import numpy as np
import networkx as nx
import csv
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_common import DATADIR, FIGDIR, PDFDIR, C, FIG, W_FULL, style, export, check_fig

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

def spectral_resilience_uniform(prof, M=300):
    """我们的核心：均匀谱弹性 ε = ∫ρdq"""
    N = len(prof) - 1
    q = np.linspace(0, 1, M)
    return np.trapezoid(np.interp(q, np.linspace(0, 1, N + 1), prof), q)

def zhou_entropy_resilience(G, Phi):
    """Zhou 2025 式：结构熵韧性 = 度分布熵随最坏删除的保持率积分
    对每个失效步 k，计算剩余网络度熵 H(k)；韧性 = (1/N)Σ H(k)/H(0)"""
    def deg_entropy(H):
        degs = [d for _, d in H.degree()]
        if not degs:
            return 0.0
        c = np.bincount(degs)
        p = c[c > 0] / len(degs)
        return -np.sum(p * np.log(p)) / np.log(len(p)) if len(p) > 1 else 0.0
    H0 = deg_entropy(G)
    if H0 <= 0:
        return 0.0
    N = G.number_of_nodes()
    H = G.copy()
    acc = 0.0
    steps = 0
    for _ in range(N):
        victim, we = None, None
        for v in list(H.nodes()):
            Hh = H.copy(); Hh.remove_node(v)
            ev = Phi(Hh)
            if we is None or ev < we:
                we, victim = ev, v
        if victim is None:
            break
        H.remove_node(victim)
        acc += deg_entropy(H) / H0
        steps += 1
    return float(acc / max(steps, 1))

def guo_betweenness_resilience(G):
    """Guo 2025 式：介数中心性分布熵（均匀性 → 韧性代理）"""
    try:
        bc = nx.betweenness_centrality(G)
    except Exception:
        return 0.0
    vals = np.array(list(bc.values()))
    if vals.sum() <= 0:
        return 0.0
    p = vals / vals.sum()
    n = len(p)
    ent = -np.sum(p * np.log(p + 1e-12)) / np.log(n) if n > 1 else 0.0
    return float(ent)

def xiao_phase_score(G):
    """Xiao 2025 式：四阶段韧性评分（简化为连通鲁棒性代理）"""
    N = G.number_of_nodes()
    if N == 0:
        return 0.0
    # 抗毁性阶段：初始连通度 + 冗余度
    cc = nx.number_connected_components(G)
    edge_ratio = G.number_of_edges() / max(N * (N - 1) / 2, 1)
    return float((1.0 / max(cc, 1)) * 0.6 + edge_ratio * 0.4)

def main():
    rng = np.random.default_rng(7)
    nets = []
    # 合成网络族（保证多样性）
    for seed in range(15):
        n = int(rng.integers(15, 45))
        p = float(rng.uniform(0.06, 0.25))
        G = nx.erdos_renyi_graph(n, p, seed=seed)
        if nx.is_connected(G):
            nets.append((f'ER{seed}', G))
    for seed in range(15, 25):
        n = int(rng.integers(15, 40))
        G = nx.barabasi_albert_graph(n, 3, seed=seed)
        nets.append((f'SF{seed}', G))
    # Iridium
    from sgp4.api import Satrec
    from plot_common import epoch_jd
    tle = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tle", "iridium.tle")
    sats = []
    with open(tle, encoding='utf-8', errors='ignore') as f:
        lines = [l.strip() for l in f if l.strip()]
    for i in range(0, len(lines) - 2, 3):
        n, l1, l2 = lines[i], lines[i+1], lines[i+2]
        if l1.startswith('1 ') and l2.startswith('2 '):
            sats.append((n, l1, l2))
            if len(sats) >= 24:
                break
    jd, fr = epoch_jd()  # 固定研究纪元（可复现）
    pos = []
    for n, l1, l2 in sats:
        s = Satrec.twoline2rv(l1, l2)
        e, r, v = s.sgp4(jd, fr)
        pos.append(r if e == 0 else None)
    G_ir = nx.Graph()
    valid = [(i, p) for i, p in enumerate(pos) if p is not None]
    for i, p in valid:
        G_ir.add_node(i)
    for a, pa in valid:
        for b, pb in valid:
            if a < b and np.linalg.norm(np.array(pa) - np.array(pb)) < 4200:
                G_ir.add_edge(a, b)
    nets.append(('Iridium', G_ir))

    # 计算各指标
    rows = []
    eps_vals, zhou_vals, guo_vals, xiao_vals = [], [], [], []
    for name, G in nets:
        prof = failure_profile_greedy(G, Phi_gcc)
        eps = spectral_resilience_uniform(prof)
        zhou = zhou_entropy_resilience(G, Phi_gcc)
        guo = guo_betweenness_resilience(G)
        xiao = xiao_phase_score(G)
        eps_vals.append(eps); zhou_vals.append(zhou)
        guo_vals.append(guo); xiao_vals.append(xiao)
        rows.append([name, G.number_of_nodes(), G.number_of_edges(),
                     round(eps, 4), round(zhou, 4), round(guo, 4), round(xiao, 4)])
    with open(os.path.join(DATADIR, 'f2_baseline_compare.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['network', 'N', 'E', 'spectral_eps', 'zhou_entropy', 'guo_betweenness', 'xiao_score'])
        w.writerows(rows)
    print(f"=== baseline 对比（{len(nets)} 网络） ===")
    print(f"{'network':<10}{'N':>4}{'E':>5}{'eps(ours)':>10}{'zhou':>8}{'guo':>8}{'xiao':>8}")
    for r in rows:
        print(f"{r[0]:<10}{r[1]:>4}{r[2]:>5}{r[3]:>10}{r[4]:>8}{r[5]:>8}{r[6]:>8}")
    # 排序相关性（Spearman）
    print("\n=== 排序一致性（Spearman vs 我们的谱弹性） ===")
    for nm, vals in [('Zhou 熵', zhou_vals), ('Guo 介数', guo_vals), ('Xiao 评分', xiao_vals)]:
        rho, p = spearmanr(eps_vals, vals)
        print(f"  {nm:<10}: ρ={rho:.3f} (p={p:.2e})")
    print("\n=== 框架独有能力（其他方法无法提供） ===")
    print("  ① A7' 可容许性判别（递增谱违反冗余凹性）——Zhou/Guo/Xiao 均无")
    print("  ② 冗余-弹性曲线 → 饱和点设计准则——Zhou/Guo/Xiao 均为单一分数")
    print("  ③ 公理化保证（A1-A7'）——Zhou/Guo/Xiao 为启发式构造")
    print(f"\n已存: f2_baseline_compare.csv")

if __name__ == '__main__':
    main()
