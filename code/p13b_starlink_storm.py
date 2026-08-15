# -*- coding: utf-8 -*-
"""
P1-3b 真实故障案例：2022-02-08 Starlink 地磁暴事件验证
======================================================
真实事件：2022-02-08 SpaceX 官方确认，2 月 3 日发射的 49 颗 Starlink 卫星，
次日遭遇 Kp=5 地磁暴（大气阻力升高达 50%），其中多达 40 颗无法升轨而再入烧毁
（40/49 = 81.6% 成片失效）——这是历史上最大规模的单批次星座成片失效。

本脚本用当前 Starlink TLE（10761 颗）模拟该事件的两个关键特征：
  1) 单批次 49 颗卫星（同一轨道面邻近批次）
  2) 成片失效 40 颗（空间聚类——地磁暴按高度/空间相关影响）
对比：成片失效 vs 随机失效 vs 最坏情形 的失效剖面与谱弹性
验证：框架对"相关失效"敏感；随机失效假设低估风险；最坏=安全下界

输出：figures_data/p13b_starlink_storm.csv
"""
import os, sys
import numpy as np
import networkx as nx
import csv
from sgp4.api import Satrec

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_common import DATADIR, epoch_jd

TLE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tle", "starlink.tle")

def load_tles(path, limit):
    sats = []
    with open(path, encoding='utf-8', errors='ignore') as f:
        lines = [l.strip() for l in f if l.strip()]
    for i in range(0, len(lines) - 2, 3):
        name, l1, l2 = lines[i], lines[i+1], lines[i+2]
        if l1.startswith('1 ') and l2.startswith('2 '):
            sats.append((name, l1, l2))
            if len(sats) >= limit:
                break
    return sats

def build_graph_with_altitude(sats, link_km=1500):
    """构建图并返回每颗卫星的轨道高度（km，由 SGP4 瞬时位置推）"""
    jd, fr = epoch_jd()  # 固定研究纪元（可复现）
    pos, alts = [], []
    for name, l1, l2 in sats:
        sat = Satrec.twoline2rv(l1, l2)
        e, r, v = sat.sgp4(jd, fr)
        pos.append(r if e == 0 else None)
        # 轨道高度近似：由 TLE 半长轴推（line2 的字段）
        try:
            # 从 l2 解析轨道根数：n 为平均运动（rev/day），a = (mu/n^2)^(1/3)
            # 简化：直接用 SGP4 返回位置向量模长 - 地球半径（瞬时高度）
            alt = np.linalg.norm(np.array(r)) - 6378.137 if e == 0 else np.nan
        except Exception:
            alt = np.nan
        alts.append(alt)
    G = nx.Graph()
    valid = [(i, p) for i, p in enumerate(pos) if p is not None]
    for i, p in valid:
        G.add_node(i)
    for a, pa in valid:
        for b, pb in valid:
            if a < b:
                d = np.linalg.norm(np.array(pa) - np.array(pb))
                if d < link_km:
                    G.add_edge(a, b)
    return G, alts

def Phi_gcc(G):
    if G.number_of_nodes() == 0:
        return 0.0
    return float(max((len(c) for c in nx.connected_components(G)), default=0))

def profile_with_removal_set(G, Phi, removal_order, k_target):
    """按给定顺序删除 k_target 个节点后的剖面值（0..k_target）"""
    N = G.number_of_nodes()
    phi0 = Phi(G)
    prof = np.ones(N + 1)
    H = G.copy()
    for k in range(1, k_target + 1):
        if k - 1 < len(removal_order):
            v = removal_order[k - 1]
            if v in H:
                H.remove_node(v)
        prof[k] = Phi(H) / phi0 if phi0 > 0 else 1e-9
    return prof

def worst_case_profile(G, Phi, max_k):
    """贪心最坏剖面（前 max_k 步）"""
    N = G.number_of_nodes()
    phi0 = Phi(G)
    prof = np.ones(N + 1)
    H = G.copy()
    for k in range(1, max_k + 1):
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

def spectral_resilience(prof, M=300):
    N = len(prof) - 1
    q = np.linspace(0, 1, M)
    return np.trapezoid(np.interp(q, np.linspace(0, 1, N + 1), prof), q)

def main():
    # 全部加载后选轨道高度最低的 49 颗作为"低轨部署批次"
    # （2022-02 事件：49 颗部署于 ~210km 低轨，磁暴使阻力+50% → 40 颗无法升轨再入）
    all_sats = load_tles(TLE, 300)   # 先取前 300 颗候选
    jd, fr = epoch_jd()  # 固定研究纪元（可复现）
    cand = []
    for idx, (name, l1, l2) in enumerate(all_sats):
        sat = Satrec.twoline2rv(l1, l2)
        e, r, v = sat.sgp4(jd, fr)
        if e == 0:
            alt = np.linalg.norm(np.array(r)) - 6378.137
            cand.append((alt, idx, (name, l1, l2)))
    cand.sort(key=lambda x: x[0])  # 按高度升序
    batch49 = [c[2] for c in cand[:49]]  # 最低 49 颗（低轨部署批次）
    sats = batch49
    G, alts = build_graph_with_altitude(sats, link_km=1500)
    N = G.number_of_nodes()
    nodes = list(G.nodes())
    print(f"Starlink low-orbit batch (49): N={N}, E={G.number_of_edges()}")

    k_event = 40  # 40/49 成片失效（真实事件）
    q_real = k_event / N

    # 场景 1：随机失效（3-seed 平均，全 49 步）
    rng = np.random.default_rng(2022)
    prof_random = np.zeros(N + 1)
    for s in range(3):
        order = list(nodes); rng.shuffle(order)
        prof_random += profile_with_removal_set(G, Phi_gcc, order, N)
    prof_random /= 3

    # 场景 2：地磁暴成片失效（2022-02 真实机制——同批次低轨卫星成片失效）
    # 模拟：删除该批次中轨道高度最低的 k 颗（受大气阻力影响最大者先失效），全 49 步
    alt_sorted = sorted(nodes, key=lambda v: alts[v] if not np.isnan(alts[v]) else 1e9)
    order_storm = alt_sorted[:N]
    prof_storm = profile_with_removal_set(G, Phi_gcc, order_storm, N)
    print(f"  批次轨道高度范围: {min(alts):.0f}-{max(alts):.0f} km（低轨失效阈值内）")

    # 场景 3：最坏情形（贪心，全 49 步）
    prof_worst = worst_case_profile(G, Phi_gcc, N)

    # 谱弹性：全范围 q∈[0,1]（与全文口径一致）
    eps = {k: spectral_resilience(prof)
           for k, prof in [('random', prof_random), ('storm', prof_storm), ('worst', prof_worst)]}

    print(f"\n真实事件：2022-02-08 地磁暴，49 颗中 40 颗失效 (q={q_real:.3f})")
    print(f"=== 谱弹性（均匀谱，全范围 q∈[0,1]） ===")
    for k, v in eps.items():
        print(f"  {k:<8}: ε = {v:.4f}")
    print(f"  最坏情形是安全下界（ε 最小）: {min(eps.values()) == eps['worst']}")
    print(f"  随机失效 vs 最坏差距: {(eps['random']/eps['worst']-1)*100:.1f}%")
    print(f"  磁暴失效 vs 最坏差距: {(eps['storm']/eps['worst']-1)*100:.1f}%")
    # 事件点 q=40/49 保持率
    print(f"  事件点 q={q_real:.3f} 保持率: worst={prof_worst[k_event]:.3f} "
          f"random={prof_random[k_event]:.3f} storm={prof_storm[k_event]:.3f}")

    # 保存（全范围剖面）
    rows = []
    for k, p in [('random', prof_random), ('storm', prof_storm), ('worst', prof_worst)]:
        for i in range(N + 1):
            rows.append([k, i, i / N, p[i]])
    with open(os.path.join(DATADIR, 'p13b_starlink_storm.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['scenario', 'k', 'q', 'retention'])
        w.writerows(rows)
    print(f"\n已存: p13b_starlink_storm.csv")

if __name__ == '__main__':
    main()
