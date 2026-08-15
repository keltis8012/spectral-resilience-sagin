# -*- coding: utf-8 -*-
"""
p18_cap_vector_scale.py — 能力向量大规模扩展（50/100/200 节点 × 5 维）
=================================================================================
回应审查 4.4 第二条：12 节点 toy 网络 → 大规模（50/100/200 节点）、5 维能力向量。

验证项（与 p15 一致，规模放大 4-17×）：
1. A2 分量级敏感性：5 维各自置换的 Δε 符号与幅度（度量分辨"哪个维度是异构关键"）
2. 整向量置换 Δε（含相对百分比）
3. 冗余凹性二分（7 谱）在多维 Φ-A 下保持
4. 权重向量扫描 v_cov 0.2→0.8：Δε 单调递增（结构性敏感）

拓扑：卫星骨干环（+弦）+ 地面挂最近卫星（与 §V-C 同构型的规模放大）。
Φ-A：w(c) = Π_j c_j^{v_j}（5 维 Cobb-Douglas）。
输出：figures_data/p18_cap_vector_scale.csv
"""
import os, sys
import numpy as np
import networkx as nx
import csv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_common import DATADIR
from p15_cap_vector import (w_cd, eps_of_profile, redundancy_curve, classify_curve,
                            spectra, make_vecs)

DIMS5 = ['cov', 'lat', 'en', 'mob', 'sec']


def w_cd5(c, v=None):
    """5 维 Cobb-Douglas 能力指数 w(c) = Π_{j=1..5} c_j^{v_j}。
    注意：p15 的 w_cd 只遍历 4 维 DIMS（sec 不进指数），此处独立实现。"""
    if v is None:
        v = v0_5()
    w = 1.0
    for d in DIMS5:
        w *= max(c[d], 1e-9) ** v[d]
    return w


def build_satgnd(n_sat, n_gnd, seed=7):
    """卫星环 + 弦骨干，地面挂最近卫星（模分配），保持连通。"""
    rng = np.random.default_rng(seed)
    G = nx.Graph()
    for i in range(n_sat):
        G.add_node(i, type='sat')
    # 环
    for i in range(n_sat):
        G.add_edge(i, (i + 1) % n_sat)
    # 弦（每 5 个卫星一条）
    for i in range(0, n_sat, 5):
        j = (i + n_sat // 2) % n_sat
        if i != j and not G.has_edge(i, j):
            G.add_edge(i, j)
    # 地面挂最近卫星（模分配 + 少量随机扰动）
    for g in range(n_gnd):
        node = n_sat + g
        G.add_node(node, type='gnd')
        sat = g % n_sat
        G.add_edge(node, sat)
    return G


def cap_vectors5():
    """5 维能力：覆盖/延迟/能量/机动/安全。卫星高覆盖低时延，地面高能量。"""
    sat = {'cov': 100.0, 'lat': 5.0, 'en': 3.0, 'mob': 1.0, 'sec': 20.0}
    gnd = {'cov': 1.0, 'lat': 20.0, 'en': 50.0, 'mob': 10.0, 'sec': 5.0}
    return sat, gnd


def v0_5():
    return {'cov': 0.4, 'lat': 0.2, 'en': 0.15, 'mob': 0.1, 'sec': 0.15}


def profile_PhiA(vecs, v=None):
    ws = sorted([w_cd5(vecs[node], v) for node in vecs], reverse=True)
    W = sum(ws)
    cum = np.cumsum([0.0] + ws)
    return 1.0 - cum / W


def run_scale(n_sat, n_gnd, seed=7):
    G = build_satgnd(n_sat, n_gnd, seed)
    sat, gnd = cap_vectors5()
    v0 = v0_5()
    phi_lin = lambda x: 2 * (1 - x)
    phi_unif = lambda x: np.ones_like(x)
    sp = spectra()
    N = G.number_of_nodes()

    # ---- A2 ----
    vecs_orig = make_vecs(sat, gnd, G)          # 4 维版本！需要 5 维
    # 覆写：5 维能力向量
    def make_vecs5(swap_comp=None, swap_full=False):
        out = {}
        for node in G.nodes():
            if G.nodes[node]['type'] == 'sat':
                base, other = sat, gnd
            else:
                base, other = gnd, sat
            if swap_full:
                out[node] = dict(other)
            elif swap_comp is not None:
                vv = dict(base)
                vv[swap_comp] = other[swap_comp]
                out[node] = vv
            else:
                out[node] = dict(base)
        return out

    e_orig = eps_of_profile(profile_PhiA(make_vecs5(), v0), phi_lin)
    e_full = eps_of_profile(profile_PhiA(make_vecs5(swap_full=True), v0), phi_lin)
    d_full = e_full - e_orig
    comp_res = {}
    for comp in DIMS5:
        e_c = eps_of_profile(profile_PhiA(make_vecs5(swap_comp=comp), v0), phi_lin)
        comp_res[comp] = e_c - e_orig

    # ---- 冗余二分 ----
    prof_orig = profile_PhiA(make_vecs5(), v0)
    cls = {s: classify_curve(redundancy_curve(prof_orig, fn)) for s, fn in sp.items()}
    adm_ok = all(cls[k] in ('concave', 'linear') for k in
                 ['decr_linear', 'decr_uniform', 'decr_convex', 'decr_concave'])
    inc_bad = any(cls[k] not in ('concave', 'linear') for k in
                  ['incr_linear', 'incr_convex', 'incr_exp'])

    # ---- 权重扫描 ----
    scan = []
    for vc in np.arange(0.2, 0.81, 0.1):
        rem = (1 - vc) / 4
        vl = {'cov': vc, 'lat': rem, 'en': rem, 'mob': rem, 'sec': rem}
        e0 = eps_of_profile(profile_PhiA(make_vecs5(), vl), phi_unif)
        e1 = eps_of_profile(profile_PhiA(make_vecs5(swap_full=True), vl), phi_unif)
        scan.append((vc, e0, e1, e1 - e0, (e1 - e0) / max(e0, 1e-9)))
    mono_scan = all(scan[i][3] <= scan[i + 1][3] + 1e-9 for i in range(len(scan) - 1))

    # ---- 输出 ----
    print(f"\n=== {n_sat} 卫星 + {n_gnd} 地面（N={N}，5 维能力向量）===")
    print(f"  w(sat)={w_cd5(sat, v0):.4f}  w(gnd)={w_cd5(gnd, v0):.4f}  比值={w_cd5(sat, v0)/w_cd5(gnd, v0):.2f}")
    print(f"  A2: ε(orig)={e_orig:.4f}  ε(整向量置换)={e_full:.4f}  Δ={d_full:+.4f} ({d_full/e_orig*100:+.1f}%)")
    for comp in DIMS5:
        print(f"     仅置换 {comp:>3}: Δ={comp_res[comp]:+.4f} ({comp_res[comp]/e_orig*100:+.1f}%)")
    print(f"  冗余二分: 可容许全凹={adm_ok} 递增异常={inc_bad}  "
          f"({cls['decr_linear']}/{cls['decr_uniform']}/{cls['incr_linear']}/{cls['incr_exp']})")
    print(f"  权重扫描 v_cov 0.2→0.8: Δε 单调={mono_scan}  "
          f"Δ(pct) {scan[0][4]*100:+.0f}% → {scan[-1][4]*100:+.0f}%")
    return dict(N=N, e_orig=e_orig, e_full=e_full, d_full=d_full, comp_res=comp_res,
                cls=cls, adm_ok=adm_ok, inc_bad=inc_bad, scan=scan, mono=mono_scan)


def main():
    results = {}
    for (ns, ng) in [(10, 40), (20, 80), (40, 160)]:
        results[f"{ns}+{ng}"] = run_scale(ns, ng)
        print()

    # ---- 规模稳定性汇总 ----
    print("=" * 70)
    print("规模稳定性：分量级 Δε 符号（+ 使弹性升 / − 降）")
    print(f"{'规模':<12}" + "".join(f"{d:>10}" for d in DIMS5) + f"{'整向量':>10}")
    for key, r in results.items():
        row = "".join(f"{r['comp_res'][d] / r['e_orig'] * 100:+9.1f}%" for d in DIMS5)
        print(f"{key:<12}" + row + f"{r['d_full'] / r['e_orig'] * 100:+9.1f}%")

    # ---- 保存 CSV ----
    with open(os.path.join(DATADIR, "p18_cap_vector_scale.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(['== setup ==', 'dim', 'sat', 'gnd', 'v0'])
        for d in DIMS5:
            w.writerow(['dim', d, sat_val(d), gnd_val(d), v0_5()[d]])
        w.writerow(['== scale_A2 ==', 'scale', 'N', 'eps_orig', 'eps_full', 'delta', 'delta_pct'] + DIMS5)
        for key, r in results.items():
            w.writerow(['A2', key, r['N'], f"{r['e_orig']:.6f}", f"{r['e_full']:.6f}",
                        f"{r['d_full']:.6f}", f"{r['d_full']/r['e_orig']*100:.2f}",
                        *[f"{r['comp_res'][d]:.6f}" for d in DIMS5]])
        w.writerow([])
        w.writerow(['== scale_components ==', 'scale', 'comp', 'delta', 'delta_pct'])
        for key, r in results.items():
            for d in DIMS5:
                w.writerow(['comp', key, d, f"{r['comp_res'][d]:.6f}",
                            f"{r['comp_res'][d]/r['e_orig']*100:.2f}"])
        w.writerow([])
        w.writerow(['== scale_redundancy ==', 'scale', 'adm_all_concave', 'inc_anomalous'])
        for key, r in results.items():
            w.writerow(['redundancy', key, r['adm_ok'], r['inc_bad']])
        w.writerow([])
        w.writerow(['== scale_scan ==', 'scale', 'v_cov', 'eps_orig', 'eps_swap', 'delta', 'delta_pct', 'monotone'])
        for key, r in results.items():
            for vc, e0, e1, d, dp in r['scan']:
                w.writerow(['scan', key, f"{vc:.1f}", f"{e0:.6f}", f"{e1:.6f}", f"{d:.6f}", f"{dp*100:.2f}", r['mono']])
    print("\n已存: p18_cap_vector_scale.csv")


def sat_val(d):
    return cap_vectors5()[0][d]


def gnd_val(d):
    return cap_vectors5()[1][d]


if __name__ == "__main__":
    main()
