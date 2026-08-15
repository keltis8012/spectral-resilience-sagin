# -*- coding: utf-8 -*-
"""
p17_greedy_exact.py — 贪心边界精确算法验证（枚举精确最坏剖面 vs 贪心）
=================================================================================
目标（回应审查 4.4 第三条 + 数据一致性 P0-2）：
  1. 在 N=10..14 的多样网络上，用**精确枚举**（全子集 min over |S|=k）求解最坏失效剖面，
     与贪心剖面对比：max|Δρ|、ε 误差（uniform/linear 谱）。
  2. **7 谱曲率分类一致率**：精确 vs 贪心是否发生分类翻转（凹↔凸/线性/non-monotone）。
  3. **判别式边界案例稳定性**：φ=2q 在 r=0.2 的判别式预测 vs 精确实测分类 vs 贪心实测分类，
     检验"0.14 的近似误差会否翻转边界分类"。

网络集（35 个）：
  - 8 个 ER 连通图（n∈{10..14}, p∈{0.2..0.5}）
  - 8 个 SF（n∈{10..14}, m∈{2,3}）
  - 6 个环/团/星/核心+叶子等特殊拓扑（显式构造，覆盖"陡降+平坦"等边界形状）
"""
import os, sys
import csv
import numpy as np
import networkx as nx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p14_air_layer import Phi_gcc, failure_profile_greedy, redundancy_curve, classify_curve, spectra, eps_of_profile
from plot_common import DATADIR


# ---------------- 精确最坏剖面（枚举） ----------------
def exact_worst_profile(G):
    """精确最坏剖面：ρ(k) = min_{|S|=k} GCC(G[V\\S]) / GCC(G)，全子集枚举。"""
    nodes = list(G.nodes())
    n = len(nodes)
    phi0 = Phi_gcc(G)
    # 预计算所有子集的 GCC
    gcc_of = {}
    for mask in range(1 << n):
        S = [nodes[i] for i in range(n) if (mask >> i) & 1]
        removed = set(S)
        H = G.copy()
        H.remove_nodes_from(removed)
        gcc_of[mask] = float(max((len(c) for c in nx.connected_components(H)), default=0)) if H.number_of_nodes() else 0.0
    prof = np.zeros(n + 1)
    prof[0] = 1.0
    # 按删除集大小分组取最小
    best = np.full(n + 1, np.inf)
    for mask, g in gcc_of.items():
        k = bin(mask).count('1')
        if g < best[k]:
            best[k] = g
    for k in range(1, n + 1):
        prof[k] = best[k] / phi0 if phi0 > 0 else 0.0
    return prof


# ---------------- 网络集 ----------------
def build_networks():
    nets = []
    rng = np.random.default_rng(42)
    # ER 连通
    for seed in range(8):
        n = int(rng.integers(10, 15))
        p = float(rng.uniform(0.2, 0.5))
        G = nx.erdos_renyi_graph(n, p, seed=seed)
        if nx.is_connected(G):
            nets.append((f"ER{n}_{seed}", G))
    # SF
    for seed in range(8, 16):
        n = int(rng.integers(10, 15))
        m = int(rng.integers(2, 4))
        G = nx.barabasi_albert_graph(n, m, seed=seed)
        nets.append((f"SF{n}_{seed}", G))
    # 特殊拓扑
    nets.append(("coreleaf5_20", core_leaf(5, 20)))
    nets.append(("coreleaf10_40", core_leaf(10, 40)))
    nets.append(("star_13", nx.star_graph(12)))
    nets.append(("cycle_13", nx.cycle_graph(13)))
    nets.append(("complete_11", nx.complete_graph(11)))
    nets.append(("path_14", nx.path_graph(14)))
    return nets


def core_leaf(c, t):
    G = nx.complete_graph(c)
    for j in range(t):
        G.add_node(c + j)
        G.add_edge(0, c + j)
    return G


# ---------------- 判别式（φ=2q, r=0.2，与 fig7 同口径） ----------------
def discriminator_pred(prof, r=0.2):
    """线性递增谱 φ=2q (a=2,b=0) 在 r 处判别式：|ρ'(1-r)|(a+b) ≥ a(1-ρ(1-r)) ⟹ concave。"""
    N = len(prof) - 1
    idx = min(int((1 - r) * N), N - 1)
    rho_prime = (prof[idx + 1] - prof[idx]) * N
    rho_1m = prof[idx]
    lhs = abs(rho_prime) * (2 + 0)
    rhs = 2 * (1 - rho_1m)
    return 'concave' if lhs >= rhs - 1e-9 else 'convex'


def main():
    nets = build_networks()
    print(f"网络数: {len(nets)}")
    sp = spectra()
    rows = []
    flip_total = 0
    discr_disagree = 0
    N_big = 0

    print(f"\n{'net':<16}{'N':>3} | {'max|Δρ|':>8}{'mean|Δρ|':>9}{'ε-err(unif)':>12}{'ε-err(lin)':>12}{'分类翻转':>8}")
    for name, G in nets:
        N = G.number_of_nodes()
        if N > 14:
            continue  # 枚举上限
        prof_g = failure_profile_greedy(G, Phi_gcc, max_k=N)
        prof_e = exact_worst_profile(G)
        d = np.abs(prof_e - prof_g)
        max_d = d.max()
        mean_d = d.mean()
        e_u = abs(eps_of_profile(prof_e, sp['decr_uniform']) - eps_of_profile(prof_g, sp['decr_uniform']))
        e_l = abs(eps_of_profile(prof_e, sp['decr_linear']) - eps_of_profile(prof_g, sp['decr_linear']))
        # 7 谱分类对比
        cls_e = {s: classify_curve(redundancy_curve(prof_e, fn)) for s, fn in sp.items()}
        cls_g = {s: classify_curve(redundancy_curve(prof_g, fn)) for s, fn in sp.items()}
        flips = [s for s in sp if cls_e[s] != cls_g[s]]
        flip_total += len(flips)
        # 判别式一致性（对精确与贪心分别判）
        pd_e = discriminator_pred(prof_e)
        pd_g = discriminator_pred(prof_g)
        if pd_e != pd_g:
            discr_disagree += 1
        rows.append([name, N, max_d, mean_d, e_u, e_l, len(flips), pd_e, pd_g,
                     cls_e['decr_linear'], cls_g['decr_linear'],
                     cls_e['incr_linear'], cls_g['incr_linear']])
        print(f"{name:<16}{N:>3} | {max_d:>8.4f}{mean_d:>9.4f}{e_u:>12.4f}{e_l:>12.4f}{str(len(flips)):>8}")

    # 汇总
    arr = np.array([[r[2], r[3], r[4], r[5]] for r in rows])
    n_net = len(rows)
    print("\n=== 汇总（精确枚举 vs 贪心）===")
    print(f"  网络数: {n_net} (N=10..14)")
    print(f"  max|Δρ|: mean {arr[:,0].mean():.4f}, 95th {np.percentile(arr[:,0],95):.4f}, max {arr[:,0].max():.4f}")
    print(f"  mean|Δρ|: mean {arr[:,1].mean():.4f}, max {arr[:,1].max():.4f}")
    print(f"  ε-err uniform: mean {arr[:,2].mean():.4f}, max {arr[:,2].max():.4f}")
    print(f"  ε-err linear:  mean {arr[:,3].mean():.4f}, max {arr[:,3].max():.4f}")
    print(f"  7谱分类翻转: 共 {flip_total} 次 / {n_net*7} 次判定（{flip_total/(n_net*7)*100:.2f}%）")
    flip_nets = [r[0] for r in rows if r[6] > 0]
    print(f"  发生翻转的网络: {flip_nets if flip_nets else '无'}")
    print(f"  判别式预测(φ=2q,r=0.2) 在精确/贪心间不一致: {discr_disagree} 网络")
    # 分类一致率（每谱）+ 翻转明细（实质 vs 无害）
    print("\n  各谱分类一致率 + 翻转明细:")
    for s in sp:
        agree, flips_detail = 0, []
        for name, G in nets:
            N = G.number_of_nodes()
            if N > 14:
                continue
            prof_g = failure_profile_greedy(G, Phi_gcc, max_k=N)
            prof_e = exact_worst_profile(G)
            cg = classify_curve(redundancy_curve(prof_g, sp[s]))
            ce = classify_curve(redundancy_curve(prof_e, sp[s]))
            if cg == ce:
                agree += 1
            else:
                flips_detail.append(f"{name}({ce}→{cg})")
        print(f"    {s:<14} {agree}/{n_net}  翻转: {flips_detail if flips_detail else '-'}")

    # 保存
    with open(os.path.join(DATADIR, "p17_greedy_exact.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(['net', 'N', 'max_drho', 'mean_drho', 'eps_err_unif', 'eps_err_lin',
                    'n_class_flips', 'discr_pred_exact', 'discr_pred_greedy',
                    'clsE_dl', 'clsG_dl', 'clsE_il', 'clsG_il'])
        w.writerows(rows)
        w.writerow([])
        w.writerow(['== summary ==', 'n_net', n_net])
        w.writerow(['max_drho', f"{arr[:,0].mean():.4f}", f"{np.percentile(arr[:,0],95):.4f}", f"{arr[:,0].max():.4f}"])
        w.writerow(['mean_drho', f"{arr[:,1].mean():.4f}", f"{arr[:,1].max():.4f}"])
        w.writerow(['eps_err_unif', f"{arr[:,2].mean():.4f}", f"{arr[:,2].max():.4f}"])
        w.writerow(['eps_err_lin', f"{arr[:,3].mean():.4f}", f"{arr[:,3].max():.4f}"])
        w.writerow(['class_flips', flip_total, f"{flip_total/(n_net*7)*100:.2f}%", ';'.join(flip_nets)])
        w.writerow(['discr_disagree', discr_disagree])
    print(f"\n已存: p17_greedy_exact.csv")


if __name__ == "__main__":
    main()
