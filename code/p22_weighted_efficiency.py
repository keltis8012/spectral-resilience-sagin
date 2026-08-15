"""
p22_weighted_efficiency.py
评审 M4 补充实验：非 GCC 的 admissible functional（加权效率）下 A4 判别性验证。

目的：回应"所有实验仅用 Φ-B（GCC），未测试其他 admissible functional"的质疑。
验证：对 Iridium 24 节点，用加权效率（weighted efficiency）作为性能泛函，
      七谱二分仍成立——可容许谱(4)冗余曲线凹、递增谱(3)非凹，与 GCC 结论一致。

加权效率 E_w(G) = Σ_{i≠j, d_ij<∞} w_i w_j / d_ij（d_ij 最短路径距离，w 节点能力权重）。
admissible 性：(i) 非负；(ii) Φ(∅)=0；(iii) 节点删除下非增（删节点不增加任何 1/d_ij）。
"""
import numpy as np
import networkx as nx
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from f_comm_phi import load_iridium, failure_profile_greedy, redundancy_curve, classify_curve, spectra, Phi_gcc

def make_weights(G, scheme='tiered', seed=7):
    """给节点分配异质能力权重（可复现）。"""
    rng = np.random.default_rng(seed)
    nodes = sorted(G.nodes())
    N = len(nodes)
    if scheme == 'tiered':
        # 三档异构：前 1/3 权重 3、中 1/3 权重 2、后 1/3 权重 1（体现 SAGIN 异构能力）
        w = {}
        for i, v in enumerate(nodes):
            if i < N // 3:
                w[v] = 3.0
            elif i < 2 * N // 3:
                w[v] = 2.0
            else:
                w[v] = 1.0
        return w
    elif scheme == 'random':
        return {v: float(rng.uniform(0.5, 3.0)) for v in nodes}
    else:  # uniform
        return {v: 1.0 for v in nodes}

def Phi_eff(G, pos=None, weights=None):
    """加权网络效率（admissible functional）。"""
    if G.number_of_nodes() == 0:
        return 0.0
    w = weights if weights is not None else {v: 1.0 for v in G.nodes()}
    eff = 0.0
    # all-pairs 最短路径（仅可达节点对）
    lengths = dict(nx.all_pairs_shortest_path_length(G))
    for i in G.nodes():
        li = lengths.get(i, {})
        for j in G.nodes():
            if i < j and j in li:
                d = li[j]
                eff += w[i] * w[j] / d
    return eff

def check_admissible(G, Phi, weights, n_trials=100, seed=11):
    """admissible 性抽验：随机删节点后 Φ 非增、非负、空图=0。"""
    rng = np.random.default_rng(seed)
    phi0 = Phi(G, weights=weights)
    assert phi0 >= 0, "非负性违反"
    assert Phi(G.copy(), weights=weights) == phi0
    viol = 0
    for _ in range(n_trials):
        H = G.copy()
        k = int(rng.integers(1, G.number_of_nodes()))
        for v in rng.choice(sorted(H.nodes()), size=k, replace=False):
            H.remove_node(v)
        if Phi(H, weights=weights) > phi0 + 1e-12:
            viol += 1
    # 空图 = 0
    empty = Phi(G.copy() if False else type(G)(), weights=weights)
    return phi0, viol, empty

def main():
    G, pos = load_iridium(24)
    N = G.number_of_nodes()
    print(f"Iridium 24 节点: N={N}, E={G.number_of_edges()}, 连通={nx.is_connected(G)}")

    weights = make_weights(G, scheme='tiered')
    print(f"异质权重(三档 3/2/1): {sorted(set(weights.values()))}")

    # 1. admissible 性抽验
    phi0, viol, empty = check_admissible(G, lambda G, **kw: Phi_eff(G, weights=weights), weights, n_trials=100)
    print(f"[admissible] Φ_eff(G)={phi0:.3f}, 随机删节点非增违例={viol}/100, 空图={empty:.6f} (应=0)")

    # 2. 失效剖面（加权效率 vs GCC）
    prof_eff = failure_profile_greedy(G, lambda G, **kw: Phi_eff(G, weights=weights), max_k=N)
    prof_gcc = failure_profile_greedy(G, Phi_gcc, max_k=N)

    # 3. 七谱二分
    sp = spectra()
    print("\n七谱二分（加权效率 vs GCC）:")
    print(f"{'谱':<14}{'加权效率':<14}{'GCC':<14}{'一致':<4}")
    admissible_concave_eff = 0
    increasing_nonconcave_eff = 0
    all_agree = True
    for sname, fn in sp.items():
        c_eff = classify_curve(redundancy_curve(prof_eff, fn))
        c_gcc = classify_curve(redundancy_curve(prof_gcc, fn))
        agree = (c_eff == c_gcc)
        all_agree = all_agree and agree
        if sname.startswith('decr') and c_eff == 'concave':
            admissible_concave_eff += 1
        if sname.startswith('incr') and c_eff != 'concave':
            increasing_nonconcave_eff += 1
        print(f"{sname:<14}{c_eff:<14}{c_gcc:<14}{'✓' if agree else '✗'}")
    print(f"\n[结论] 加权效率下：可容许谱凹 {admissible_concave_eff}/4，递增谱非凹 {increasing_nonconcave_eff}/3")
    print(f"       与 GCC 分类一致: {'全部 ✓' if all_agree else '存在差异 ✗'}")
    print(f"       → A4 判别性在非 GCC 的 admissible functional 下成立: "
          f"{'确认 ✓' if admissible_concave_eff == 4 and increasing_nonconcave_eff == 3 else '失败 ✗'}")

if __name__ == '__main__':
    main()
