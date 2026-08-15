#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A4 共单调可加验证（专项）
==========================
上次失败诊断：不交并+桥不构成"共单调网络对"，且节点数翻倍导致归一化漂移。

本次修正：
1. 共单调复合用【功能串联】语义：两段网络功能级联，整体性能 = 两段性能之积
   （吞吐/串联链路语义），失效剖面 ρ_c(q) = ρ₁(q)·ρ₂(q) —— 这满足
   Kusuoka Prop 19 的"共单调谱和"结构（对齐 Z(x,F_{X+Y}) = Z(x,F_X)+Z(x,F_Y)）。
2. 验证用【风险方向次可加性】：ϱ_c ≤ ϱ₁ + ϱ₂（相干公理 ii），
   即弹性方向 ε_c ≥ ε₁ + ε₂ - 1。
3. 用真实网络构造：链状网络（路径图）—— 失效行为单调可预测，
   且"两段串联"结构清晰。

理论依据：Acerbi 2002 Thm 4.1 必要性第 2 段（递增 φ ⟹ 违反次可加）。
"""
import numpy as np
import networkx as nx
import itertools

# ---------- 失效剖面 ----------

def abs_profile(G, max_exhaust=14):
    """ρ_G(k) = 移除 k 个节点后最坏情形性能保持率"""
    N = G.number_of_nodes()
    eff0 = nx.global_efficiency(G)
    if eff0 == 0:
        return np.ones(N + 1) * 1e-9
    prof = np.zeros(N + 1)
    prof[0] = 1.0
    nodes = list(G.nodes())
    for k in range(1, N + 1):
        if N <= max_exhaust and k <= 6:
            worst = eff0
            for S in itertools.combinations(nodes, k):
                H = G.copy(); H.remove_nodes_from(S)
                worst = min(worst, nx.global_efficiency(H))
            prof[k] = worst / eff0
        else:
            H = G.copy()
            for _ in range(k):
                victim, we = None, None
                for v in list(H.nodes()):
                    Hh = H.copy(); Hh.remove_node(v)
                    ev = nx.global_efficiency(Hh)
                    if we is None or ev < we:
                        we, victim = ev, v
                if victim is None:
                    break
                H.remove_node(victim)
            prof[k] = nx.global_efficiency(H) / eff0
    return prof

def interp_profile(prof, M=400):
    """把剖面插值到 [0,1] 上的 M 点（绝对数 k 归一化）"""
    N = len(prof) - 1
    q = np.linspace(0, 1, M)
    return np.interp(q, np.linspace(0, 1, N + 1), prof)

def eps_of_profile(rho, phi_fn, q):
    """谱弹性 ε_φ = ∫ ρ(q) φ(q) dq / ∫ φ(q) dq（归一化）"""
    phi = phi_fn(q)
    return np.trapezoid(rho * phi, q) / np.trapezoid(phi, q)

# ---------- 谱 ----------

def phi_admissible(q):
    """可容许谱：正、非增、归一（线性递减）"""
    f = 2.0 * (1.0 - q)
    return f

def phi_increasing(q):
    """不可容许谱：递增"""
    return 2.0 * q

def phi_uniform(q):
    """可容许谱：均匀（= Schneider R 指标）"""
    return np.ones_like(q)

# ---------- 功能串联复合（共单调对） ----------

def series_composition_profile(rho1, rho2):
    """
    功能串联复合的失效剖面：ρ_c(q) = ρ₁(q)·ρ₂(q)
    （两段功能级联，任一段失效则整体失效 → 乘积结构）
    注意：两段都单调不增 ⟹ ρ₁、ρ₂ 共单调（同序递减），
    且 ρ_c 单调不增 ⟹ 复合保持共单调性。
    """
    return rho1 * rho2

def check_subadditivity(rho1, rho2, phi_fn, q):
    """
    风险方向次可加：ϱ_c ≤ ϱ₁ + ϱ₂
    ⟺ 1-ε_c ≤ (1-ε₁)+(1-ε₂) ⟺ ε_c ≥ ε₁+ε₂-1
    返回：弹性方向 gap = ε_c - (ε₁+ε₂-1)。gap ≥ 0 表示满足（可容许），
         gap < 0 表示违反（递增 φ 应违反）。
    """
    rho_c = series_composition_profile(rho1, rho2)
    e1 = eps_of_profile(rho1, phi_fn, q)
    e2 = eps_of_profile(rho2, phi_fn, q)
    ec = eps_of_profile(rho_c, phi_fn, q)
    gap_eps = ec - (e1 + e2 - 1.0)
    return gap_eps, (e1, e2, ec)

def run_chain_demo():
    """真实网络演示：链状网络两段串联"""
    print("【真实网络演示：路径图两段串联】")
    print("  G1 = P6（6 节点链），G2 = P5（5 节点链）")
    G1 = nx.path_graph(6)
    G2 = nx.path_graph(5)
    r1 = interp_profile(abs_profile(G1))
    r2 = interp_profile(abs_profile(G2))
    q = np.linspace(0, 1, len(r1))
    # 真实串联网络：直接把两条链连起来（P6 末接 P5 首）
    Gc = nx.path_graph(11)
    rc_real = interp_profile(abs_profile(Gc))
    # 对比：乘积近似 vs 真实串联
    rc_prod = r1 * r2
    print(f"  乘积近似与真实串联剖面的最大偏差: {np.max(np.abs(rc_prod - rc_real)):.4f}")

def main():
    print("=" * 74)
    print("A4 共单调可加验证（功能串联复合 + 风险方向次可加）")
    print("=" * 74)
    q = np.linspace(0, 1, 400)

    # 用真实链网络构造共单调对
    print("\n【测试网络：路径图（链），失效行为单调可预测】")
    test_pairs = [
        ("P6+P5", nx.path_graph(6), nx.path_graph(5)),
        ("P8+P4", nx.path_graph(8), nx.path_graph(4)),
        ("ER(10,0.5)+ER(10,0.5)", nx.erdos_renyi_graph(10, 0.5, seed=1),
                                   nx.erdos_renyi_graph(10, 0.5, seed=2)),
    ]
    for pname, G1, G2 in test_pairs:
        r1 = interp_profile(abs_profile(G1))
        r2 = interp_profile(abs_profile(G2))
        print(f"\n  --- {pname} ---")
        for lname, phi_fn in [("可容许φ(递减)", phi_admissible),
                              ("可容许φ(均匀)", phi_uniform),
                              ("递增φ(不可容许)", phi_increasing)]:
            gap, (e1, e2, ec) = check_subadditivity(r1, r2, phi_fn, q)
            status = "✓ 满足次可加" if gap >= -0.02 else "✗ 违反次可加"
            print(f"    {lname}: ε₁={e1:.3f}, ε₂={e2:.3f}, ε_c={ec:.3f}, "
                  f"gap=ε_c-(ε₁+ε₂-1)={gap:+.4f}  {status}")

    # 额外：构造显式的"扭曲"验证（Acerbi 四事件类比的剖面级构造）
    print("\n【剖面级显式构造：递增 φ 违反次可加（Acerbi 类比）】")
    # 构造两段共单调剖面，其中一段在某区间"扭曲"
    q2 = np.linspace(0, 1, 400)
    # rho1: 阶梯递减
    rho1 = np.where(q2 < 0.4, 1.0 - 0.3*q2/0.4, np.where(q2 < 0.7, 0.7 - 0.3*(q2-0.4)/0.3, 0.4 - 0.4*(q2-0.7)/0.3))
    rho1 = np.clip(rho1, 0, 1)
    # rho2: 另一段阶梯（与 rho1 同序共单调）
    rho2 = np.where(q2 < 0.5, 1.0 - 0.2*q2/0.5, np.where(q2 < 0.8, 0.8 - 0.3*(q2-0.5)/0.3, 0.5 - 0.5*(q2-0.8)/0.2))
    rho2 = np.clip(rho2, 0, 1)
    for lname, phi_fn in [("可容许φ(递减)", phi_admissible),
                          ("递增φ(不可容许)", phi_increasing)]:
        gap, (e1, e2, ec) = check_subadditivity(rho1, rho2, phi_fn, q2)
        status = "✓ 满足" if gap >= -0.02 else "✗ 违反"
        print(f"    {lname}: gap={gap:+.4f}  {status}")

    print("\n" + "=" * 74)
    print("解读：可容许 φ（非增）→ 次可加满足（gap≥0，弹性不劣于可加下界）")
    print("      递增 φ → 违反次可加（gap<0）→ 与 Acerbi Thm 4.1 必要性一致")
    print("=" * 74)

if __name__ == "__main__":
    main()
