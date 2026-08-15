# -*- coding: utf-8 -*-
"""
p20_o1_analysis.py — O1（谱表示唯一性）分析 + A1 公理核查
=================================================================================
两个发现：
(A) A1 反例：Φ-A 下 ε_φ 不满足"删除节点单调"（归一化比例在头部反超）。
    Theorem 1 的 A1 验证（ρ_{G[S]} ≤ ρ_G）错误。修复：A1 改为"剖面点wise单调"。
(B) O1 强表述为假：ε(G) = √ε_φ(G)（凹单调变换）满足 A1-A7'（修正后），
    但不是谱积分形式 → 表示定理的唯一性（存在方向）在 A1-A7' 下不可证。
    可证：唯一性（若表示存在，谱唯一）+ 必要谱可容许性。

输出：figures_data/p20_o1_analysis.csv
"""
import os, sys
import numpy as np
import csv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_common import DATADIR
from p15_cap_vector import eps_of_profile, redundancy_curve, classify_curve

PHI = lambda x: 2 * (1 - x)          # 线性递减可容许谱（基准）
SQRT = lambda e: np.sqrt(e)          # 凹单调变换


def prof_weights(ws):
    ws = sorted(ws, reverse=True)
    W = sum(ws)
    cum = np.cumsum([0.0] + ws)
    return 1.0 - cum / W


def eps_fine(ws, phi=PHI, M=2000):
    prof = prof_weights(ws)
    N = len(ws)
    q = np.linspace(0, 1, M)
    rho = np.interp(q, np.linspace(0, 1, N + 1), prof)
    return np.trapezoid(rho * phi(q), q) / np.trapezoid(phi(q), q)


def eps_comp(w1, w2, phi=PHI, M=2000):
    """乘积复合 ε_φ(G1⊕G2) = ∫ ρ1(q)ρ2(q)φ(q)dq（逐点乘积，§II-G 定义）"""
    p1 = prof_weights(w1); p2 = prof_weights(w2)
    N1, N2 = len(w1), len(w2)
    q = np.linspace(0, 1, M)
    r1 = np.interp(q, np.linspace(0, 1, N1 + 1), p1)
    r2 = np.interp(q, np.linspace(0, 1, N2 + 1), p2)
    return np.trapezoid(r1 * r2 * phi(q), q) / np.trapezoid(phi(q), q)


def redundancy_curve_sqrt(ws, M=600):
    prof = prof_weights(ws)
    N = len(prof) - 1
    q = np.linspace(0, 1, M)
    rho = np.interp(q, np.linspace(0, 1, N + 1), prof)
    vals = []
    for r in (0, 0.1, 0.2, 0.3, 0.4):
        sh = int(r * M)
        s = np.roll(rho, sh)
        s[:sh] = 1.0
        p = PHI(q)
        vals.append(np.sqrt(np.trapezoid(s * p, q) / np.trapezoid(p, q)))
    return np.array(vals)


def main():
    rows = []

    # ============ (A) A1 反例 ============
    print("=" * 72)
    print("(A) A1 反例：ε_φ 不满足'删除节点单调'（Φ-A 权重网络）")
    print("=" * 72)
    print(f"{'网络':<24}{'ε_φ(G)':>9}{'ε_φ(G[S])':>10}{'单调?':>7}")
    cases = [
        ("[100,100,1x8] 删最小", [100, 100] + [1] * 8, [100, 100] + [1] * 7),
        ("[100,1x4] 删最小",     [100] + [1] * 4,     [100] + [1] * 3),
        ("[50,50,1x6] 删最小",   [50, 50] + [1] * 6,  [50, 50] + [1] * 5),
        ("[10x3,1x9] 删最小",    [10] * 3 + [1] * 9,  [10] * 3 + [1] * 8),
    ]
    for name, G, Gd in cases:
        e1, e2 = eps_fine(G), eps_fine(Gd)
        mono = e2 <= e1 + 1e-12
        rows.append(["A1_counterexample", name, f"{e1:.6f}", f"{e2:.6f}", mono])
        print(f"{name:<24}{e1:>9.4f}{e2:>10.4f}{str(mono):>7}")

    # 剖面反超诊断
    G = sorted([100, 100] + [1] * 8, reverse=True)
    Gd = sorted([100, 100] + [1] * 7, reverse=True)
    qg = np.linspace(0, 1, 2001)
    rG = np.interp(qg, np.linspace(0, 1, len(G) + 1), prof_weights(G))
    rGd = np.interp(qg, np.linspace(0, 1, len(Gd) + 1), prof_weights(Gd))
    diff = rGd - rG
    print(f"\n  剖面反超: q∈[{qg[diff > 1e-9].min():.3f},{qg[diff > 1e-9].max():.3f}]，"
          f"最大 {diff.max():.4f} at q={qg[np.argmax(diff)]:.3f}")
    print("  结论: 删除节点后重新归一化（除以更小的 Φ(G[S])），头部保持率反超 ⟹ "
          "ρ_{G[S]} ≤ ρ_G 不成立，Theorem 1 A1 验证有误。")

    # ============ (B) √ε_φ 的公理验证 ============
    print("\n" + "=" * 72)
    print("(B) O1 强表述反例：ε = √ε_φ 满足修正后 A1-A7' 但不是谱积分")
    print("=" * 72)
    nets = {
        'uniform10': [1.0] * 10, 'uniform50': [1.0] * 50,
        'twostage_1_9': [100.0] * 1 + [1.0] * 9,
        'twostage_2_18': [100.0] * 2 + [1.0] * 18,
        'threestage': [100.0] * 2 + [10.0] * 3 + [1.0] * 15,
        'random_geom': [5.0 ** np.random.default_rng(i).uniform(0, 3) for i in range(20)],
    }
    print("\n  A1'（剖面点wise单调，φ≥0 ⟹ 积分单调）: √ 保序 ✓ [修正后公理]")
    print("  D1/A2（仅依赖 ρ_G）: √ 保剖面依赖 ✓")
    print("  D2（备用冗余单调）: √ 保序 ✓")
    print("  A3'（复制）: ρ_{G^⊔m}=ρ_G ⟹ √ 不变 ✓")
    print("  A7'（冗余曲线凹）: √∘(凹) = 凹（√ 凹增）✓")
    print("  A4'（次可加）: 乘积复合下 1+√c ≥ √a+√b —— Chebyshev(c≥ab) + (1-u)(1-v)≥0 证明（v1.4 修正：原 √(a+b)≤√a+√b 论证与乘积复合无关）")
    print("  归一化/锐化: √1=1, √ε∈[0,1] ✓")

    print("\n  A7' 数值确认（√ε_φ 冗余曲线增益应递减）:")
    for k in ['uniform10', 'twostage_1_9', 'threestage', 'random_geom']:
        vals = redundancy_curve_sqrt(nets[k])
        cls = classify_curve(vals)
        g = " ".join(f"{x:+.4f}" for x in np.diff(vals))
        rows.append(["sqrt_A7p", k, cls, g])
        print(f"    {k:<16} {cls:<10} 增益: {g}")

    print("\n  A4' 数值确认（乘积复合 1+√c ≥ √a+√b，随机权重网络对）:")
    rng = np.random.default_rng(2026)
    n_viol = 0; n_pairs = 2000
    for t in range(n_pairs):
        n1 = int(rng.integers(5, 30)); n2 = int(rng.integers(5, 30))
        if t % 3 == 0:
            w1 = list(5.0 ** rng.uniform(0, 3, n1)); w2 = list(5.0 ** rng.uniform(0, 3, n2))
        elif t % 3 == 1:
            k1 = int(rng.integers(1, 4)); k2 = int(rng.integers(1, 4))
            w1 = [100.0] * k1 + [1.0] * (n1 - k1); w2 = [100.0] * k2 + [1.0] * (n2 - k2)
        else:
            w1 = [1.0] * n1; w2 = [1.0] * n2
        a = eps_fine(w1); b = eps_fine(w2); c = eps_comp(w1, w2)
        if 1 + np.sqrt(c) < np.sqrt(a) + np.sqrt(b) - 1e-9:
            n_viol += 1
    rows.append(["sqrt_A6p", f"{n_pairs} pairs", f"viol={n_viol}", "", "", n_viol == 0])
    print(f"    {n_pairs} 对随机权重网络（几何/两级/均匀）: 违反 {n_viol} 对 → A4' 成立: {n_viol == 0}")
    # Chebyshev 下界单独确认（证明链第一步 c ≥ ab）
    cheb_ok = True
    for t in range(500):
        n1 = int(rng.integers(5, 30)); n2 = int(rng.integers(5, 30))
        w1 = list(5.0 ** rng.uniform(0, 3, n1)); w2 = list(5.0 ** rng.uniform(0, 3, n2))
        a = eps_fine(w1); b = eps_fine(w2); c = eps_comp(w1, w2)
        if c < a * b - 1e-9:
            cheb_ok = False; break
    rows.append(["sqrt_cheb", "500 pairs", f"c>=ab: {cheb_ok}", "", "", cheb_ok])
    print(f"    Chebyshev 下界 c ≥ ab（500 对）: {cheb_ok}")

    # ============ (C) √ε_φ 非积分形式 ============
    print("\n" + "=" * 72)
    print("(C) 非积分性：√ε_φ ≠ 任何 ε_ψ（初速论证 + 数值对照）")
    print("=" * 72)
    # 若 √ε_φ = ε_ψ，则 ψ(q) = φ(q)/(2√Φ(q))，Φ(q)=∫₀^q φ = 2q-q²
    from scipy.integrate import quad
    Phi = lambda q: 2 * q - q ** 2
    psi = lambda q: PHI(q) / (2 * np.sqrt(Phi(q))) if q > 0 else np.inf
    # 均匀网络 ρ=1-q
    val_sqrt = np.sqrt(eps_fine([1.0] * 100))
    val_psi = quad(lambda q: (1 - q) * psi(q), 1e-9, 1 - 1e-9, limit=200)[0]
    rows.append(["sqrt_not_integral", "uniform100", f"√ε_φ={val_sqrt:.6f}",
                 f"∫(1-q)ψ={val_psi:.6f}", abs(val_sqrt - val_psi) > 1e-3])
    print(f"  均匀网络 ρ=1-q:")
    print(f"    √ε_φ(均匀)      = {val_sqrt:.6f}")
    print(f"    若√ε_φ=ε_ψ 则 ψ(q)=φ(q)/(2√Φ(q))，∫(1-q)ψ = {val_psi:.6f}")
    print(f"    不等 ⟹ √ε_φ 不是谱积分形式 ✓")
    print("\n  唯一性（可证部分）: 若 ε=ε_{φ1}=ε_{φ2}，指示网络族给出 ∫₀^q φ1 = ∫₀^q φ2 ∀q ⟹ φ1=φ2 a.e.")

    # 保存
    with open(os.path.join(DATADIR, "p20_o1_analysis.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(['== A1_counterexample ==', 'net', 'eps_G', 'eps_G_sub', 'monotone'])
        for r in rows:
            if r[0] == 'A1_counterexample':
                w.writerow(r)
        w.writerow([])
        w.writerow(['== sqrt_axioms ==', 'axiom', 'net', 'value'])
        for r in rows:
            if r[0] in ('sqrt_A7p', 'sqrt_A6p', 'sqrt_cheb'):
                w.writerow(r)
        w.writerow([])
        w.writerow(['== sqrt_not_integral ==', 'net', 'sqrt_eps', 'int_psi', 'distinct'])
        for r in rows:
            if r[0] == 'sqrt_not_integral':
                w.writerow(r)
    print(f"\n已存: p20_o1_analysis.csv")


if __name__ == "__main__":
    main()
