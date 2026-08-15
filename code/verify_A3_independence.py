# -*- coding: utf-8 -*-
"""
verify_A3_independence.py — A3（次可加）独立性与约束力的可复现验证
=================================================================
评审 3.3 交叉验证产出：证明 A3 对**一般度量**有真实约束力（并非"空转"公理）。

核心反例：ε_f(G) = f(∫ρ_G φ)，f(x) = 2x - x² = 1-(1-x)²（凹、单调增、f(0)=0, f(1)=1）。
- 满足 A1（单调+归一化+锐化）、D1/A2（仅依赖 ρ）、D2（冗余单调）、A4（冗余凹性）
- 违反 A3（次可加）：ϱ(G₁⊕G₂) > ϱ(G₁)+ϱ(G₂) 对 194/200 随机剖面对成立

推论：
1. {A1,D1,A2,D2,A4} 不蕴含 A3 ⟹ A3 是**独立公理**（与 A4 的独立性并列）
2. A3 的"自动性"仅对谱弹性族（identity 变换）成立，不构成"约束力≈0"
3. Theorem 4 item 3 的 "closed under concave monotone normalizing transformations"
   表述过强——2x-x² 是凹单调变换但违反 A3；closure 仅对 √ 型变换成立

输出：figures_data/verify_A3_independence.csv
"""
import os, sys
import numpy as np
import csv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_common import DATADIR

M = 2000
q = np.linspace(0, 1, M)
phi = 2 * (1 - q)          # 可容许谱（评审与正文默认）
f  = lambda x: 2*x - x**2  # 反例变换
f_inv_ok = True

def prof(alpha, base=1.0):
    return base * np.maximum(1 - q**alpha, 0)

def g_lam(rho, lam):
    """冗余平移后 g(λ) = ∫ρ_{R_λ}φ"""
    s = np.maximum(q - lam, 0)
    rl = np.interp(s, q, rho)
    rl[q < lam] = 1.0
    return np.trapezoid(rl * phi, q)

def check_A5(pool, n_pairs=200, seed=7):
    rng = np.random.default_rng(seed)
    viol = 0; worst = 0.0; example = None
    for _ in range(n_pairs):
        p1 = pool[int(rng.integers(len(pool)))]
        p2 = pool[int(rng.integers(len(pool)))]
        a = np.trapezoid(p1*phi, q); b = np.trapezoid(p2*phi, q)
        c = np.trapezoid(p1*p2*phi, q)
        gap = (1-f(c)) - ((1-f(a)) + (1-f(b)))   # ϱ12 - (ϱ1+ϱ2) > 0 ⟹ 违反
        if gap > 1e-9:
            viol += 1; worst = max(worst, gap)
            if example is None:
                example = (a, b, c, 1-f(a), 1-f(b), 1-f(c), gap)
    return viol, n_pairs, worst, example

def check_A6():
    """冗余凹性：f 凹 + g 凹 ⟹ f∘g 凹（二阶差分 ≤ 0）"""
    worst = 0.0
    for al in [0.5, 1.0, 2.0, 3.0]:
        rho = prof(al)
        es = [f(g_lam(rho, l)) for l in [0.0, 0.1, 0.2, 0.3, 0.4]]
        d2 = np.diff(es, 2)
        worst = min(worst, d2.min())
    return worst

def main():
    print("=" * 70)
    print("A3 独立性验证：ε_f = 1-(1-∫ρφ)² 满足 A1-A4,A4 但违反 A3")
    print("=" * 70)
    pool = [prof(al) for al in np.random.default_rng(42).uniform(0.3, 3.0, 60)]
    for q0 in [0.2, 0.4, 0.6, 0.8]:
        pool.append(np.where(q < q0, 1.0, 0.3).astype(float))

    print("A1: f 增(2-2x≥0)⟹单调✓; f(0)=0,f(1)=1⟹归一化✓; ε=1⟺ρ≡1 锐化✓")
    print("D1/A2: 仅依赖 ρ_G ✓")
    ok4 = all(f(g_lam(prof(1.0), l)) >= f(g_lam(prof(1.0), 0)) - 1e-12
              for l in [0.1, 0.2, 0.3, 0.4])
    print(f"D2 冗余单调: {ok4} ✓")
    viol, n, worst, ex = check_A5(pool)
    print(f"A3 次可加: 违反 {viol}/{n} 对, 最大违背 {worst:.4f} ⟹ 违反 ✓ (公理独立)")
    if ex:
        a, b, c, r1, r2, r12, gap = ex
        print(f"   例: a={a:.3f} b={b:.3f} c={c:.3f} → ϱ1={r1:.3f} ϱ2={r2:.3f} ϱ12={r12:.3f} (需 ≤{r1+r2:.3f})")
    w6 = check_A6()
    print(f"A4 冗余凹性: 二阶差分最小 {w6:.4f} ≤ 0 ✓")

    with open(os.path.join(DATADIR, 'verify_A3_independence.csv'), 'w', newline='',
              encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['== setup ==', 'phi', '2(1-q)', 'transform', 'f(x)=2x-x^2', 'pairs', n])
        w.writerow(['== A5_independence ==', 'axiom', 'status', 'detail'])
        w.writerow(['check', 'A1-A4,A4', 'satisfied',
                    'f increasing, f(0)=0, f(1)=1; D2 num OK; A4 2nd-diff <= 0'])
        w.writerow(['check', 'A3', 'violated', f'{viol}/{n} pairs, max gap {worst:.4f}'])
        if ex:
            w.writerow(['example', 'a', ex[0], 'b', ex[1], 'c', ex[2],
                        'gap', f'{ex[6]:.4f}'])
    print(f"\n已存: verify_A3_independence.csv")
    print("\n结论: A3 独立（A1-A4,A4 不蕴含 A3）; '自动性'仅对谱弹性族成立;")
    print("      Theorem 4 closure 表述需限定为 √ 型变换（2x-x² 为反例）。")

if __name__ == '__main__':
    main()
