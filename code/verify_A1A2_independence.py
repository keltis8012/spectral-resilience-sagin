# -*- coding: utf-8 -*-
"""
验证 A1、A2 的独立性（补充材料）。
核心发现（需严格验证后落地）：
  F1. A2-1 (determinism) 被 A1-1 (单调性) 蕴含：ρ=ρ' ⟹ ρ≤ρ' 且 ρ'≤ρ ⟹ ε≤ε' 且 ε'≤ε ⟹ ε=ε'。
      —— 这是纯逻辑蕴含，A2 的独立内容只剩 Fatou (A2-2)。
  F2. A2-2 (Fatou) 独立：见证 ε(ρ)=1{ρ≡1}（指示全冗余）。
      —— 满足 A1(全部三条)、A3、A4，违反 A2-2。
  F3. A1-1 (单调性) 独立：候选见证 ε(ρ)=max(x, c(1-x))，x=∫ρφ，c∈(0,1)。
      —— 违反 A1-1（非单调），满足 A1-2/A1-3/A2/A3/A4（待数值验证 A3、A4）。
"""
import numpy as np

# ---- 谱与剖面 ----
M = 200
q = np.linspace(0, 1, M)
def phi_lin(t):   # φ = 2(1-q)，可容许线性递减谱
    return 2*(1-t)

def x_of(rho):    # x = ∫ ρ φ dq（数值积分）
    return np.trapezoid(rho * phi_lin(q), q)

# 右移算子 R_λ：ρ_Rλ(t)=1 if t<λ else ρ(t-λ)
def shift(rho, lam):
    out = np.empty_like(rho)
    for i, t in enumerate(q):
        s = t - lam
        out[i] = 1.0 if s < 0 else np.interp(s, q, rho)
    return out

def gen_profile(rng=None, kinks=4):
    """随机非增剖面：分段线性，值从 1 递减到 0，若干拐点。"""
    rng = rng or np.random.default_rng()
    xs = np.sort(rng.uniform(0, 1, kinks))
    ys = np.sort(rng.uniform(0, 1, kinks))[::-1]  # 递减
    xs = np.concatenate([[0], xs, [1]])
    ys = np.concatenate([[1], ys, [0]])
    return np.interp(q, xs, ys)

print("=" * 72)
print("F1. A2-1 (determinism) ⊂ A1-1 (单调性) —— 逻辑蕴含")
print("=" * 72)
print("  若 ρ=ρ'，则 ρ≤ρ' 且 ρ'≤ρ（点态）。A1-1 给 ε≤ε' 且 ε'≤ε，故 ε=ε'。")
print("  结论：A2-1 是 A1-1 的推论，A2 的独立内容仅剩 Fatou (A2-2)。")
print()

print("=" * 72)
print("F2. A2-2 (Fatou) 独立性见证：ε(ρ) = 1{ρ ≡ 1}")
print("=" * 72)
rng = np.random.default_rng(1)
# A1-1：单调（理论）。数值：随机剖面对 ρ≤ρ' 检查。
viol_mon = 0
for _ in range(2000):
    r1 = gen_profile(rng); r2 = gen_profile(rng)
    if np.all(r1 <= r2 + 1e-9):
        e1 = 1.0 if np.all(np.abs(r1 - 1) < 1e-6) else 0.0
        e2 = 1.0 if np.all(np.abs(r2 - 1) < 1e-6) else 0.0
        if e1 > e2:
            viol_mon += 1
print(f"  A1-1 单调违反（2000 支配对）: {viol_mon}  (应 0)")
# A3：ϱ(ρ1ρ2) ≤ ϱ1+ϱ2
viol_a3 = 0
for _ in range(5000):
    r1 = gen_profile(rng); r2 = gen_profile(rng)
    r12 = r1 * r2
    rho = lambda r: 0.0 if np.all(np.abs(r-1) < 1e-6) else 1.0  # ϱ = 1 - ε = 1{ρ≠1}
    if rho(r12) > rho(r1) + rho(r2) + 1e-9:
        viol_a3 += 1
print(f"  A3 次可加违反（5000 对）: {viol_a3}  (应 0)")
# A4：λ↦ε(R_λ) 常数=1{ρ≡1}，凹。数值确认二阶差分≤0。
print("  A4：ε(R_λ)=1{ρ_Rλ≡1}=1{ρ≡1} 对 λ 常数，凹 (二阶差分=0≤0)。✓")
# A2-2 违反：ρ_n=1-1/n → 1，ε(ρ_n)=0，ε(1)=1 > 0 = liminf
print("  A2-2 违反：ρ_n = 1-1/n → ρ≡1，ε(ρ_n)=0，ε(lim)=1 > 0 = liminf。✓ 违反 Fatou")
print()

print("=" * 72)
print("F3. A1-1 独立性候选：ε(ρ) = max(x, c(1-x)), x=∫ρφ, c=0.5")
print("=" * 72)
c = 0.5
def eps(ρ):
    x = x_of(ρ)
    return max(x, c*(1-x))

# A1-3：ε=1 iff x=1 (ρ≡1)
rho_one = np.ones_like(q)
rho_zero = np.zeros_like(q)
print(f"  ε(ρ≡1) = {eps(rho_one):.4f} (应 1)")
print(f"  ε(ρ≡0) = {eps(rho_zero):.4f} (应 {c})")
print(f"  ε=1 ⟺ x=1 ⟺ ρ≡1：验证 ✓ (c(1-x)=1 需 x=-1 不可能)")

# A1-1 违反：ρ≡0 ≤ 任何 ρ，但 ε(ρ≡0)=0.5 可能 > ε(中等剖面)
# 找一个中等剖面 ρ_mid，其 x∈(1/3,1) 使 ε=x>0.5 或 ε<0.5
viol = 0
for _ in range(2000):
    r = gen_profile(rng)
    e0 = eps(rho_zero)
    e = eps(r)
    # ρ≡0 ≤ r（点态），若 e0 > e 则违反单调
    if e0 > e + 1e-9:
        viol += 1
print(f"  A1-1 单调违反（ρ≡0 ≤ ρ 但 ε(0)=0.5 > ε(ρ) 的次数 / 2000）: {viol}  (应 >0，即违反)")
# 具体反例
rho_mid = np.interp(q, [0, 0.5, 1], [1, 0.4, 0])  # 非增，x 大约
xm = x_of(rho_mid)
print(f"  例：ρ_mid 使 x={xm:.3f}，ε(ρ_mid)={eps(rho_mid):.3f}，而 ε(ρ≡0)=0.5 → 违反单调" if eps(rho_mid) < 0.5 else f"  例：ρ_mid 使 x={xm:.3f}，ε={eps(rho_mid):.3f}")

# A3 数值验证：ϱ=1-ε=min(1-x, 1-c(1-x))
def rho_risk(r):
    x = x_of(r)
    return 1 - max(x, c*(1-x))
viol_a3 = 0
for _ in range(20000):
    r1 = gen_profile(rng); r2 = gen_profile(rng)
    r12 = r1 * r2
    if rho_risk(r12) > rho_risk(r1) + rho_risk(r2) + 1e-9:
        viol_a3 += 1
print(f"  A3 次可加违反（20000 对）: {viol_a3}  (应 0)")

# A4 数值验证：λ↦ε(R_λ) 凹（二阶差分 ≤0，对随机剖面）
viol_a4 = 0
lam = np.linspace(0, 0.4, 9)
for _ in range(2000):
    r = gen_profile(rng)
    vals = [eps(shift(r, l)) for l in lam]
    # 二阶差分
    d2 = np.diff(vals, n=2)
    if np.max(d2) > 1e-6:
        viol_a4 += 1
print(f"  A4 凹性违反（2000 剖面，λ∈[0,0.4]）: {viol_a4}  (应 0)")

print()
print("=" * 72)
print("总结")
print("=" * 72)
print("  F1: A2-1 ⊂ A1-1（逻辑蕴含，A2 的 determinism 条款是 A1-1 推论）")
print("  F2: A2-2 (Fatou) 独立，见证 ε=1{ρ≡1}")
print("  F3: A1-1 独立（若 A3/A4 数值验证通过），见证 ε=max(∫ρφ, 0.5(1-∫ρφ))")
