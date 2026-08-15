# -*- coding: utf-8 -*-
"""
A7 强度再核实 + 削弱方案验证

问题：A7(等式仿射)是否过强？能否削弱为不等式(次仿射 A7⁻)仍有效？

关键分析：
  A7(等式): ε(αρ1+(1-α)ρ2) = αε1+(1-α)ε2  ⟹ ε 线性 ⟹ 谱积分（一步到位，过强）
  A7⁻(次仿射, ≤): ε(⊎) ≤ αε1+(1-α)ε2      —— 只排除"凹度量"(高估并联收益)
  A7⁺(超仿射, ≥): ε(⊎) ≥ αε1+(1-α)ε2      —— 只排除"凸度量"(低估并联收益)

  对变换度量 f∘ε_φ：
    凹 f(√, 2x-x²): Jensen 凹 ⟹ f(⊎) ≥ 加权和 ⟹ 违反 A7⁻，满足 A7⁺
    凸 f(x², x³):    Jensen 凸 ⟹ f(⊎) ≤ 加权和 ⟹ 满足 A7⁻，违反 A7⁺
    仿射 f(x):       恒等 ⟹ 满足 A7⁻ 和 A7⁺

  故：A7⁻(≤) 排除凹 f；A4 排除凸 f ⟹ A7⁻+A4 在变换族内只留仿射(=谱度量)
"""
import numpy as np
ok = lambda c: "PASS" if c else "FAIL"

phi = lambda q: 2*(1-q)
def eps_phi(rho, n=40001):
    q = np.linspace(0, 1, n); return np.trapezoid(rho(q)*phi(q), q)

# 两个剖面：中等韧性 vs 极强（ε 悬殊，Jensen 显著）
rhoA = lambda q: 1 - q                       # ε = 2/3
rhoB = lambda q: (q < 0.01).astype(float)    # ε ≈ 0.02
e1, e2 = eps_phi(rhoA), eps_phi(rhoB)
alpha = 0.5
eu = alpha*e1 + (1-alpha)*e2                  # ⊎ 组合下谱度量的值（= 加权平均）

print("=" * 72)
print(f"ε1(中等)={e1:.4f}, ε2(极强)={e2:.4f}, α={alpha}, ε(⊎)={eu:.4f}")
print("=" * 72)

print("\n(1) A7(等式) 对变换度量 f∘ε_φ 的排除能力")
print("=" * 72)
transforms = {
    "f=x  (仿射/谱)":  (lambda x: x,        "仿射"),
    "f=√x (凹)":        (lambda x: np.sqrt(x), "凹"),
    "f=2x-x² (凹)":     (lambda x: 2*x-x**2,   "凹"),
    "f=x² (凸)":        (lambda x: x**2,       "凸"),
    "f=x³ (凸)":        (lambda x: x**3,       "凸"),
}
print(f"{'度量':<16} {'f(⊎)':>10} {'αf1+(1-α)f2':>14} {'差(f(⊎)-加权和)':>16} {'违反A7(等式)':>12}")
for name, (f, kind) in transforms.items():
    lhs = f(eu); rhs = alpha*f(e1) + (1-alpha)*f(e2)
    print(f"{name:<16} {lhs:>10.4f} {rhs:>14.4f} {lhs-rhs:>+16.4f} {abs(lhs-rhs)>1e-6!s:>12}")

print("\n(2) 削弱为 A7⁻(≤)：排除凹 f，保留凸 f")
print("=" * 72)
for name, (f, kind) in transforms.items():
    lhs = f(eu); rhs = alpha*f(e1) + (1-alpha)*f(e2)
    if kind == "凹":
        print(f"  [{ok(lhs > rhs + 1e-6)}] {name}: f(⊎)={lhs:.4f} > 加权和={rhs:.4f} → 违反 A7⁻(≤)  [排除]")
    elif kind == "凸":
        print(f"  [{ok(lhs < rhs - 1e-6)}] {name}: f(⊎)={lhs:.4f} < 加权和={rhs:.4f} → 满足 A7⁻(≤)  [保留，但见(3)被A4排除]")
    else:
        print(f"  [{ok(abs(lhs-rhs)<1e-9)}] {name}: f(⊎)={lhs:.4f} = 加权和={rhs:.4f} → 满足 A7⁻  [谱度量]")

print("\n(3) A4(冗余凹性) 排除凸 f（x² 冗余曲线凸）")
print("=" * 72)
# x² 度量：ε(R_λ) = (∫ρ(R_λ)φ)²，对 λ 的凹性
def eps_shift_phi(rho, lam):
    q = np.linspace(0,1,40001); sq = np.clip(q-lam,0,1)
    rs = np.interp(sq, q, rho(q)); rs[sq<=0] = 1.0
    return np.trapezoid(rs*phi(q), q)
# 用有尾衰的剖面（凸变换在尾段产生凸性）
rhoC = lambda q: np.clip(1 - 2*q, 0, 1)     # 陡降剖面
for name, (f, kind) in [("f=x² (凸)", (lambda x: x**2, "凸")), ("f=x (谱)", (lambda x: x, "仿射"))]:
    vals = [f(eps_shift_phi(rhoC, lam)) for lam in [0, 0.1, 0.2, 0.3, 0.4]]
    d2 = np.diff(vals, 2)
    print(f"  {name}: 冗余曲线二阶差分 = {[round(v,4) for v in d2]}  {'[凸, 违反A4]' if max(d2)>1e-6 else '[凹, 满足A4]'}")

print("\n(4) 削弱方案结论：A7⁻(≤) + A4 在变换族内只留谱度量")
print("=" * 72)
print("  • A7⁻(≤) 排除凹 f(√、2x-x²)  → 消除负结果(√)")
print("  • A4 排除凸 f(x²、x³)        → 论文已证(16/60 剖面)")
print("  • 故 A7⁻+A4 在变换族 {f∘ε_φ} 内只留 f=恒等 = 谱度量")
print("  • A7⁻ 比 A7(等式)弱(不等式⊂等式)，物理动机更保守自然")
print()
print("  ⚠ 诚实边界：A7⁻(单独)只给『凸泛函(≤)』，不锁定『线性』")
print("     → A7⁻ 单独不能推『唯一谱表示(对一般度量)』，只能排除凹度量")
print("     → 唯一谱表示需 A7⁻+A7⁺(=A7 等式) 或额外论证一般凸度量被 A4 排除")
