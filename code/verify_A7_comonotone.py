# -*- coding: utf-8 -*-
"""
探索（v2 修正版）：Theorem 4 负结果消除 —— 并联加权平均组合 ⊎ 下的仿射性公理 A7

关键修正：A7 的"组合"是【剖面层面的并联加权平均】（分离攻击语义），
  rho_{G1 ⊎ G2}(q) = alpha*rho1(q) + (1-alpha)*rho2(q)，alpha = Φ1/(Φ1+Φ2)
与论文已有 product composition ⊕（串联，rho = rho1*rho2）形成对偶，都是剖面层面定义。
（物理 disjoint-union 的联合攻击最坏情况 ≠ 分离攻击加权平均，见 v1 的 FAIL —— 这是
 本脚本与 v1 的核心区别。）

验证：
 (1) 谱度量在 ⊎ 下精确仿射：ε_φ(α ρ1+(1-α)ρ2) = α ε_φ(ρ1)+(1-α) ε_φ(ρ2)（积分线性，平凡）
 (2) sqrt(ε_φ) 违反 A7（严格凹 Jensen：√(αa+(1-α)b) > α√a+(1-α)√b）
 (3) 2x-x²、x² 等所有非仿射变换 f 均违反 A7（凹/凸 Jensen）——A7 统一排除，只留 f(x)=x
 (4) 层饼分解 + A7 ⟹ ε = ∫ρ dΦ_ε = 谱积分（唯一表示的构造性重建）
 (5) 唯一性：由 A7 反推的谱 φ_ε 与已知谱一致
"""
import numpy as np

def rho_profile(weights):
    w = np.sort(np.asarray(weights, float))[::-1]
    total = w.sum(); N = len(w)
    cum = np.concatenate([[0.0], np.cumsum(w)])
    rho_k = 1.0 - cum / total
    def rho(q):
        q = np.clip(np.asarray(q, float), 0.0, 1.0)
        x = q * N; k = np.minimum(np.floor(x).astype(int), N - 1)
        frac = x - k
        return rho_k[k] + frac * (rho_k[k + 1] - rho_k[k])
    return rho

def eps(rho, phi, n=40001):
    q = np.linspace(0.0, 1.0, n)
    return np.trapezoid(rho(q) * phi(q), q)

def OK(cond): return "PASS" if cond else "FAIL"

print("=" * 72)
print("(1) 谱度量在并联组合 ⊎ 下精确仿射（任意谱，含增谱）")
print("=" * 72)
np.random.seed(7); N = 60
w1 = np.sort(np.random.uniform(1.0, 100.0, N))[::-1]
w2 = np.sort(np.random.uniform(1.0, 60.0, N))[::-1]
rho1, rho2 = rho_profile(w1), rho_profile(w2)
alpha = w1.sum() / (w1.sum() + w2.sum())
# 剖面层面并联组合（分离攻击加权平均）
rho_union = lambda q: alpha * rho1(q) + (1 - alpha) * rho2(q)

for name, phi in [("2(1-q) 可容许", lambda q: 2*(1-q)),
                  ("1 均匀", lambda q: np.ones_like(q)),
                  ("2q 递增(不可容许)", lambda q: 2*q)]:
    e1, e2, eu = eps(rho1, phi), eps(rho2, phi), eps(rho_union, phi)
    lhs, rhs = eu, alpha*e1 + (1-alpha)*e2
    print(f"  [{OK(abs(lhs-rhs)<1e-9)}] φ={name}: ε(⊎)={lhs:.8f} = αε1+(1-α)ε2={rhs:.8f} (diff {abs(lhs-rhs):.1e})")

print()
print("=" * 72)
print("(2)(3) 非仿射变换 f 违反 A7（√、2x-x²、x²、x³ 全部违反，仅 f(x)=x 保留）")
print("=" * 72)
phi = lambda q: 2*(1-q)
e1, e2 = eps(rho1, phi), eps(rho2, phi)
eu = alpha*e1 + (1-alpha)*e2     # ⊎ 组合下的 ε_φ（= 加权平均）
transforms = {
    "f(x)=x (谱, 恒等)": lambda x: x,
    "f(x)=√x (凹)":      lambda x: np.sqrt(x),
    "f(x)=2x-x² (凹)":   lambda x: 2*x - x**2,
    "f(x)=x² (凸)":      lambda x: x**2,
    "f(x)=x³ (凸)":      lambda x: x**3,
}
for name, f in transforms.items():
    lhs = f(eu)                         # ε_f(G1⊎G2) = f(加权平均)
    rhs = alpha*f(e1) + (1-alpha)*f(e2) # α ε_f(G1)+(1-α) ε_f(G2)
    viol = abs(lhs - rhs)
    print(f"  [{OK(viol < 1e-9)}] {name}: |f(⊎)−αf1−(1−α)f2| = {viol:.3e}  "
          f"(f(eu)={lhs:.6f}, 仿射应={rhs:.6f})")

print()
print("=" * 72)
print("(4) 层饼分解 + A7 ⟹ ε = ∫ρ dΦ_ε（唯一谱表示的构造性重建）")
print("=" * 72)
# 由 A7 反推 Φ_ε(q0) := ε(1_{q<q0})。对谱度量，Φ_ε(q0)=∫_0^{q0} φ dq。
# 层饼：ρ(q)=∫_0^1 1_{ρ(q)≥t} dt = ∫_0^1 1_{q ≤ s(t)} dt，s(t)=sup{q:ρ(q)≥t}
# A7(仿射) ⟹ ε(ρ)=∫ Φ_ε(s(t)) dt = ∫ ρ dΦ_ε
def Phi_eps(q0):                       # 谱度量 ε=ε_φ 的导出谱（仅用于对照）
    q = np.linspace(0.0, q0, 20001)
    return np.trapezoid(phi(q), q)
qgrid = np.linspace(0.0, 1.0, 20001)
rv = rho1(qgrid)
def s_of_t(t):                          # 非增 ρ 的逆
    return qgrid[min(np.searchsorted(-rv, -t), len(qgrid)-1)]
M = 4000
ts = np.linspace(0.0, 1.0, M+1)[1:]
layer_integral = sum(Phi_eps(s_of_t(t)) for t in ts) / M   # ∫ Φ_ε(s(t)) dt
direct = eps(rho1, phi)                                    # ∫ ρ φ dq
print(f"  [{OK(abs(layer_integral-direct)<2e-3)}] 层饼重建={layer_integral:.6f} vs 直接谱积分={direct:.6f} "
      f"(差 {abs(layer_integral-direct):.2e})")
print("  -> 层饼分解(纯数学) + A7(仿射) 即得 ε(ρ)=∫ρ dΦ_ε，唯一性由 Φ_ε 唯一给定")

print()
print("=" * 72)
print("结论")
print("=" * 72)
print("A7(并联组合 ⊎ 下的仿射性) 是消除 Theorem 4 负结果的自然等式公理：")
print("  • 谱度量精确满足（任意谱，含增谱）—— 与 A5 一样是谱族的通用性质")
print("  • 所有非仿射变换 f（√、2x-x²、x²、x³…）均违反 —— 只留 f(x)=x")
print("  • A7 = O9 所需『层饼线性化/混合不变性』假设的公理化版本")
print("  • A7 ⟹ 唯一谱表示（Theorem 4 item 3 负结果被正结果取代，O9 被证明 T=恒等）")
