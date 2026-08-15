# -*- coding: utf-8 -*-
"""
Theorem 2 Part 2 理想化假设鸿沟 —— 交叉验证

问题：Part 2 下界方向（∫φ=1 强制）依赖不可实现的 ρ_G≡1 点值语义。
修正思路（方案一）：用"sup ε = 1"替代"ε(ρ≡1)=1"，用 Φ_max 泛函的 G_N 逼近合法化极限。

验证：
 (1) Φ-A 可容许泛函 Φ_max 的 G_N 逼近：ε_φ(G_N) → ∫φ（dominated convergence）
 (2) ∫φ<1 时 sup ε_φ = ∫φ < 1（违反 A1-3' 的 sup=1）；∫φ=1 时 sup ε_φ = 1
 (3) 对照：Φ-B(GCC) 下"核心+孤立节点"无法逼近 ρ≡1（max 语义）——说明必须用 Φ_max
"""
import numpy as np

def rho_GN(N, q):
    """G_N: N 个等权重节点，Φ_max=max 权重。
       ρ(k/N)=1 for k=0..N-1, 0 for k=N；piecewise-linear 连续化。"""
    q = np.asarray(q, float)
    r = np.ones_like(q)
    # q > (N-1)/N 时：ρ = N(1-q)（从 1 线性降到 0）
    tail = q > (N - 1) / N
    r[tail] = np.maximum(0.0, N * (1 - q[tail]))
    return r

def eps_GN(N, phi, n=200001):
    q = np.linspace(0, 1, n)
    return np.trapezoid(rho_GN(N, q) * phi(q), q)

print("=" * 72)
print("(1) Φ_max 泛函 G_N 逼近 ρ→1：ε_φ(G_N) → ∫φ")
print("=" * 72)
for name, phi, target in [
    ("φ=2(1-q), ∫φ=1", lambda q: 2*(1-q), 1.0),
    ("φ=1, ∫φ=1",       lambda q: np.ones_like(q), 1.0),
    ("φ=0.5, ∫φ=0.5",   lambda q: 0.5*np.ones_like(q), 0.5),
    ("φ=2q, ∫φ=1",      lambda q: 2*q, 1.0),
]:
    print(f"  {name}:")
    for N in [10, 100, 1000, 10000]:
        e = eps_GN(N, phi)
        print(f"    N={N:6d}: ε_φ(G_N)={e:.6f}  |ε−∫φ|={abs(e-target):.2e}")

print()
print("=" * 72)
print("(2) sup ε_φ = ∫φ：上确界可达性")
print("=" * 72)
# ε_φ(G) = ∫ρ_G φ ≤ ∫φ（因为 ρ≤1）；G_N 使 ε_φ(G_N)→∫φ，故 sup=∫φ
print("  ρ_G ≤ 1 ⟹ ε_φ(G) = ∫ρ_Gφ ≤ ∫φ = 上界")
print("  G_N(Φ_max) ⟹ ε_φ(G_N)→∫φ ⟹ 上界可达 ⟹ sup_G ε_φ(G) = ∫φ")
print("  故：∫φ<1 时 sup ε_φ<1（违反 A1-3' 的 sup=1）；∫φ=1 时 sup ε_φ=1（满足）")
print("  修正后 Part 2 下界方向：∫φ = sup ε_φ = 1（由 A1-3' 的 sup=1），不依赖 ρ≡1 可实现")

print()
print("=" * 72)
print("(3) 对照：Φ-B(GCC) 下『核心+孤立节点』无法逼近 ρ≡1")
print("=" * 72)
# 核心 K_c + t 孤立节点，N=c+t，Φ=GCC=c
# ρ(k/N) = max(c-k,0)/c = max(1-k/c,0)，连续化 ρ(q)=max(1-qN/c,0)
# 取 t→∞(c 固定): c/N→0, 对 q>0 有 qN/c→∞, 故 ρ(q)→0 (而非→1)
c = 5
for t in [10, 100, 1000]:
    N = c + t
    q = 0.01  # 固定小比例移除
    rho = max(1 - q*N/c, 0)
    print(f"  K_{c} + {t} 孤立节点 (N={N}): ρ(q=0.01)={rho:.4f}  (→0 而非→1)")
print("  -> GCC 的 max 语义：核心占比 c/N→0 时，移除核心即摧毁 GCC，ρ→0")
print("  -> 故 Φ-B 下无 ρ→1 逼近；方案一必须用 Φ_max(可容许泛函)，而非 Φ-B")
print("  -> 关键：A1-A4 对所有可容许泛函成立，Φ_max 的 G_N 反例足以强制 ∫φ=1")
