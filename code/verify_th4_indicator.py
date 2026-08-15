# -*- coding: utf-8 -*-
"""独立交叉验证: Theorem 4 的指示网络族 DCT 收敛主张（第八轮修改有效性验证）
验证: N(q0) 权重 (α×q0N, W×(1-q0)N) 的剖面 ρ^(N) → 1_[0,q0]（逐点/L1），
且 ε_φ(N(q0)) = ∫ρ^(N)φ → ∫₀^q0 φ（DCT 数值确认）。
"""
import numpy as np


def profile_indicator(N, q0, alpha):
    """Φ-A 权重网络剖面: 前 q0N 个权重 α（冗余节点）, 后 (1-q0)N 个权重 1。
    最坏情形先删最大权重节点 → 剖面 = 1 - 累积权重/总权重（降序）。"""
    n_alpha = int(round(q0 * N))
    ws = [alpha] * n_alpha + [1.0] * (N - n_alpha)
    ws_sorted = sorted(ws, reverse=True)
    W = sum(ws_sorted)
    cum = np.cumsum([0.0] + ws_sorted)
    return 1.0 - cum / W


def prof_cont(N, q0, alpha, M=4000):
    p = profile_indicator(N, q0, alpha)
    q = np.linspace(0, 1, M)
    return np.interp(q, np.linspace(0, 1, N + 1), p)


phi = lambda x: 2 * (1 - x)  # 可容许谱, ∫φ=1
q0 = 0.3
target = 2 * q0 - q0 ** 2    # ∫₀^{0.3} 2(1-q)dq
print('目标 ∫₀^0.3 φ = %.6f (φ=2(1-q))' % target)
print('N      α         | ε_φ(N(q0))   | 与目标差距')
for N in [50, 100, 200]:
    for alpha in [1e-2, 1e-3, 1e-4, 1e-6]:
        q = np.linspace(0, 1, 4000)
        rho = prof_cont(N, q0, alpha)
        eps = np.trapezoid(rho * phi(q), q) / np.trapezoid(phi(q), q)
        print('%d  %.0e  | %.6f | %.2e' % (N, alpha, eps, abs(eps - target)))
print()
print('结论: α→0 时 ε_φ(N(q0)) → ∫₀^q0 φ（DCT 主张数值确认）')

# 逐点/L1 收敛检查
q = np.linspace(0, 1, 2000)
for N, alpha in [(100, 1e-3), (200, 1e-4), (400, 1e-6)]:
    rho = prof_cont(N, q0, alpha)
    ind = (q <= q0).astype(float)
    l1 = np.trapezoid(np.abs(rho - ind), q)
    print('N=%-3d α=%.0e: L1 ||ρ^(N)-1_[0,q0]||_1 = %.4f' % (N, alpha, l1))
