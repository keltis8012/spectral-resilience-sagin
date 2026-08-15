# -*- coding: utf-8 -*-
"""交叉验证（续）: 指示网络族构造是否真的收敛到 1_[0,q0]（系统确认）"""
import numpy as np

phi = lambda x: 2 * (1 - x)

def prof_cont(N, q0, alpha, M=4000):
    """Φ-A 两级权重 (α×q0N, 1×(1-q0)N) 的最坏剖面（删大权重优先）+ 连续化"""
    n_alpha = int(round(q0 * N))
    ws = [alpha] * n_alpha + [1.0] * (N - n_alpha)
    ws_sorted = sorted(ws, reverse=True)   # 最坏: 先删大权重
    W = sum(ws_sorted)
    cum = np.cumsum([0.0] + ws_sorted)
    p = 1.0 - cum / W
    q = np.linspace(0, 1, M)
    return np.interp(q, np.linspace(0, 1, N + 1), p)

print('论文 item 2 声称: 剖面 → 1_[0,q0] ⟹ ε_φ(N(q0)) → ∫₀^q0 φ')
print('若构造错误（最坏先删大权重）: 剖面 → max(1-q/(1-q0), 0) ⟹ ε_φ → ∫₀^{1-q0}(1-q/(1-q0))φ')
print()
print('q0    ε_φ(N(q0)) α=1e-6  论文声称值∫₀^q0φ  实际三角值∫₀^{1-q0}(1-q/(1-q0))φ')
for q0 in [0.2, 0.3, 0.5, 0.7]:
    N = 400
    eps_num = np.trapezoid(prof_cont(N, q0, 1e-6) * phi(np.linspace(0,1,4000)), np.linspace(0,1,4000))
    eps_num /= np.trapezoid(phi(np.linspace(0,1,4000)), np.linspace(0,1,4000))
    claimed = 2*q0 - q0**2
    # 实际三角: max(1-q/(1-q0),0) 的积分
    q = np.linspace(0, 1, 4000)
    tri = np.maximum(1 - q/(1-q0), 0)
    actual = np.trapezoid(tri*phi(q), q)/np.trapezoid(phi(q), q)
    print('%.2f  %.6f           %.6f          %.6f' % (q0, eps_num, claimed, actual))
print()
print('判定: 数值与"实际三角值"吻合 ⟹ 构造收敛到 max(1-q/(1-q0),0) 而非 1_[0,q0] ⟹ item 1/2 论证前提不成立')
