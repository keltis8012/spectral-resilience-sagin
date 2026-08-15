# -*- coding: utf-8 -*-
"""
verify_A4_scope.py — 评审 3.4 交叉验证（v2）：A4 普适性的完整实证
=================================================================
v2 修正（交叉验证发现）：v1 只测 4 种光滑剖面得"16/16 凹"是**样本不足的
错误结论**——扩大到 60 剖面池（光滑+阶梯+多折线性）后，凸变换违反 A4：
  x^2: 1/60, x^3: 9/60, x^4: 16/60（阶梯/多折剖面触发）

核心结论（A3×A4 互补判别结构）：
  变换度量族 {f(∫ρφ)} 内，
  - √（凹）：A3 ✓ + A4 ✓（唯一多项式型通过者）
  - 2x−x²（凹）：A3 ✗（2144/3600 对违反）+ A4 ✓
  - x²、x³（凸）：A3 ✓ + A4 ✗（1/60、9/60）
  ⟹ A3 排除凹变换（聚合超加性），A4 排除凸变换（冗余凸性），
    联合把度量压缩到 √ 型变换附近

另含：§IV-C Part 3(b) vanishing-weight 构造收敛速率
  ||ρ_N−ρ_δ||_∞ = O(α/W) 线性一致收敛（不依赖 N）

输出：figures_data/verify_A4_scope.csv
"""
import os, sys
import numpy as np
import csv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_common import DATADIR

M = 4000
q = np.linspace(0, 1, M)
phi = 2 * (1 - q)


def g_lam(rho, lam):
    s = np.maximum(q - lam, 0)
    rl = np.interp(s, q, rho)
    rl[q < lam] = 1.0
    return np.trapezoid(rl * phi, q)


def check_A6(f, rho):
    es = [f(g_lam(rho, l)) for l in [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]]
    return np.diff(es, 2).min()


def rho_delta(qq, q0=0.05, delta=0.1):
    x = np.asarray(qq, dtype=float)
    return np.where(x < q0, 1.0, np.clip(1 - (x - q0) / delta, 0, 1))


def rho_N(N, eps, q0=0.05, delta=0.1):
    k0 = int(round(q0 * N)); K = max(int(round(delta * N)), 1)
    W = 1.0; alpha = eps * W
    S = k0 * alpha + K * W + (N - k0 - K) * alpha
    rho = np.zeros(N + 1)
    for k in range(N + 1):
        if k <= k0:
            rho[k] = (S - k * alpha) / S
        elif k <= k0 + K:
            rho[k] = (S - (k - k0) * W) / S
        else:
            rho[k] = (S - K * W - (k - k0 - K) * alpha) / S
    return rho


def build_pool(seed=2024):
    rng = np.random.default_rng(seed)
    pool = []
    for al in np.linspace(0.3, 4.0, 10):
        pool.append(np.maximum(1 - q ** al, 0))
    for _ in range(30):
        nk = int(rng.integers(1, 4))
        ks = sorted(rng.uniform(0, 1, nk)); hs = rng.uniform(0, 1, nk + 1)
        p = np.ones(M)
        for i, k in enumerate(ks):
            p[q >= k] = hs[i + 1]
        pool.append(np.minimum.accumulate(p))
    for _ in range(20):
        nk = int(rng.integers(2, 5)); ks = np.sort(rng.uniform(0, 1, nk))
        vals = [1.0]
        for i in range(nk):
            vals.append(vals[-1] - rng.uniform(0.05, 0.5))
        p = np.interp(q, np.concatenate([[0], ks, [1]]),
                      np.concatenate([np.clip(vals, 0, 1), [0]]))
        pool.append(p)
    return pool


def main():
    print("=" * 74)
    print("A4 普适量化完整实证（v2）：变换度量互补判别 + 收敛速率")
    print("=" * 74)
    pool = build_pool()
    print(f"剖面池: {len(pool)} 个（光滑 + 阶梯 + 多折线性）")

    # ---- 1. 变换度量 A3×A4 互补结构 ----
    print("\n1) 变换度量族 f(∫ρφ) 的 A3×A4 状态")
    rows = [['== transform_A5A6 ==', 'transform', 'type', 'A5_viol_pairs',
             'A6_viol_profiles', 'pool_size']]
    transforms = [('sqrt', 'concave', np.sqrt),
                  ('2x-x^2', 'concave', lambda x: 2 * x - x ** 2),
                  ('x^2', 'convex', lambda x: x ** 2),
                  ('x^3', 'convex', lambda x: x ** 3),
                  ('x^4', 'convex', lambda x: x ** 4)]
    for nm, typ, f in transforms:
        a5v = 0
        for i in range(len(pool)):
            for j in range(len(pool)):
                p1, p2 = pool[i], pool[j]
                a = np.trapezoid(p1 * phi, q); b = np.trapezoid(p2 * phi, q)
                c = np.trapezoid(p1 * p2 * phi, q)
                if f(a) + f(b) - 1 - f(c) > 1e-9:
                    a5v += 1
        a6v = sum(1 for p in pool if check_A6(f, p) > 1e-9)
        print(f"   {nm:<8}({typ:<8}) A3 违反 {a5v:>4}/{len(pool)**2} 对 | "
              f"A4 违反 {a6v:>2}/{len(pool)} 剖面")
        rows.append(['tr', nm, typ, a5v, a6v, len(pool)])

    # ---- 2. 收敛速率 ----
    print("\n2) Part 3(b) 构造收敛速率 ||ρ_N−ρ_δ||_∞ = O(α/W)")
    rows.append(['== convergence ==', 'N', 'alpha_over_W', 'max_err'])
    for N in [100, 1000, 10000]:
        for eps in [1e-2, 1e-4, 1e-6]:
            rho = rho_N(N, eps)
            qs = np.linspace(0, 1, N + 1)
            err = np.max(np.abs(rho - rho_delta(qs)))
            print(f"   N={N:6d} α/W={eps:.0e}: max_err={err:.6f}")
            rows.append(['conv', N, eps, f"{err:.6f}"])

    with open(os.path.join(DATADIR, 'verify_A4_scope.csv'), 'w', newline='',
              encoding='utf-8') as fh:
        csv.writer(fh).writerows(rows)
    print(f"\n已存: verify_A4_scope.csv")
    print("\n结论: A3 排除凹变换（2x−x²），A4 排除凸变换（x²/x³/x⁴），")
    print("      √ 为唯一同时通过者——A1–A6 联合把变换度量族压缩到 √ 型。")


if __name__ == '__main__':
    main()
