#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
O2'' 严格推导：冗余平移下谱弹性的凹性判别
==========================================
解析推导：ε_φ(R_r(G)) = Φ(r) + ∫₀^{1-r} ρ(s)φ(s+r)ds, Φ(r)=∫₀^r φ

二阶导（莱布尼茨，已验证数值吻合）：
ε''(r) = φ'(r) + ρ'(1-r)·φ(1) − ρ(1-r)·φ'(1) + ∫₀^{1-r} ρ(s)·φ''(s+r) ds

需要找到：ε''(r) ≤ 0 的精确条件（对 r, ρ, φ 的联合）。
"""
import numpy as np

def second_deriv(r, rho_fn, phi_fn, M=20000, h=1e-4):
    def eps_val(rr):
        q = np.linspace(0, 1, M)
        rho_shift = np.array([rho_fn(max(0.0, qq - rr)) for qq in q])
        phi = np.array([phi_fn(qq) for qq in q])
        return np.trapezoid(rho_shift * phi, q)
    return (eps_val(r + h) - 2 * eps_val(r) + eps_val(r - h)) / h ** 2

# 用解析式逐项分析：哪一项导致递增 φ 在凸剖面下凸？
def term_analysis(r, rho_fn, phi_fn, h=1e-5):
    phi1_r = (phi_fn(r + h) - phi_fn(r - h)) / (2 * h)                    # φ'(r)
    rho1_1m = (rho_fn(1 - r + h) - rho_fn(1 - r - h)) / (2 * h)          # ρ'(1-r)
    phi_1 = phi_fn(1)
    rho_1m = rho_fn(1 - r)
    phi1_1 = (phi_fn(1 + h) - phi_fn(1 - h)) / (2 * h)                    # φ'(1)
    s = np.linspace(0, 1 - r, 5000)
    def phi2_at(t): return (phi_fn(t + h) - 2 * phi_fn(t) + phi_fn(t - h)) / h ** 2
    integral = np.trapezoid(np.array([rho_fn(ss) * phi2_at(ss + r) for ss in s]), s)
    return {
        "phi'(r)": phi1_r,
        "rho'(1-r)phi(1)": rho1_1m * phi_1,
        "-rho(1-r)phi'(1)": -rho_1m * phi1_1,
        "integral rho*phi''": integral,
    }

print("逐项分析：rho=1-q^0.5(凸), phi=2q(递增) → 哪里导致凸？")
print("=" * 70)
rho_f = lambda q: 1 - q ** 0.5
phi_f = lambda q: 2 * q
for r in [0.1, 0.5, 0.9]:
    t = term_analysis(r, rho_f, phi_f)
    total = sum(t.values())
    print(f"r={r:.1f}: 总ε''={total:+.4f}")
    for k, v in t.items():
        print(f"    {k:<22}{v:+.4f}")
    print()

print("关键观察：")
print("  φ'(r) 项：递增 φ 时为正（不利，推凸）")
print("  ∫ρφ'' 项：φ''=0（线性φ）时为 0；凸 φ 时为正（推凸）")
print("  ρ'(1-r)φ(1)：ρ 凸时 ρ' 的负值小（不利）")
print("  → 凹剖面 ρ'(1-r) 负得大，可抵消 φ'(r)>0 → 递增 φ 也凹")
