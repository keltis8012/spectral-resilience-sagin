#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""验证冗余平移下谱弹性的二阶导与凹性"""
import numpy as np

def second_deriv(r, rho_fn, phi_fn, M=20000, h=1e-4):
    def eps_val(rr):
        q = np.linspace(0, 1, M)
        rho_shift = np.array([rho_fn(max(0.0, qq - rr)) for qq in q])
        phi = np.array([phi_fn(qq) for qq in q])
        return np.trapezoid(rho_shift * phi, q)
    return (eps_val(r + h) - 2 * eps_val(r) + eps_val(r - h)) / h ** 2

def analytic_d2(r, rho_fn, phi_fn, dphi=None, d2phi=None, M=4000, h=1e-5):
    """解析二阶导：eps'' = phi'(r) + rho'(1-r)phi(1) - rho(1-r)phi'(1) + ∫₀^{1-r} rho(s) phi''(s+r) ds"""
    # 数值求 phi 的导数（通用）
    phi1 = (phi_fn(r + h) - phi_fn(r - h)) / (2 * h)
    phi1_at1 = (phi_fn(1 + h) - phi_fn(1 - h)) / (2 * h)
    rho_1m = rho_fn(1 - r)
    # rho'(1-r)
    rho1_1m = (rho_fn(1 - r + h) - rho_fn(1 - r - h)) / (2 * h)
    phi_1 = phi_fn(1)
    # ∫₀^{1-r} rho(s) phi''(s+r) ds
    s = np.linspace(0, 1 - r, M)
    ds = s[1] - s[0]
    # phi'' 数值
    def phi2_at(t):
        return (phi_fn(t + h) - 2 * phi_fn(t) + phi_fn(t - h)) / h ** 2
    integrand = np.array([rho_fn(ss) * phi2_at(ss + r) for ss in s])
    integral = np.trapezoid(integrand, s)
    return phi1 + rho1_1m * phi_1 - rho_1m * phi1_at1 + integral

print("验证解析式 vs 数值二阶导")
print("=" * 70)
for rho_name, rho_f in [("rho=1-q^1.5", lambda q: 1 - q ** 1.5),
                        ("rho=1-q^0.7", lambda q: 1 - q ** 0.7)]:
    for phi_name, phi_f in [("phi=2(1-q) 递减", lambda q: 2 * (1 - q)),
                            ("phi=1 均匀", lambda q: np.ones_like(q)),
                            ("phi=2q 递增", lambda q: 2 * q)]:
        print(f"{rho_name}, {phi_name}:")
        for r in [0.1, 0.3, 0.5, 0.7]:
            num = second_deriv(r, rho_f, phi_f)
            ana = analytic_d2(r, rho_f, phi_f)
            tag = "凹" if num <= 1e-6 else "凸"
            print(f"  r={r:.1f}: num={num:+.4f} ana={ana:+.4f} ({tag})")
print("=" * 70)
print("预期：递减 phi -> 凹(<=0)，递增 phi -> 凸(>0)")
