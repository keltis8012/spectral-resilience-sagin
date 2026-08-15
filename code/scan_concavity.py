#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""系统性扫描：剖面形状 × φ 形状 → 冗余凹性判别"""
import numpy as np

def second_deriv(r, rho_fn, phi_fn, M=20000, h=1e-4):
    def eps_val(rr):
        q = np.linspace(0, 1, M)
        rho_shift = np.array([rho_fn(max(0.0, qq - rr)) for qq in q])
        phi = np.array([phi_fn(qq) for qq in q])
        return np.trapezoid(rho_shift * phi, q)
    return (eps_val(r + h) - 2 * eps_val(r) + eps_val(r - h)) / h ** 2

# 剖面族（不同凸性）：rho(q) = 1 - q^a, a 控制凸性
# a<1: 凸剖面（rho'负得少，二阶导为正）; a>1: 凹剖面; a=1: 线性
rho_fams = {
    "rho=1-q^0.5 (凸)": lambda a: (lambda q: 1 - q ** 0.5),
    "rho=1-q^0.8 (凸)": lambda a: (lambda q: 1 - q ** 0.8),
    "rho=1-q (线性)":  lambda a: (lambda q: 1 - q),
    "rho=1-q^1.5 (凹)": lambda a: (lambda q: 1 - q ** 1.5),
    "rho=1-q^2 (凹)":  lambda a: (lambda q: 1 - q ** 2),
}
# φ 族
phi_fams = {
    "phi=2(1-q) 递减线性": lambda q: 2 * (1 - q),
    "phi=3(1-q)^2 递减凸": lambda q: 3 * (1 - q) ** 2,
    "phi=1.5(1-q)^0.5 递减凹": lambda q: 1.5 * (1 - q) ** 0.5,
    "phi=1 均匀": lambda q: np.ones_like(q),
    "phi=2q 递增线性": lambda q: 2 * q,
    "phi=3q^2 递增凸": lambda q: 3 * q ** 2,
}

print("扫描：剖面形状 × φ 形状 → r∈[0.05,0.9] 的二阶导符号（凹<0 / 凸>0）")
print("=" * 100)
print(f"{'':<16}{'':<20}" + "".join(f"{k:>14}" for k in phi_fams))
for rho_name, rho_maker in rho_fams.items():
    rho_f = rho_maker(None)
    row = []
    for phi_name, phi_f in phi_fams.items():
        signs = [second_deriv(r, rho_f, phi_f) for r in (0.1, 0.3, 0.5, 0.7, 0.9)]
        pattern = "凹" if all(s <= 1e-6 for s in signs) else \
                  ("凸" if all(s >= -1e-6 for s in signs) else "混合")
        row.append(pattern)
    print(f"{rho_name:<16}{'':<20}" + "".join(f"{x:>14}" for x in row))

print()
print("解读：")
print("  递减 φ 列应全'凹'？递增 φ 列应全'凸'？—— 检验定理 3 的普适性")
