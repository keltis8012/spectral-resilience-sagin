# -*- coding: utf-8 -*-
"""
认真尝试：A1-1 是否可由 A3+A4+归一化推出？
关键数值实验：
  1. A3 单独是否排斥非单调（找一个"违反 A1-1 但满足 A3+A1-2/A1-3"的 ε）
  2. A4 单独是否排斥非单调
  3. A3+A4 联合是否排斥非单调（见证搜索）
候选：标量变换 g(x)=x²+(a-1)x+1-a（凸、非单调、ε(1)=1），x=∫ρφ。
"""
import numpy as np

M = 400
q = np.linspace(0, 1, M)
phi = lambda t: 2*(1-t)
def x_of(rho): return np.trapezoid(rho * phi(q), q)
def shift(rho, lam):
    o = np.empty(M)
    for i, t in enumerate(q):
        s = t - lam
        o[i] = 1.0 if s < 0 else np.interp(s, q, rho)
    return o
def gen_profile(rng, kinks=4):
    xs = np.sort(rng.uniform(0,1,kinks)); ys = np.sort(rng.uniform(0,1,kinks))[::-1]
    xs = np.concatenate([[0],xs,[1]]); ys = np.concatenate([[1],ys,[0]])
    return np.interp(q, xs, ys)

print("="*74)
print("实验 1：标量变换 g(x)=x²+(a-1)x+1-a（凸非单调，ε(1)=1）")
print("       检验 A1-1违反 / A3 / A4，分离 A3 与 A4 对非单调的排斥")
print("="*74)
for a in [0.1, 0.3, 0.5, 0.7]:
    rng = np.random.default_rng(7)
    def eps(rho):
        x = x_of(rho)
        return x**2 + (a-1)*x + 1-a
    viol_mon = 0
    for _ in range(4000):
        r1 = gen_profile(rng); r2 = gen_profile(rng)
        if np.all(r1 <= r2 + 1e-9) and eps(r1) > eps(r2) + 1e-9:
            viol_mon += 1
    viol_a3 = 0
    for _ in range(8000):
        r1 = gen_profile(rng); r2 = gen_profile(rng)
        r12 = r1*r2
        if (1-eps(r12)) > (1-eps(r1)) + (1-eps(r2)) + 1e-6:
            viol_a3 += 1
    lam = np.linspace(0, 0.4, 9)
    viol_a4 = 0
    for _ in range(2000):
        r = gen_profile(rng)
        vals = [eps(shift(r,l)) for l in lam]
        if np.max(np.diff(vals, n=2)) > 1e-5:
            viol_a4 += 1
    lo = hi = 0
    for _ in range(500):
        e = eps(gen_profile(rng))
        if e < -1e-6: lo += 1
        if e > 1+1e-6: hi += 1
    print(f"  a={a}: A1-1违反={viol_mon}/4000, A3违反={viol_a3}/8000, "
          f"A4违反={viol_a4}/2000, ε<0={lo}, ε>1={hi}, ε(ρ≡1)={eps(np.ones(M)):.2f}")

print()
print("="*74)
print("实验 2：A3 单独是否排斥非单调？")
print("  找满足 A3+A1-2/A1-3 但违反 A1-1 的度量（不管 A4）")
print("="*74)
# ε = x²+(a-1)x+1-a 的 A3 在实验1里看；若 A3违反=0 但 A1-1违反>0，则 A3 单独不排斥非单调
print("  结论取决于实验1：若某 a 使 A3违反=0 且 A1-1违反>0，则 A3 单独不推单调。")
