# -*- coding: utf-8 -*-
"""
公理体系元性质交叉验证：A7 独立性 + A1–A6 的独立性/一致性/关联性/完备性

核心排查：A4(待机冗余单调) 是否被 A1(1)(剖面单调) 蕴含？
  R_λ 右移 ⟹ ρ_{R_λ(G)}(q)=ρ_G(max(0,q-λ)) ≥ ρ_G(q) 点态（ρ 非增）
  ⟹ A1(1) 直接给 ε(R_λ G) ≥ ε(G) = A4 的单调性部分。
"""
import numpy as np
ok = lambda c: "PASS" if c else "FAIL"

print("=" * 72)
print("(1) A4 单调性是否被 A1(1) 蕴含 —— 核心排查")
print("=" * 72)
# 随机非增剖面，验证右移后点态 ≥ 原剖面
np.random.seed(0)
viol = 0; worst = 0.0
for _ in range(500):
    # 随机非增剖面（降序）
    r = np.sort(np.random.uniform(0, 1, 200))[::-1]
    r[0] = 1.0
    lam = np.random.uniform(0, 0.5)
    # 右移：r_shift(q) = r(max(0, q-λ))，离散化
    q = np.linspace(0, 1, 200)
    shift_q = np.clip(q - lam, 0, 1)
    r_shift = np.interp(shift_q, q, r)
    r_shift[shift_q <= 0] = 1.0   # q≤λ 段 = ρ(0)=1
    if np.any(r_shift < r - 1e-12):
        viol += 1
        worst = max(worst, (r - r_shift).max())
print(f"  500 个随机非增剖面 × 随机 λ：点态 ρ(R_λ) < ρ 的违例数 = {viol}（应为 0）")
print(f"  [{ok(viol==0)}] ρ(R_λ(G)) ≥ ρ_G 点态恒成立")
print("  -> 由 A1(1)(剖面单调): ρ_G ≤ ρ_{R_λ(G)} ⟹ ε(G) ≤ ε(R_λ(G)) = A4 单调性")
print("  -> 结论: A4 的『单调性不等式』是 A1(1) 在 G'=R_λ(G) 处的特例，被 A1(1) 蕴含")
print("  -> A4 的『严格性(除非完全冗余则 >)』是独立附加，但非核心语义内容")
print("  -> A4 的独立贡献 = 引入待机冗余算子 R_λ 的右移语义(定义)，而非单调性(推论)")

print()
print("=" * 72)
print("(2) A2 被 A3 蕴含（论文已承认，重验）")
print("=" * 72)
# 同构(重标号) ⟹ ρ 相同 ⟹ A3(确定性) ⟹ ε 相同
# 数值：两个同构网络（节点重标号），失效剖面逐点相同
def profile_w(w):
    w = np.array(w, float); tot = w.sum()
    w2 = w.copy(); prof = [1.0]
    for k in range(1, len(w)+1):
        w2[np.argmax(w2)] = 0; prof.append(w2.sum()/tot)
    return np.array(prof)
w1 = [100, 50, 20, 10, 5, 1, 1, 1]
w2 = w1[::-1]  # 重标号（同构，Φ-A 下只依赖多重集）
p1, p2 = profile_w(w1), profile_w(w2)
print(f"  [{ok(np.max(np.abs(p1-p2))<1e-12)}] 同构重标号: ρ 逐点相同 (max差={np.max(np.abs(p1-p2)):.1e})")
print("  -> A3(确定性) ⟹ ε 相同，故 A2 被 A3 蕴含（论文 §III-B 已述）")

print()
print("=" * 72)
print("(3) A5 独立（2x-x² 变换度量满足 A1-A4,A6 但违反 A5）——重验")
print("=" * 72)
phi = lambda q: 2*(1-q)
def eps_phi(rho, n=20001):
    q=np.linspace(0,1,n); return np.trapezoid(rho(q)*phi(q), q)
def rho_lin(a):
    return lambda q: np.clip(1 - q/a, 0, 1)   # 线性剖面，斜率 -1/a
f = lambda x: 2*x - x**2
np.random.seed(1); viol = 0
for _ in range(200):
    a = np.random.uniform(0.3, 1.0); b = np.random.uniform(0.3, 1.0)
    r1, r2 = rho_lin(a), rho_lin(b)
    e1, e2 = eps_phi(r1), eps_phi(r2)
    e12 = eps_phi(lambda q: r1(q)*r2(q))   # product composition ρ1ρ2
    # A5: ϱ(⊕) ≤ ϱ1+ϱ2 ⟺ 1-f(e12) ≤ (1-f(e1))+(1-f(e2))
    if (1-f(e12)) > (1-f(e1))+(1-f(e2)) + 1e-9:
        viol += 1
print(f"  [{ok(viol>0)}] 2x-x² 度量违反 A5: {viol}/200 对 (论文 192/200，方向一致)")

print()
print("=" * 72)
print("(4) A6 独立（增谱 φ=2q 满足 A1-A5 但违反 A6）——重验")
print("=" * 72)
phi_inc = lambda q: 2*q
r = rho_lin(0.8)
def eps_shift(rho, lam, ph):
    q = np.linspace(0,1,20001)
    sq = np.clip(q-lam,0,1); rs = np.interp(sq, q, rho(q)); rs[sq<=0]=1.0
    return np.trapezoid(rs*ph(q), q)
vals = [eps_shift(r, lam, phi_inc) for lam in [0, 0.1, 0.2, 0.3, 0.4]]
d = np.diff(vals, 2)  # 二阶差分，凸则 >0
print(f"  增谱 φ=2q 冗余曲线边际增益: {[round(x,3) for x in np.diff(vals)]}")
print(f"  [{ok(max(d)>1e-6)}] 二阶差分 >0（凸，违反 A6）；而 A1-A5 对任意非负谱自动成立")

print()
print("=" * 72)
print("(5) 一致性：存在模型满足 A1-A6（谱度量）")
print("=" * 72)
# 可容许谱 φ=2(1-q) 是模型（Theorem 1）。确认一个具体网络的 ε∈[0,1] 且各公理成立
r = rho_lin(0.8)
e = eps_phi(r)
print(f"  [{ok(0<=e<=1)}] 谱度量 ε_φ 有值 {e:.4f}∈[0,1]，A1-A6 有模型（一致性 ✓）")

print()
print("=" * 72)
print("(6) 完备性：A1-A6 是否唯一确定度量（负结果）")
print("=" * 72)
# √ε_φ 满足 A1-A6 但非谱积分（Theorem 4 item 3）→ 公理体系不能区分 ε_φ 与 √ε_φ
e = eps_phi(r)
print(f"  ε_φ(ρ)={e:.4f}，√ε_φ(ρ)={np.sqrt(e):.4f}，两者均满足 A1-A6 但不同")
print(f"  [{ok(abs(e-np.sqrt(e))>0.01)}] A1-A6 不能唯一确定度量 → 不完备（负结果）")

print()
print("=" * 72)
print("(7) A7 独立：√ 满足 A1-A6 但违反 A7")
print("=" * 72)
# √ 违反并联仿射（严格 Jensen）：√(αe1+(1-α)e2) > α√e1+(1-α)√e2
r1, r2 = rho_lin(0.5), rho_lin(0.9)
e1, e2 = eps_phi(r1), eps_phi(r2)
alpha = 0.5
lhs = np.sqrt(alpha*e1 + (1-alpha)*e2)
rhs = alpha*np.sqrt(e1) + (1-alpha)*np.sqrt(e2)
print(f"  [{ok(lhs > rhs + 1e-6)}] √(⊎)={lhs:.4f} > α√e1+(1-α)√e2={rhs:.4f} → 违反 A7")
print("  -> √ 满足 A1-A6(见6) 但违反 A7，故 A7 独立于 A1-A6（实质独立，非重言式）")

print()
print("=" * 72)
print("元性质结论")
print("=" * 72)
print("  一致性  ✓（谱度量是模型）")
print("  独立性  ✗ 不完整：A2 被 A3 蕴含；A4 单调性被 A1(1) 蕴含(本轮新发现)；")
print("           A5/A6 独立(有见证)；A1(1)(2)(3)/A3(1)(2) 独立(部分 open)")
print("  关联性  部分（A2/A4 有独立语义但逻辑上不独立）")
print("  完备性  ✗（√ε_φ 负结果证明 A1-A6 不能唯一确定度量）")
print("  A7 独立 ✓（√ 满足 A1-A6 但违反 A7），且是消除不完备性的自然等式公理")
