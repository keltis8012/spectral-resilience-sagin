# -*- coding: utf-8 -*-
"""
交叉验证：验证本轮两处改进"有效且真实"
  (A) 摘要量纲修复 —— 独立复算 0.32 单位尺度位移、193% 相对变化、同质对照 0.6667
  (B) Theorem 4 探索 —— A7 仿射性 / sqrt 违反 / 层饼分解，用独立实现+解析闭式
      + 理论交叉验证（连续性假设的必要性、A6 的必要性、共单调退化）
独立于 verify_claims.py 与 verify_A7_comonotone.py 的实现路径。
"""
import numpy as np

def FAIL(n): return 0
ok = lambda c: "PASS" if c else "FAIL"

# =====================================================================
# (A) 摘要数字独立复算（闭式解析 + 高分辨率数值，双重独立）
# =====================================================================
print("=" * 72)
print("(A) A2 敏感性数字独立复算（Φ-A，φ=2(1-q)，12 节点）")
print("=" * 72)

def rho_sorted(weights):
    w = np.sort(np.asarray(weights, float))[::-1]
    tot = w.sum(); N = len(w)
    cum = np.concatenate([[0.0], np.cumsum(w)])
    return 1.0 - cum / tot, N   # rk[k] = ρ(k/N)

def eps_phi_linear_closed(rk, N):
    """φ=2(1-q) 下 ∫ρ(q)φ(q)dq 的分段线性解析闭式"""
    s = 0.0
    for k in range(N):
        a, b = k / N, (k + 1) / N
        r0, r1 = rk[k], rk[k + 1]
        slope = N * (r1 - r0); c = r0 - slope * a
        F = lambda x: c * (x - x*x/2) + slope * (x*x/2 - x**3/3)
        s += 2 * (F(b) - F(a))
    return s

def eps_uniform_closed(rk, N):
    """φ=1 下 ∫ρ(q)dq 的分段线性解析闭式（梯形和）"""
    return np.trapezoid(rk, np.linspace(0, 1, N + 1))

# 12 节点：orig=3×100+9×1；swap=9×100+3×1；hom=12×1
cases = {
    "orig(3×100+9×1)": [100, 100, 100] + [1]*9,
    "swap(9×100+3×1)": [100]*9 + [1, 1, 1],
    "hom(12×1)":        [1]*12,
}
res = {}
for name, w in cases.items():
    rk, N = rho_sorted(w)
    res[name] = (eps_phi_linear_closed(rk, N), eps_uniform_closed(rk, N))

e_o = res["orig(3×100+9×1)"][0]
e_s = res["swap(9×100+3×1)"][0]
e_h = res["hom(12×1)"][0]
print(f"  φ=2(1-q): orig={e_o:.4f}  swap={e_s:.4f}  Δ={e_s-e_o:.4f}  hom={e_h:.4f}")
print(f"  [{ok(abs(e_o-0.2462)<0.001 and abs(e_s-0.5639)<0.001 and abs(e_h-0.6667)<0.001)}] "
      f"与论文 0.2462/0.5639/0.6667 一致")
print(f"  [{ok(abs((e_s-e_o)-0.318)<0.002)}] 单位尺度位移 Δ=0.318（摘要 '0.32 on the unit scale' 属实）")

# 193% 相对变化（均匀谱，500:1 权重比）
r500o, N = rho_sorted([500, 500, 500] + [1]*9)   # 卫星:地面 = 500:1
r500s, _ = rho_sorted([500]*9 + [1, 1, 1])
eu_o = eps_uniform_closed(r500o, N); eu_s = eps_uniform_closed(r500s, N)
rel = 100 * (eu_s - eu_o) / eu_o
print(f"  均匀谱 500:1: ε(orig)={eu_o:.4f} ε(swap)={eu_s:.4f} 相对变化={rel:.1f}%")
print(f"  [{ok(rel > 190)}] 相对变化={rel:.1f}% > 190%（摘要 'relative changes exceeding 190%' 属实）")

# =====================================================================
# (B1) A7 仿射性：解析剖面 + 多种子多谱，验证是积分线性的精确推论（非数值巧合）
# =====================================================================
print()
print("=" * 72)
print("(B1) A7 仿射性：谱度量 ε_φ 在并联组合 ⊎ 下精确仿射")
print("=" * 72)
# 解析剖面（连续，独立于离散权重实现）
analytical = {
    "1-q":      (lambda q: 1 - q),
    "(1-q)^2":  (lambda q: (1 - q)**2),
    "1/(1+q)":  (lambda q: 1/(1+q)),
}
spectra = {"2(1-q)": (lambda q: 2*(1-q)), "1": (lambda q: np.ones_like(q)), "2q": (lambda q: 2*q)}
qs = np.linspace(0, 1, 20001)
for pname, rho in analytical.items():
    for sname, phi in spectra.items():
        e1 = np.trapezoid(rho(qs)*phi(qs), qs)
        # 取另一个剖面 (1-q)^2 与当前剖面并联，α=0.4
        rho2 = lambda q, _r=rho: _r(q)
        # 用固定 ρ2=(1-q)^2 交叉
        rhoB = analytical["(1-q)^2"]
        e2 = np.trapezoid(rhoB(qs)*phi(qs), qs)
        alpha = 0.4
        rho_u = alpha*rho(qs) + (1-alpha)*rhoB(qs)
        eu = np.trapezoid(rho_u*phi(qs), qs)
        diff = abs(eu - (alpha*e1 + (1-alpha)*e2))
        print(f"  [{ok(diff<1e-9)}] ρ={pname}×φ={sname}: |ε(⊎)−(αε1+(1−α)ε2)|={diff:.1e}")

# =====================================================================
# (B2) sqrt 违反 A7：解析闭式（严格 Jensen）+ 数值
# =====================================================================
print()
print("=" * 72)
print("(B2) sqrt(ε_φ) 违反 A7（严格 Jensen，凹性）")
print("=" * 72)
phi = lambda q: 2*(1-q)
rhoA = lambda q: 1 - q          # ε1 = 2/3
rhoB = lambda q: (q < 0.01)     # ε2 ≈ 0.0199（近全冗余）
e1 = 2/3.0
e2 = np.trapezoid(rhoB(qs)*phi(qs), qs)
alpha = 0.5
eu = alpha*e1 + (1-alpha)*e2
lhs = np.sqrt(eu); rhs = alpha*np.sqrt(e1) + (1-alpha)*np.sqrt(e2)
print(f"  e1={e1:.4f}(2/3 解析), e2={e2:.4f}(数值)")
print(f"  sqrt(ε(⊎))={lhs:.4f}  vs  α√ε1+(1−α)√ε2={rhs:.4f}  → 差={lhs-rhs:+.4f}")
print(f"  [{ok(lhs > rhs + 1e-6)}] sqrt 严格违反 A7（凹 Jensen，差>0）")
# 2x-x² 也违反（凹）
f = lambda x: 2*x - x*x
print(f"  [{ok(f(eu) > alpha*f(e1)+(1-alpha)*f(e2)+1e-6)}] 2x-x² 违反 A7（凹，差={f(eu)-(alpha*f(e1)+(1-alpha)*f(e2)):+.4f}）")
# x² 违反（凸，反向）
g = lambda x: x*x
print(f"  [{ok(g(eu) < alpha*g(e1)+(1-alpha)*g(e2)-1e-6)}] x² 违反 A7（凸，差={g(eu)-(alpha*g(e1)+(1-alpha)*g(e2)):+.4f}）")

# =====================================================================
# (B3) 层饼分解：多种子多谱，验证重建=谱积分 + 随离散化收敛
# =====================================================================
print()
print("=" * 72)
print("(B3) 层饼分解 + A7 ⟹ ε(ρ)=∫ρ dΦ_ε（重建=谱积分，多种子多谱）")
print("=" * 72)
def layer_rebuild(rho_fn, phi, M):
    """层饼：ε(ρ)=∫₀¹ Φ_ε(s(t))dt，Φ_ε(s)=∫₀^s φ dq，s(t)=sup{q:ρ(q)≥t}"""
    def Phi_eps(s):
        q = np.linspace(0, s, 10001); return np.trapezoid(phi(q), q)
    def s_of_t(t):
        idx = np.searchsorted(-rho_fn(qs), -t)
        return qs[min(idx, len(qs)-1)]
    ts = np.linspace(0, 1, M+1)[1:]
    return sum(Phi_eps(s_of_t(t)) for t in ts) / M

for seed in [1, 2, 3]:
    np.random.seed(seed)
    w = np.sort(np.random.uniform(1, 100, 40))[::-1]
    def rho(q, w=w):
        tot=w.sum(); N=len(w); cum=np.concatenate([[0.0],np.cumsum(w)]); rk=1-cum/tot
        x=np.clip(q,0,1)*N; k=np.minimum(np.floor(x).astype(int),N-1); fr=x-k
        return rk[k]+fr*(rk[k+1]-rk[k])
    for sname, phi in spectra.items():
        direct = np.trapezoid(rho(qs)*phi(qs), qs)
        rb = layer_rebuild(rho, phi, M=2000)
        print(f"  [{ok(abs(rb-direct)<2e-3)}] seed={seed} φ={sname}: 层饼重建={rb:.6f} vs 直接={direct:.6f} (差{abs(rb-direct):.2e})")

# 收敛性：M 增大，重建误差 → 0（证明"连续性下有限仿射⟹积分仿射"数值真实）
print("  收敛性（seed=1, φ=2(1-q)）:")
np.random.seed(1)
w = np.sort(np.random.uniform(1, 100, 40))[::-1]
def rho(q):
    tot=w.sum(); N=len(w); cum=np.concatenate([[0.0],np.cumsum(w)]); rk=1-cum/tot
    x=np.clip(q,0,1)*N; k=np.minimum(np.floor(x).astype(int),N-1); fr=x-k
    return rk[k]+fr*(rk[k+1]-rk[k])
lin = lambda q: 2*(1-q)
direct = np.trapezoid(rho(qs)*lin(qs), qs)
for M in [200, 1000, 4000]:
    print(f"    M={M}: 误差={abs(layer_rebuild(rho, lin, M)-direct):.2e}")

print()
print("=" * 72)
print("理论交叉验证（非数值，需在正文/报告诚实标注）")
print("=" * 72)
print("1) 连续性假设必要性：A7 的『有限凸组合仿射』推广到层饼积分(不可数凸组合)")
print("   需要 ε 对剖面点态收敛连续。A3 只给 Fatou(下半连续)，不够；")
print("   这与 O9 所需的『点态收敛连续性』是同一类假设。")
print("2) 共单调退化：非增 ρ1,ρ2 取 Z(q)=1-q(非增), f(t)=ρ1(1-t), g(t)=ρ2(1-t)")
print("   均非减 → 任意两剖面共单调 → A7『共单调仿射』=『完全仿射』(线性)。")
print("3) A6 必要性：A7+A1+A3+连续性 ⟹ ε=∫ρ dμ(μ≥0 归一)；A6 ⟹ μ 密度非增 →")
print("   可容许谱。故 A6 的『判别可容许谱』作用在 A7 方案下不变，不冗余。")
print("4) A5 独立性：A5 是串联(product)语义，A7 是并联(加权平均)语义，独立。")
