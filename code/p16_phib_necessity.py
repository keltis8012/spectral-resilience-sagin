# -*- coding: utf-8 -*-
"""
p16_phib_necessity.py — Φ-B 类（连通性泛函）下 Theorem 2 必要性 Part 3 的严格构造验证
=====================================================================================
构造图族 Γ(c,t)（"团核+叶子"）：
  - 核心：完全图 K_c（节点 0..c-1）
  - 叶子：t 个节点（c..c+t-1），每个仅连接核心节点 0（v*）
  - N = c + t

GCC 剖面的精确形状（Φ = 最大连通分量大小）：
  - 删核心节点（贪心最小化 GCC）：剩余核心 K_{c-k} 大小 c-k；叶子+v* 分量大小 t+1
    若 t+1 < c-k（参数保证），GCC = c-k  →  ρ(q) = q_c - q  （q ≤ q_c, 线性陡降）
  - 删叶子：叶子为孤立点（v* 已删或未删不影响），GCC = 剩余核心大小（不变）
    → 叶子区 ρ ≡ 1/N（平坦，ρ' = 0）
  - 剖面形状 = "陡降 + 平台" —— 与 Φ-A 证明中 ρ_δ(q) 同构

Lemma 1（引理 3.1）在 λ 使 1-λ 落在叶子区（ρ'(1-λ)=0）时给出：
  ε''(λ) = -∫_0^{q_c} ρ'(s)φ'(s+λ)ds = φ(λ+q_c) - φ(λ)
  ⇒ 若 φ 在 [λ, λ+q_c] 上净增（存在递增点 q₀，取 q_c=δ, λ=q₀），则 ε''>0 ⇒ A7' 违反。
  ⇒ Φ-B 类下"φ 非增"为必要（Part 3），无需 Φ-A 加性结构。
"""
import os, sys
import numpy as np
import networkx as nx
from scipy.integrate import quad

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p14_air_layer import Phi_gcc, failure_profile_greedy, redundancy_curve, classify_curve, spectra


def build_core_leaf(c, t, seed=0):
    """Γ(c,t)：核心团 K_c + t 个叶子连核心节点 0。"""
    G = nx.complete_graph(c)
    for j in range(t):
        G.add_node(c + j)
        G.add_edge(0, c + j)   # 叶子仅连 v* = 节点 0
    return G


def gcc_profile_shape(G):
    """贪心最坏剖面 + 分段诊断：返回 prof, 核心区斜率, 叶子区是否平坦。"""
    N = G.number_of_nodes()
    prof = failure_profile_greedy(G, Phi_gcc, max_k=N)
    return prof


def main():
    print("=" * 78)
    print("Φ-B 必要性 Part 3 构造验证：Γ(c,t) 团核+叶子图族（Φ = GCC）")
    print("=" * 78)

    sp = spectra()
    # ---- 1) 剖面形状验证 ----
    print("\n--- 1) 剖面形状（核心区线性陡降 + 叶子区平坦）---")
    for (c, t) in [(5, 20), (10, 40), (20, 80)]:
        G = build_core_leaf(c, t)
        N = G.number_of_nodes()
        prof = gcc_profile_shape(G)
        q_c = c / N
        # 检查核心区（k=1..c-1：ρ=(c-k)/N 线性；k=c：ρ=1/N 进入叶子区）
        core_ok = (all(abs(prof[k] - (c - k) / N) < 1e-9 for k in range(1, c))
                   and abs(prof[c] - 1 / N) < 1e-9)
        # 检查叶子区（k=c..N-1）：ρ = 1/N 平坦（最后删空除外）
        leaf_vals = prof[c:N]
        leaf_flat = max(leaf_vals) - min(leaf_vals) < 1e-9 and abs(leaf_vals[0] - 1 / N) < 1e-9
        print(f"  Γ({c},{t}): N={N}, q_c={q_c:.3f} | 核心区线性(ρ=(c-k)/N): {core_ok} | 叶子区平坦(ρ=1/N): {leaf_flat}")
        # 打印剖面关键点
        ks = [0, c // 2, c, c + t // 2, N - 1]
        pts = "  ".join(f"k={k}:ρ={prof[k]:.4f}" for k in ks)
        print(f"    剖面关键点: {pts}")

    # ---- 2) ε'' 数值验证（解析剖面 + scipy 精确积分；含 k=0 断崖的精确公式）----
    print("\n--- 2) ε''(λ) 数值验证（引理 3.1，1-λ 落叶子区；含 k=0 断崖的精确公式）---")
    c, t = 10, 40
    N = c + t
    q_c = c / N

    def rho_analytic_scalar(q, c=c, t=t, N=N):
        """Γ(c,t) 连续化剖面（标量版，供 quad 使用）：
        [0,1/N]: 斜率 m1=-(t+1)；[1/N,q_c]: 斜率 m2=-(c-2)/(c-1)；[q_c,1]: 常数 1/N。"""
        d1 = 1.0 / N
        m1 = ((c - 1) / N - 1.0) / d1
        m2 = (1.0 / N - (c - 1) / N) / (q_c - d1)
        if q <= d1:
            return 1.0 + m1 * q
        if q <= q_c:
            return (c - 1) / N + m2 * (q - d1)
        return 1.0 / N

    def eps_quad(lam, phi):
        """ε_φ(R_λ(G))：分段 quad 精确积分（断点 λ+1/N、λ+q_c 显式给出）。"""
        p1, _ = quad(lambda q: phi(q), 0, lam)
        p2, _ = quad(lambda q: rho_analytic_scalar(q - lam) * phi(q), lam, 1,
                     points=[lam + 1.0 / N, lam + q_c], limit=400)
        return p1 + p2

    phi_inc = lambda x: 2 * x
    phi_adm = lambda x: 2 * (1 - x)
    for lam in [0.1, 0.2, 0.3]:
        if 1 - lam <= q_c:
            continue
        h = 1e-4
        num_inc = (eps_quad(lam + h, phi_inc) - 2 * eps_quad(lam, phi_inc) + eps_quad(lam - h, phi_inc)) / h ** 2
        num_adm = (eps_quad(lam + h, phi_adm) - 2 * eps_quad(lam, phi_adm) + eps_quad(lam - h, phi_adm)) / h ** 2
        # 含断崖精确公式（引理 3.1 直接积分）：
        #   ε''(λ) = (t+1)[φ(λ+1/N)-φ(λ)] + (c-2)/(c-1)·[φ(λ+q_c)-φ(λ+1/N)]
        # 两项系数皆正；对 φ 在 [λ, λ+q_c] 单调增，ε'' > 0。
        th_inc = (t + 1) * (phi_inc(lam + 1 / N) - phi_inc(lam)) + (c - 2) / (c - 1) * (phi_inc(lam + q_c) - phi_inc(lam + 1 / N))
        th_adm = (t + 1) * (phi_adm(lam + 1 / N) - phi_adm(lam)) + (c - 2) / (c - 1) * (phi_adm(lam + q_c) - phi_adm(lam + 1 / N))
        print(f"  λ={lam:.2f} (1-λ={1-lam:.2f} > q_c={q_c:.2f}): "
              f"φ=2q: 数值ε''={num_inc:+.5f} vs 理论={th_inc:+.5f} (一致:{abs(num_inc-th_inc)<1e-3}) | "
              f"φ=2(1-q): 数值ε''={num_adm:+.5f} vs 理论={th_adm:+.5f} (一致:{abs(num_adm-th_adm)<1e-3})")

    # ---- 3) 冗余曲线分类（A7' 违反判定）----
    print("\n--- 3) 冗余曲线分类（Γ(10,40)，7 谱）---")
    prof = gcc_profile_shape(G)
    for sname, fn in sp.items():
        vals = redundancy_curve(prof, fn)
        cls = classify_curve(vals)
        gains = np.diff(vals)
        print(f"  {sname:<14} cls={cls:<11} 增益: " + " ".join(f"{g:+.4f}" for g in gains))

    # ---- 4) 递增点一般化：任意递增点 q₀（窄段谱）----
    print("\n--- 4) 窄递增段谱（阶段 b 的 Φ-B 对应）：φ 在 [q₀, q₀+δ] 递增 ---")
    # 谱：φ(q) = 1 + 3·tri(q; q₀, δ)，即 q 在 [q₀, q₀+δ] 线性升、其余常 1（未归一化，仅测曲率）
    for (q0, delta) in [(0.05, 0.1), (0.2, 0.1), (0.4, 0.15)]:
        # 构造对应 Γ(c,t)：q_c = δ, λ = q₀, 1-λ > q_c 需 q₀ + δ < 1
        if q0 + delta >= 0.99:
            print(f"  q₀={q0}, δ={delta}: 跳过（1-λ ≤ q_c）")
            continue
        for (cc, tt) in [(10, 40), (20, 80)]:
            Nn = cc + tt
            qc = cc / Nn
            # 近似 δ：用 q_c 作为 δ（取 δ 参数 = q_c）
            if q0 + qc >= 1.0:
                continue
            Gg = build_core_leaf(cc, tt)
            p = gcc_profile_shape(Gg)
            # 窄段递增谱（在 [q0, q0+qc] 升）
            tri = lambda x: 1.0 + 3.0 * np.clip((x - q0) / qc, 0, 1)
            vals = redundancy_curve(p, tri)
            gains = np.diff(vals)
            cls = classify_curve(vals)
            # 理论 ε''(q0) = φ(q0+qc) - φ(q0) = 3 > 0
            print(f"  q₀={q0}, q_c={qc:.3f}: Γ({cc},{tt}) 分类={cls} | 增益: " +
                  " ".join(f"{g:+.3f}" for g in gains) + f" | 理论 ε''(λ=q₀)={tri(q0+qc)-tri(q0):+.3f}")

    print("\n结论：Γ(c,t) 剖面 = 核心区线性陡降 + 叶子区平坦；")
    print("      对任意递增点 q₀（δ 窗口），取 q_c=δ、λ=q₀ ⟹ ε''(λ)=φ(q₀+δ)-φ(q₀)>0 ⟹ A7' 违反。")
    print("      ⇒ Φ-B 类下必要性 Part 3（φ 非增）严格成立，无需 Φ-A 加性结构。")

    # ---- 5) 保存关键结果 CSV（供论文引用）----
    import csv as _csv
    from plot_common import DATADIR
    with open(os.path.join(DATADIR, "p16_phib_necessity.csv"), "w", newline="", encoding="utf-8") as fh:
        w = _csv.writer(fh)
        w.writerow(["== profiles ==", "c", "t", "N", "q_c", "k", "q", "retention"])
        for (cc, tt) in [(5, 20), (10, 40), (20, 80)]:
            Gg = build_core_leaf(cc, tt)
            Nn = Gg.number_of_nodes()
            p = gcc_profile_shape(Gg)
            for k in range(Nn + 1):
                w.writerow(["profile", cc, tt, Nn, cc / Nn, k, k / Nn, p[k]])
        w.writerow([])
        w.writerow(["== eps2 ==", "lambda", "phi", "numerical", "theoretical"])
        for lam in [0.1, 0.2, 0.3]:
            h = 1e-4
            for phi, tag in [(phi_inc, "2q"), (phi_adm, "2(1-q)")]:
                num = (eps_quad(lam + h, phi) - 2 * eps_quad(lam, phi) + eps_quad(lam - h, phi)) / h ** 2
                th = (t + 1) * (phi(lam + 1 / N) - phi(lam)) + (c - 2) / (c - 1) * (phi(lam + q_c) - phi(lam + 1 / N))
                w.writerow(["eps2", lam, tag, f"{num:.6f}", f"{th:.6f}"])
        w.writerow([])
        w.writerow(["== classification ==", "spectrum", "class", "gains"])
        for (cc, tt) in [(10, 40), (20, 80)]:
            Gg = build_core_leaf(cc, tt)
            p = gcc_profile_shape(Gg)
            for sname, fn in sp.items():
                vals = redundancy_curve(p, fn)
                cls = classify_curve(vals)
                g = " ".join(f"{x:+.4f}" for x in np.diff(vals))
                w.writerow(["cls", sname, cls, f"{g} (N={cc + tt})"])
    print("\n已存: p16_phib_necessity.csv")


def eps_of(prof, lam, M=400):
    """ε_φ(R_λ(G))，φ=2q（测试用）。λ 平移用线性分数位移插值（非整数 roll），
    使中心差分对 h 收敛（同 redundancy_curve 的连续化口径）。"""
    N = len(prof) - 1
    q = np.linspace(0, 1, M)
    rho = np.interp(q, np.linspace(0, 1, N + 1), prof)
    sh = lam * M
    idx = int(np.floor(sh))
    frac = sh - idx
    rho_sh = np.roll(rho, idx)
    if frac > 1e-12:
        rho_sh2 = np.roll(rho, idx + 1)
        rho_sh = (1 - frac) * rho_sh + frac * rho_sh2
    rho_sh[:idx + 1] = 1.0   # 备用冗余：0..λ 段保持满值
    phi = 2 * q
    return np.trapezoid(rho_sh * phi, q) / np.trapezoid(phi, q)


if __name__ == "__main__":
    main()
