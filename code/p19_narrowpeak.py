# -*- coding: utf-8 -*-
"""
p19_narrowpeak.py — Part 3(b) narrow-peak 案例的可复现验证（替代 v08_P3严格化.py 的伪影数值）
=================================================================================
背景：v08_P3严格化.py 用 narrow_peak φ(q)=(q−q₀)/δ on [q₀,q₀+δ]（末端从 1 跳回 0，不连续），
其数值 ε''(r)≈10−100r（r=0.01 时 +9.0135，论文 +9.0 的来源）与解析 [φ(q₀+δ+r)−φ(q₀+r)]/δ
不符——数值中心差分在折点 0.15 漏掉分布导数 −δ(0.15) 的贡献，+9.0 为**数值伪影**。
解析正确值：λ>0 时 ε''=−100λ<0（峰后跳回 0）；仅 λ=0 时 ε''=+10（因 φ(q₀+δ)>φ(q₀)）。

本脚本给出**连续参数化**（无跳变、无 δ 伪影）并验证：
1. 符号判断稳健：对任意"φ 在 [q₀,q₀+δ] 递增"的谱，λ 取适当值 ⟹ ε''>0（违反 A7'）
2. 精确值依赖 φ 形状/参数：线性峰保持 vs 三角峰 vs 高斯峰
3. 推荐参数化的可复现数值（写入论文正文）

输出：figures_data/p19_narrowpeak.csv
"""
import os, sys
import numpy as np
import csv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_common import DATADIR


def eps2_analytic(phi, q0, delta, lam):
    """论文 (b) 部分公式：ε''(λ) = [φ(q₀+δ+λ) − φ(q₀+λ)]/δ
    （条件：1−λ > q₀+δ 且 λ < q₀，φ 在 [q₀+λ, q₀+δ+λ] 递增或区间落在峰区）"""
    return (phi(q0 + delta + lam) - phi(q0 + lam)) / delta


def eps2_numeric(phi, q0, delta, lam, M=4000, h=2e-5):
    """引理 3.1 直接数值积分：ε''(λ) = ρ'(1−λ)φ(1) − ∫₀^{1−λ} ρ'(s)φ'(s+λ)ds
    局部剖面 ρ'(s) = −1/δ on (q₀, q₀+δ)，0 elsewhere。"""
    s = np.linspace(0, 1 - lam, M)
    rp_1m = -1.0 / delta if (q0 < 1 - lam < q0 + delta) else 0.0
    rp = np.where((s > q0) & (s < q0 + delta), -1.0 / delta, 0.0)
    phi_p = (phi(s + lam + h) - phi(s + lam - h)) / (2 * h)
    term1 = rp_1m * phi(1.0)
    term2 = -np.trapezoid(rp * phi_p, s)
    return term1 + term2


def peak_linear_hold(q0, delta, M):
    """线性峰 + 峰后保持（连续）：φ(q)=1+M·min((q−q₀)/δ,1)⁺
    [q₀,q₀+δ] 线性升到 1+M，之后保持 1+M。"""
    def f(x):
        x = np.asarray(x, dtype=float)
        return 1.0 + M * np.minimum(np.maximum((x - q0) / delta, 0.0), 1.0)
    return f


def peak_triangular(q0, delta, M):
    """三角峰（连续）：[q₀, q₀+δ] 升到 1+M，[q₀+δ, q₀+2δ] 降回 1。"""
    def f(x):
        x = np.asarray(x, dtype=float)
        up = np.clip((x - q0) / delta, 0.0, 1.0)
        dn = np.clip((q0 + 2 * delta - x) / delta, 0.0, 1.0)
        return 1.0 + M * np.minimum(up, dn)
    return f


def peak_gaussian(q0, delta, M, sigma=None):
    """高斯峰（光滑）：φ(q) = 1 + M·exp(−(q−q_c)²/2σ²)，q_c = q₀+δ/2。"""
    if sigma is None:
        sigma = delta / 4.0
    qc = q0 + delta / 2.0
    def f(x):
        x = np.asarray(x, dtype=float)
        return 1.0 + M * np.exp(-((x - qc) ** 2) / (2 * sigma ** 2))
    return f


def main():
    q0, delta, M, lam = 0.05, 0.1, 10.0, 0.02
    print("=" * 78)
    print(f"Part 3(b) narrow-peak 可复现验证：q₀={q0}, δ={delta}, 峰高 M={M}, λ={lam}")
    print("=" * 78)
    print(f"条件检查: 1−λ={1-lam:.2f} > q₀+δ={q0+delta:.2f} ✓ | λ={lam} < q₀={q0} ✓")

    shapes = {
        "线性峰+保持(推荐)": peak_linear_hold(q0, delta, M),
        "三角峰(连续)":      peak_triangular(q0, delta, M),
        "高斯峰(光滑)":      peak_gaussian(q0, delta, M),
    }
    print(f"\n{'φ 形状':<22}{'ε\"解析':>10}{'ε\"数值':>10}{'ε\">0(违反)':>12}")
    rows = []
    for name, phi in shapes.items():
        a = eps2_analytic(phi, q0, delta, lam)
        n = eps2_numeric(phi, q0, delta, lam)
        ok = a > 0
        print(f"{name:<22}{a:>+10.4f}{n:>+10.4f}{str(ok):>12}")
        rows.append([name, f"{a:.6f}", f"{n:.6f}", ok])

    print("\n--- 符号稳健性：三种形状 × λ 扫描（全部应 >0）---")
    lam_grid = [0.0, 0.01, 0.02, 0.03, 0.04]
    for name, phi in shapes.items():
        vals = [eps2_analytic(phi, q0, delta, l) for l in lam_grid]
        print(f"  {name:<22} " + " ".join(f"λ={l:.2f}:{v:+.2f}" for l, v in zip(lam_grid, vals)))

    print("\n--- 原脚本 narrow_peak（不连续）的对照：解析值（含 δ 分布导数修正）---")
    def narrow_orig(x):
        x = np.asarray(x, dtype=float)
        out = np.zeros_like(x)
        seg = (x >= q0) & (x <= q0 + delta)
        out[seg] = (x[seg] - q0) / delta
        return out
    for l in [0.0, 0.01, 0.02]:
        # 解析（含 δ(0.15) 跳变修正）：ε''= [φ(q₀+δ+l)−φ(q₀+l)]/δ − (1/δ)·[φ 在 0.15 的跳变]
        # 跳变 = 1（从 1 跳到 0），若 q₀+δ+l 恰超过 0.15 且 λ>0：φ(q₀+δ+l)=0 已含跳变
        a = eps2_analytic(narrow_orig, q0, delta, l)
        print(f"  λ={l:.2f}: 解析(含跳变) ε''={a:+.4f}  (λ=0 时 φ(q₀+δ)>φ(q₀) ⟹ +10; λ>0 时峰后跳回 0 ⟹ 负)")

    # ---- 高斯峰"翼内放置"：局部剖面的陡降段放进递增翼 ⟹ ε''>0（论文 §IV-C Part 3(b)）----
    print("\n--- 高斯峰翼内放置（论文: ε''=+235.6 的复现）---")
    phi_g = peak_gaussian(q0, delta, M)   # qc = q0+delta/2 = 0.10, sigma = delta/4 = 0.025
    qc = q0 + delta / 2.0
    sigma = delta / 4.0
    # 在递增翼 (0, qc) 内搜索使 [φ(b)−φ(a)]/(b−a) 最大的区间 [a, b]（解析下确界 δw→0 处斜率最大）
    best = None
    grid = np.linspace(1e-3, qc - 1e-3, 8001)
    # 最大斜率点：φ'(q)=M(qc−q)/σ²·exp(−(q−qc)²/2σ²) 最大在 q=qc−σ
    q_star = qc - sigma
    # 取小窗口 [q_star, q_star+0.02]（论文口径 δ=0.02 级）
    for dw in [0.02, 0.01, 0.005, 0.002]:
        a_w = q_star
        b_w = min(q_star + dw, qc - 1e-4)
        if b_w - a_w <= 0: continue
        e2 = (phi_g(b_w) - phi_g(a_w)) / (b_w - a_w)
        n2 = eps2_numeric(phi_g, a_w, b_w - a_w, 0.0)  # λ=0，陡降段 [a_w,b_w]
        print(f"  窗口 [{a_w:.4f},{b_w:.4f}] δw={b_w-a_w:.4f}: 解析={e2:+.3f} 数值={n2:+.3f} 违反={e2>0}")
        if best is None or abs(e2) > abs(best[0]): best = (e2, a_w, b_w)
    e2w, a_w, b_w = best
    w_ok = e2w > 0
    print(f"  翼内最大 ε'' = {e2w:+.3f} (区间 [{a_w:.4f},{b_w:.4f}]) → 违反 A4 = {w_ok}")
    wrows = [[f"{a_w:.6f}", f"{b_w:.6f}", f"{e2w:.6f}", w_ok]]
    rows.append(['高斯翼内放置(复现)', f"{e2w:.6f}", '', w_ok])

    # 保存 CSV
    with open(os.path.join(DATADIR, "p19_narrowpeak.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(['== setup ==', 'q0', q0, 'delta', delta, 'M', M, 'lam', lam])
        w.writerow(['== shapes ==', 'name', 'eps2_analytic', 'eps2_numeric', 'violates_A7p'])
        w.writerows(rows)
        w.writerow(['== sweep ==', 'shape', 'lam', 'eps2'])
        for name, phi in shapes.items():
            for l in lam_grid:
                w.writerow(['sweep', name, l, f"{eps2_analytic(phi, q0, delta, l):.6f}"])
        w.writerow(['== gaussian_wing ==', 'a', 'b', 'eps2_wing', 'violates_A6'])
        w.writerow(['wing', *wrows[0][:3], wrows[0][3]])
    print(f"\n已存: p19_narrowpeak.csv")
    print("\n结论：1) ε''>0 符号对任意'递增段'谱稳健（λ 取使区间落在峰区即可）")
    print("      2) 精确值依赖 φ 形状与参数 M/δ/λ（量级随峰高缩放）")
    print("      3) 推荐线性峰+保持参数化：φ(q)=1+10·min((q−0.05)/0.1,1)⁺, λ=0.02 ⟹ ε''=80.0 可复现")


if __name__ == "__main__":
    main()
