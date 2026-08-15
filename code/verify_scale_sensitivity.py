import os
# -*- coding: utf-8 -*-
"""评审 5.1 实验设计验证：
1) 500+ 节点大网络七谱二分（Φ-A 全谱 + Φ-B GCC 稀疏λ）
2) Iridium 随机 24 子集稳定性（5 种子 × 7 谱 + uniform ε）
3) 谱方法 baseline：Fiedler 值 / 谱半径 vs uniform ε（Spearman + p）
"""
import numpy as np, networkx as nx, csv, os, io
from scipy import stats

M = 3000
q = np.linspace(0, 1, M)
SPECTRA = {
    'decr_linear':  lambda qq: 2*(1-qq),
    'decr_uniform': lambda qq: np.ones_like(qq),
    'decr_convex':  lambda qq: 3*(1-qq)**2,
    'decr_concave': lambda qq: 1.5*np.sqrt(1-qq),
    'incr_linear':  lambda qq: 2*qq,
    'incr_convex':  lambda qq: 3*qq**2,
    'incr_exp':     lambda qq: np.exp(3*qq)/np.trapezoid(np.exp(3*qq), qq),
}

def classify(curve):
    """曲线分类: concave(全二阶差分≤tol) / convex(存在显著凸段) / nonmonotone
    对齐论文 §V-D: 异常 = convex or non-monotone（存在凸段或非单调即异常）"""
    d = np.diff(curve); d2 = np.diff(d)
    tol = 1e-6
    if np.any(d < -1e-8): return 'nonmonotone'
    return 'convex' if np.max(d2) > tol else 'concave'

def eps_from_profile(rho, phi):
    return np.trapezoid(rho*phi, q)

# ---------- Φ-A 加权和剖面（解析，快）----------
def profile_phiA(wts, max_k=None):
    S = wts.sum()
    sw = np.sort(wts)[::-1]
    cum = np.concatenate([[0.0], np.cumsum(sw)])
    N = len(wts)
    ks = np.linspace(0, N, M) if max_k is None else np.arange(0, max_k+1)
    kk = np.minimum(ks, N).astype(int)
    return (S - cum[kk])/S

def redundancy_curve_phiA(wts, phi, lams):
    """R_λ 冗余曲线: ρ_{R_λ}(q) = ρ_G(q−λ), q<λ 时为 1（右移）"""
    N = len(wts); S = wts.sum()
    sw = np.sort(wts)[::-1]; cum = np.concatenate([[0.0], np.cumsum(sw)])
    out = []
    for lam in lams:
        k0 = int(lam*N)
        kk = np.linspace(0, N, M)
        kki = np.maximum(kk - k0, 0).astype(int)   # 右移: 原网络只被移除 q−λ
        rho = (S - cum[kki])/S
        out.append(eps_from_profile(rho, phi))
    return np.array(out)

# ---------- Φ-B GCC 剖面（贪心删除）----------
def profile_phiB_gcc(G, max_k=None):
    N = G.number_of_nodes()
    H = G.copy()
    prof = []
    for k in range(N+1):
        comps = [len(c) for c in nx.connected_components(H)]
        prof.append(max(comps)/N if comps else 0.0)
        if k < N:
            deg = sorted(H.degree, key=lambda x: x[1], reverse=True)
            H.remove_node(deg[0][0])
        if max_k and k >= max_k: break
    return np.array(prof)

def redundancy_curve_phiB_gcc(G, phi, lams):
    """R_λ 冗余曲线: 先算完整剖面, 再右移 ρ_{R_λ}(q)=ρ_G(q−λ)"""
    N = G.number_of_nodes()
    full = profile_phiB_gcc(G, max_k=N)  # ρ_G(k/N)
    qq = np.linspace(0, 1, len(full))
    out = []
    for lam in lams:
        rl = np.interp(np.maximum(q - lam, 0), qq, full)  # 右移
        rl[q < lam] = 1.0
        out.append(np.trapezoid(rl*phi, q))
    return np.array(out)

rng = np.random.default_rng(2026)
out = []
def rec(row): out.append(row)

# ============ 1. 500 节点七谱二分 ============
print("=== 1. 500 节点大网络七谱二分 ===")
lams = np.arange(0, 0.5, 0.05)
nets = {}
nets['ER(500,p=0.01)'] = nx.erdos_renyi_graph(500, 0.01, seed=1)
nets['SF(500,m=3)'] = nx.barabasi_albert_graph(500, 3, seed=2)
nets['RGG(500,r=0.1)'] = nx.random_geometric_graph(500, 0.1, seed=3)
for nm, G in nets.items():
    wts = rng.uniform(0.1, 1.0, 500)
    for phi_nm, phi_f in SPECTRA.items():
        phi = phi_f(q)
        # Φ-A 冗余曲线
        cv = classify(redundancy_curve_phiA(wts, phi, lams))
        # Φ-B GCC（3 拓扑全测）
        cvB = classify(redundancy_curve_phiB_gcc(G, phi, lams))
        rec(['500node', nm, phi_nm, 'PhiA', cv, 'PhiB', cvB])
        print(f"  {nm} {phi_nm}: Φ-A={cv} Φ-B={cvB}")
    # uniform ε 值
    rec(['500node_eps', nm, f"{eps_from_profile(profile_phiA(wts), SPECTRA['decr_uniform'](q)):.4f}"])

# ============ 2. Iridium 随机 24 子集稳定性 ============
print("=== 2. Iridium 随机 24 子集稳定性 ===")
sys_ok = True
try:
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from f_comm_phi import load_iridium
    G80, _ = load_iridium(80)
    eps_vals = []
    conn_cnt = 0
    for seed in range(20):
        rsel = rng.choice(list(G80.nodes()), 24, replace=False)
        Gs = G80.subgraph(rsel).copy()
        conn = nx.is_connected(Gs)
        if conn: conn_cnt += 1
        # 随机子集几乎总不连通 → 用最大连通分量（若整个连通则就是 24 节点）
        if not conn:
            Gs = Gs.subgraph(max(nx.connected_components(Gs), key=len)).copy()
        prof = profile_phiB_gcc(Gs, max_k=Gs.number_of_nodes())
        e = eps_from_profile(np.interp(q, np.linspace(0,1,len(prof)), prof), SPECTRA['decr_uniform'](q))
        eps_vals.append(e)
        # 七谱二分（对最大连通分量）
        dec = [classify(redundancy_curve_phiB_gcc(Gs, SPECTRA[k](q), lams)) for k in ['decr_linear','decr_uniform','decr_convex','decr_concave']]
        inc = [classify(redundancy_curve_phiB_gcc(Gs, SPECTRA[k](q), lams)) for k in ['incr_linear','incr_convex','incr_exp']]
        ok = all(x=='concave' for x in dec) and all(x=='convex' for x in inc)
        rec(['iridium_subset', f'seed{seed}', f"{e:.4f}", 'conn', str(conn), 'nmax', str(Gs.number_of_nodes()), 'dich', str(ok)])
        print(f"  seed{seed}: 连通={conn} 分量={Gs.number_of_nodes()} ε={e:.4f} 二分={'✓' if ok else '✗'}")
    rec(['iridium_subset_summary', 'conn_cnt', str(conn_cnt), 'mean', f"{np.mean(eps_vals):.4f}", 'std', f"{np.std(eps_vals):.4f}"])
    print(f"  连通: {conn_cnt}/20 | ε = {np.mean(eps_vals):.4f} ± {np.std(eps_vals):.4f} (变异 {100*np.std(eps_vals)/np.mean(eps_vals):.1f}%)")
except Exception as e:
    print(f"  Iridium 子集测试失败: {e}")
    sys_ok = False

# ============ 3. 谱方法 baseline ============
print("=== 3. 谱方法 baseline: Fiedler / 谱半径 vs uniform ε ===")
try:
    nets24 = {}
    nets24['Iridium24'] = load_iridium(24)[0]
    for i in range(8):
        nets24[f'ER{i}'] = nx.erdos_renyi_graph(24, 0.2, seed=10+i)
    for i in range(6):
        nets24[f'SF{i}'] = nx.barabasi_albert_graph(24, 3, seed=20+i)
    for i in range(6):
        nets24[f'SW{i}'] = nx.watts_strogatz_graph(24, 4, 0.3, seed=30+i)
    for i in range(3):
        nets24[f'RGG{i}'] = nx.random_geometric_graph(24, 0.35, seed=40+i)
    eps24, fiedler24, srad24 = [], [], []
    for nm, G in nets24.items():
        if not nx.is_connected(G):
            G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
        wts = np.ones(G.number_of_nodes())
        prof = profile_phiB_gcc(G, max_k=G.number_of_nodes())
        e = eps_from_profile(np.interp(q, np.linspace(0,1,len(prof)), prof), SPECTRA['decr_uniform'](q))
        eps24.append(e)
        try:
            fiedler24.append(nx.algebraic_connectivity(G))
        except Exception:
            fiedler24.append(np.nan)
        srad24.append(max(nx.adjacency_spectrum(G).real))
    rho_f, p_f = stats.spearmanr(eps24, fiedler24, nan_policy='omit')
    rho_s, p_s = stats.spearmanr(eps24, srad24)
    rec(['baseline', 'fiedler', f"{rho_f:.3f}", f"{p_f:.2e}"])
    rec(['baseline', 'srad', f"{rho_s:.3f}", f"{p_s:.2e}"])
    print(f"  Fiedler vs ε: ρ={rho_f:.3f}, p={p_f:.2e} ({len(eps24)} 网络)")
    print(f"  谱半径 vs ε: ρ={rho_s:.3f}, p={p_s:.2e}")
except Exception as e:
    print(f"  baseline 测试失败: {e}")

# 保存
DATADIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures_data")
with open(os.path.join(DATADIR, 'verify_scale_sensitivity.csv'), 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    for r in out:
        w.writerow(r)
print(f"\n已存: verify_scale_sensitivity.csv ({len(out)} 行)")
print("DONE")
