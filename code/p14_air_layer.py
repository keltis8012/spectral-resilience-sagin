# -*- coding: utf-8 -*-
"""
p14_air_layer.py —— Air 层（UAV）三层 SAGIN toy 网络实验
=========================================================
目标：补上"Air 层无实验"短板——验证公理框架在完整 SAGIN 三层结构
（Space 卫星骨干 / Air UAV 中继 / Ground 地面站簇）上依然成立。

三层 toy 网络设计（可复现，固定 seed）：
- Space:  n_s = 8 颗 LEO 卫星，环状骨干 + 3 条弦
- Ground: n_g = 10 个地面站，分 2 个簇（各 5 站，簇内环连接）
- Air:    n_a = 6 架 UAV，各连 2 颗卫星 + 所在簇 2 个地面站（唯一跨域桥）
  → UAV 是空间层↔地面层之间唯一的中继，是网络的"结构性关键层"

验证项：
1. 三层网络整体：失效剖面（最坏）非增 → A1 前提
2. 定理 3 冗余凹性二分：可容许谱（4）→ 凹；递增谱（3）→ 异常（核心）
3. **层定向攻击分析**：worst-case vs 仅 Air（UAV）/ 仅 Space / 仅 Ground / 随机
   → 展示 Air 层关键性被框架捕获（Air 定向 ≈ worst-case；随机失效高估）
4. 多层实例复现：多个随机三层实例的 pass rates（单调/凹/异常）
5. 跨层能力置换（A2，Φ-A 语义下卫星-无人机权重交换）→ 敏感性

输出：figures_data/p14_air_layer.csv（全部关键数值，供论文引用与复核）
"""
import os, sys
import numpy as np
import networkx as nx
import csv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_common import DATADIR

# ================= 三层 toy SAGIN 构建 =================
def build_sagin3(n_s=8, n_a=6, n_g=10, seed=42):
    """
    构建三层 SAGIN toy 网络。
    节点编号: 0..n_s-1 卫星 | n_s..n_s+n_g-1 地面站 | 末 n_a 个 UAV
    返回 G, node_layers (dict node->layer)
    """
    rng = np.random.default_rng(seed)
    G = nx.Graph()
    layers = {}
    # --- Space: 环 + 弦 ---
    for i in range(n_s):
        G.add_node(i)
        layers[i] = 'space'
    for i in range(n_s):
        G.add_edge(i, (i + 1) % n_s)          # 环
    for a, b in [(0, 3), (1, 5), (2, 6)]:      # 3 条弦（模 n_s）
        if a < n_s and b < n_s and a != b:
            G.add_edge(a % n_s, b % n_s)
    # --- Ground: 2 个簇，各 n_g//2 站，簇内环 ---
    n_g_half = n_g // 2
    base = n_s
    for c in range(2):
        for j in range(n_g_half):
            node = base + c * n_g_half + j
            G.add_node(node)
            layers[node] = 'ground'
        for j in range(n_g_half):
            u = base + c * n_g_half + j
            v = base + c * n_g_half + (j + 1) % n_g_half
            G.add_edge(u, v)                    # 簇内环
    # --- Air: n_a 架 UAV，跨域桥 ---
    air_base = n_s + n_g
    for i in range(n_a):
        node = air_base + i
        G.add_node(node)
        layers[node] = 'air'
        cluster = 0 if i < (n_a + 1) // 2 else 1     # 前一半服务簇 A
        # 连 2 颗卫星（错开，保证冗余接入）
        s1 = (2 * i) % n_s
        s2 = (2 * i + 1) % n_s
        G.add_edge(node, s1)
        G.add_edge(node, s2)
        # 连所在簇 2 个地面站（错开）
        gb = base + cluster * n_g_half
        g1 = gb + (2 * i) % n_g_half
        g2 = gb + (2 * i + 1) % n_g_half
        G.add_edge(node, g1)
        G.add_edge(node, g2)
    return G, layers

def layer_nodes(G, layers, layer):
    return sorted([v for v in G.nodes() if layers[v] == layer])

# ================= Φ = GCC（连通类 Φ-B）=================
def Phi_gcc(G, pos=None):
    if G.number_of_nodes() == 0:
        return 0.0
    return float(max((len(c) for c in nx.connected_components(G)), default=0))

# ================= 失效剖面（最坏/贪婪）=================
def failure_profile_greedy(G, Phi, layer_restrict=None, max_k=None, **kw):
    """贪婪最坏移除。layer_restrict 限制候选层（层定向攻击用）"""
    N = G.number_of_nodes()
    phi0 = Phi(G, **kw)
    if phi0 <= 0:
        return np.ones(N + 1) * 1e-9
    prof = np.zeros(N + 1)
    prof[0] = 1.0
    H = G.copy()
    max_k = max_k or N
    for k in range(1, max_k + 1):
        cand = list(H.nodes()) if layer_restrict is None else \
               [v for v in H.nodes() if layer_restrict[v] == 'air' or
                (layer_restrict[v] != 'air' and False)]  # placeholder
        # 候选 = 指定层的节点
        if layer_restrict is not None:
            cand = [v for v in H.nodes() if v in layer_restrict]
        victim, we = None, None
        for v in cand:
            Hh = H.copy(); Hh.remove_node(v)
            ev = Phi(Hh, **kw)
            if we is None or ev < we:
                we, victim = ev, v
        if victim is None:
            break
        H.remove_node(victim)
        prof[k] = Phi(H, **kw) / phi0
    for k in range(max_k + 1, N + 1):
        prof[k] = prof[max_k]
    return prof

def random_profile(G, Phi, k_max, n_trials=50, seed=0, **kw):
    """随机移除 k 个节点（多次平均）的保持率剖面"""
    N = G.number_of_nodes()
    phi0 = Phi(G, **kw)
    if phi0 <= 0:
        return np.ones(N + 1) * 1e-9
    rng = np.random.default_rng(seed)
    prof = np.zeros(k_max + 1)
    prof[0] = 1.0
    nodes = list(G.nodes())
    for k in range(1, k_max + 1):
        acc = 0.0
        for _ in range(n_trials):
            S = rng.choice(nodes, k, replace=False)
            H = G.copy(); H.remove_nodes_from(S)
            acc += Phi(H, **kw) / phi0
        prof[k] = acc / n_trials
    return prof

def layer_profile(G, layers, layer, Phi, k_max, **kw):
    """层定向攻击剖面：只移除指定层的节点（贪婪）"""
    ln = layer_nodes(G, layers, layer)
    prof = np.ones(k_max + 1)
    H = G.copy()
    phi0 = Phi(G, **kw)
    for k in range(1, min(k_max, len(ln)) + 1):
        victim, we = None, None
        cand = [v for v in H.nodes() if layers[v] == layer]
        for v in cand:
            Hh = H.copy(); Hh.remove_node(v)
            ev = Phi(Hh, **kw)
            if we is None or ev < we:
                we, victim = ev, v
        if victim is None:
            break
        H.remove_node(victim)
        prof[k] = Phi(H, **kw) / phi0
    for k in range(min(k_max, len(ln)) + 1, k_max + 1):
        prof[k] = prof[min(k_max, len(ln))]
    return prof

# ================= 谱弹性与曲率分类 =================
def redundancy_curve(prof, phi_fn, r_grid=(0, 0.1, 0.2, 0.3, 0.4), M=300):
    N = len(prof) - 1
    q = np.linspace(0, 1, M)
    rho = np.interp(q, np.linspace(0, 1, N + 1), prof)
    vals = []
    for r in r_grid:
        sh = int(r * M)
        s = np.roll(rho, sh); s[:sh] = 1.0
        phi = phi_fn(q)
        vals.append(np.trapezoid(s * phi, q) / np.trapezoid(phi, q))
    return np.array(vals)

def eps_of_profile(prof, phi_fn, M=400):
    """谱弹性 ε（归一化）"""
    N = len(prof) - 1
    q = np.linspace(0, 1, M)
    rho = np.interp(q, np.linspace(0, 1, N + 1), prof)
    phi = phi_fn(q)
    return np.trapezoid(rho * phi, q) / np.trapezoid(phi, q)

def classify_curve(vals, tol=1e-9):
    # 一致性审查修正：常增益（线性曲线）此前被同时判为凹+凸 → 误归 non-monotone。
    # 现语义：凹=增益非增（含恒等）；凸=增益非降；两方向皆否=non-monotone。
    gains = np.diff(vals)
    if len(gains) < 3:
        return 'short'
    is_concave = all(gains[i] >= gains[i+1] - tol for i in range(len(gains)-1))
    is_convex = all(gains[i] <= gains[i+1] + tol for i in range(len(gains)-1))
    if is_concave and not is_convex:
        return 'concave'
    if is_convex and not is_concave:
        return 'convex'
    if is_concave and is_convex:
        return 'linear'
    return 'non-monotone'

def spectra():
    return {
        'decr_linear':  lambda x: 2 * (1 - x),
        'decr_uniform': lambda x: np.ones_like(x),
        'decr_convex':  lambda x: 3 * (1 - x) ** 2,
        'decr_concave': lambda x: 1.5 * np.sqrt(1 - x),
        'incr_linear':  lambda x: 2 * x,
        'incr_convex':  lambda x: 3 * x ** 2,
        'incr_exp':     lambda x: np.exp(3 * x),
    }

# ================= 主流程 =================
def run_instance(n_s, n_a, n_g, seed):
    """单实例完整流水线，返回汇总 dict + 各分类"""
    G, layers = build_sagin3(n_s, n_a, n_g, seed)
    N = G.number_of_nodes()
    prof = failure_profile_greedy(G, Phi_gcc, max_k=N)
    sp = spectra()
    cls = {}
    vals = {}
    for sname, fn in sp.items():
        vals[sname] = redundancy_curve(prof, fn)
        cls[sname] = classify_curve(vals[sname])
    mono = all(prof[i] >= prof[i+1] - 1e-9 for i in range(len(prof)-1))
    adm_ok = all(cls[k] in ('concave','linear') for k in ['decr_linear','decr_uniform','decr_convex','decr_concave'])
    inc_bad = any(cls[k] != 'concave' for k in ['incr_linear','incr_convex','incr_exp'])
    return {'name': f'SAGIN3({n_s},{n_a},{n_g})_s{seed}', 'G': G, 'layers': layers,
            'N': N, 'E': G.number_of_edges(), 'prof': prof,
            'mono': mono, 'adm_ok': adm_ok, 'inc_bad': inc_bad,
            'cls': cls, 'vals': vals}

def main():
    sp = spectra()
    rows = []
    instances = []

    # ---- 固定三层实例（图用）----
    inst0 = run_instance(8, 6, 10, 42)
    instances.append(inst0)
    print(f"[主实例] {inst0['name']}: N={inst0['N']}, E={inst0['E']}, 连通={nx.is_connected(inst0['G'])}")
    print("  层节点数: space=%d air=%d ground=%d" % tuple(
        len(layer_nodes(inst0['G'], inst0['layers'], l)) for l in ('space','air','ground')))
    print("  单调:", inst0['mono'], "| 可容许全凹:", inst0['adm_ok'], "| 递增非凹:", inst0['inc_bad'])
    for k, v in inst0['cls'].items():
        print(f"    {k:<14}: {v}")

    # ---- 随机多层实例（pass rates）----
    rng = np.random.default_rng(2024)
    for t in range(6):
        n_s = int(rng.integers(6, 12))
        n_a = int(rng.integers(4, 8))
        n_g = int(rng.integers(8, 14))
        seed = int(rng.integers(100, 9999))
        inst = run_instance(n_s, n_a, n_g, seed)
        instances.append(inst)
        print(f"[实例 {t+1}] {inst['name']}: N={inst['N']} mono={inst['mono']} "
              f"adm={inst['adm_ok']} inc_bad={inst['inc_bad']}")

    # ---- 层定向攻击（主实例，全范围 q=k/N 口径，与 Fig.14 一致）----
    G0, layers0 = inst0['G'], inst0['layers']
    phi_unif = sp['decr_uniform']
    N0 = G0.number_of_nodes()
    scen_profiles = {}
    scen_profiles['worst']  = failure_profile_greedy(G0, Phi_gcc, max_k=N0)
    scen_profiles['space']  = layer_profile(G0, layers0, 'space', Phi_gcc, N0)
    scen_profiles['air']    = layer_profile(G0, layers0, 'air', Phi_gcc, N0)
    scen_profiles['ground'] = layer_profile(G0, layers0, 'ground', Phi_gcc, N0)
    scen_profiles['random'] = random_profile(G0, Phi_gcc, N0, n_trials=200, seed=7)

    print("\n=== 层定向攻击（主实例, φ=uniform, 全范围 q∈[0,1]）===")
    eps_scen = {}
    for sname, prof in scen_profiles.items():
        e = eps_of_profile(prof, phi_unif)
        eps_scen[sname] = e
        print(f"  {sname:<10} ε(uniform) = {e:.4f}   末端保持率 ρ(k=6)={prof[min(6,N0)]:.3f}")
    # 随机高估幅度（相对 worst 与相对 air）
    overest_worst = (eps_scen['random'] - eps_scen['worst']) / max(eps_scen['worst'], 1e-9)
    overest_air   = (eps_scen['random'] - eps_scen['air']) / max(eps_scen['air'], 1e-9)
    # 层关键性排序（ε 最小者最致命）
    layer_rank = sorted([(k, v) for k, v in eps_scen.items()
                         if k in ('space', 'air', 'ground')], key=lambda x: x[1])
    most_critical = layer_rank[0][0]
    print(f"  随机 vs worst 高估: {overest_worst*100:.1f}% | 随机 vs 最致命单层({most_critical}) 高估: {overest_air*100:.1f}%")
    print(f"  单层关键性排序: " + " < ".join(f"{k}({v:.4f})" for k, v in layer_rank))
    # 关键 k=6 处保持率（全部 UAV 移除 = 跨层桥全断）
    print(f"  k=6 保持率: worst={scen_profiles['worst'][6]:.3f} air={scen_profiles['air'][6]:.3f} "
          f"space={scen_profiles['space'][6]:.3f} ground={scen_profiles['ground'][6]:.3f} "
          f"random={scen_profiles['random'][6]:.3f}")

    # ---- A2 跨层能力置换（Φ-A 加权语义, 三层）----
    # 层权重: space=100, air=10, ground=1（Φ-A: 总加权能力）
    w_layer = {'space': 100.0, 'air': 10.0, 'ground': 1.0}
    def Phi_A(G, weights=None, **kw):
        if weights is None:
            return sum(w_layer[layers0[v]] for v in G.nodes())
        return sum(weights[v] for v in G.nodes())
    profA = failure_profile_greedy(G0, Phi_A, max_k=G0.number_of_nodes())
    eA = eps_of_profile(profA, sp['decr_linear'])
    # 置换 space↔air 权重（同构图，仅能力分配变化）
    layers_sw = dict(layers0)
    w_sw = {v: w_layer['space'] if layers0[v] == 'air' else
                w_layer['air'] if layers0[v] == 'space' else
                w_layer['ground'] for v in G0.nodes()}
    profA_sw = failure_profile_greedy(G0, lambda G, **kw: Phi_A(G, weights=w_sw), max_k=G0.number_of_nodes())
    eA_sw = eps_of_profile(profA_sw, sp['decr_linear'])
    dA = eA_sw - eA
    print(f"\n=== A2 跨层置换（Φ-A, φ=2(1-q)）===")
    print(f"  原始 ε = {eA:.4f} | space↔air 权重置换 ε = {eA_sw:.4f} | Δ = {dA:.4f} ({dA/eA*100:.1f}%)")

    # ---- 大规模三层实例（论文 §V-F.5: 30 LEO + 20 UAV + 60 ground, E=173）----
    print("\n=== 大规模实例 (30+20+60, N=110) ===")
    inst_big = run_instance(30, 20, 60, 42)
    print(f"  {inst_big['name']}: N={inst_big['N']}, E={inst_big['E']}, 连通={nx.is_connected(inst_big['G'])}")
    print(f"  单调: {inst_big['mono']} | 可容许全凹: {inst_big['adm_ok']} | 递增非凹: {inst_big['inc_bad']}")
    for k, v in inst_big['cls'].items():
        print(f"    {k:<14}: {v}")
    Gb, layersb = inst_big['G'], inst_big['layers']
    Nb = Gb.number_of_nodes()
    scen_b = {}
    scen_b['worst']  = failure_profile_greedy(Gb, Phi_gcc, max_k=Nb)
    scen_b['space']  = layer_profile(Gb, layersb, 'space', Phi_gcc, Nb)
    scen_b['air']    = layer_profile(Gb, layersb, 'air', Phi_gcc, Nb)
    scen_b['ground'] = layer_profile(Gb, layersb, 'ground', Phi_gcc, Nb)
    eps_b = {s: eps_of_profile(p, sp['decr_uniform']) for s, p in scen_b.items()}
    print("  层攻击 ε(uniform):", {k: round(v, 4) for k, v in eps_b.items()})
    layer_rank_b = sorted([(k, v) for k, v in eps_b.items() if k in ('space', 'air', 'ground')],
                          key=lambda x: x[1])
    print("  单层关键性排序:", " < ".join(f"{k}({v:.4f})" for k, v in layer_rank_b))

    # ---- 保存 CSV ----
    with open(os.path.join(DATADIR, 'p14_air_layer.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        # 表1: 实例 pass rates
        w.writerow(['== instance_pass ==', 'name', 'N', 'E', 'monotone', 'adm_all_concave', 'inc_anomalous'])
        for inst in instances:
            w.writerow(['instance', inst['name'], inst['N'], inst['E'], inst['mono'],
                        inst['adm_ok'], inst['inc_bad']])
        # 表2: 主实例 7 谱冗余曲线 + 分类
        w.writerow(['== main_instance_curves ==', 'spectrum', 'r0', 'r0.1', 'r0.2', 'r0.3', 'r0.4', 'class'])
        for sname in sp:
            v = inst0['vals'][sname]
            w.writerow(['curve', sname, *[f"{x:.6f}" for x in v], inst0['cls'][sname]])
        # 表3: 层定向攻击 ε + 剖面
        w.writerow(['== layer_attack_eps ==', 'scenario', 'eps_uniform', 'note'])
        for sname, e in eps_scen.items():
            w.writerow(['attack', sname, f"{e:.6f}", ''])
        w.writerow(['attack_note', 'random_overest_worst_pct', f"{overest_worst*100:.2f}", ''])
        w.writerow(['attack_note', 'random_overest_air_pct', f"{overest_air*100:.2f}", ''])
        w.writerow(['attack_note', 'most_critical_layer', most_critical, ''])
        w.writerow(['== layer_attack_profiles ==', 'scenario', 'k', 'retention'])
        for sname, prof in scen_profiles.items():
            for k in range(0, N0 + 1):
                w.writerow(['profile', sname, k, f"{prof[k]:.6f}"])
        # 表4: A2 跨层置换
        w.writerow(['== A2_cross_layer ==', 'phi', 'eps_orig', 'eps_swapped', 'delta', 'delta_pct'])
        w.writerow(['A2', 'decr_linear', f"{eA:.6f}", f"{eA_sw:.6f}", f"{dA:.6f}", f"{dA/eA*100:.2f}"])
        # 表5: 大规模实例（论文 §V-F.5: 30 LEO + 20 UAV + 60 ground, N=110, E=173）
        w.writerow(['== large_110 ==', 'name', 'N', 'E', 'monotone', 'adm_ok', 'inc_bad'])
        w.writerow(['large', inst_big['name'], inst_big['N'], inst_big['E'], inst_big['mono'],
                    inst_big['adm_ok'], inst_big['inc_bad']])
        w.writerow(['large_curves', 'spectrum', 'class'])
        for sname in sp:
            w.writerow(['large_curves', sname, inst_big['cls'][sname]])
        w.writerow(['== large_eps ==', 'scenario', 'eps_uniform'])
        for sname, e in eps_b.items():
            w.writerow(['large_eps', sname, f"{e:.6f}"])
    print(f"\n已存: p14_air_layer.csv")

    # ---- 汇总 pass rates ----
    print("\n=== 汇总（%d 个三层实例）===" % len(instances))
    for key, lab in [('mono', '单调'), ('adm_ok', '可容许全凹'), ('inc_bad', '递增非凹')]:
        cnt = sum(1 for i in instances if i[key])
        print(f"  {lab}: {cnt}/{len(instances)}")

if __name__ == '__main__':
    main()
