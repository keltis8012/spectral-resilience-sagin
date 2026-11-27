
"""E1: correlated-failure sensitivity for the protection ranking.

Model: block-equicorrelated failures via a latent Gaussian variable.
    Z_i = sqrt(rho) * U_{b(i)} + sqrt(1-rho) * E_i,      U_b, E_i ~ N(0,1)
    bus i fails  <=>  Z_i < Phi^{-1}(p)
Marginal failure probability is exactly p for every bus and every rho, so the
comparison with Table 2 (p = 0.02, independent) is apples-to-apples.
rho = 0 recovers the independent model exactly.
Blocks come from greedy modularity communities of the graph.

Everything else -- the served-demand functional, the five rules, the gain
definition 100*(E[phi|protected]-base)/(1-base) -- is copied unchanged from
v2_independent.py.
"""
import re, os, json
import numpy as np, networkx as nx
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import norm

from paths import ROOT  # datasets/matpower; override with MATPOWER_ROOT
HERE = os.path.dirname(os.path.abspath(__file__))
V1 = json.load(open(os.path.join(HERE, 'V1_case_profile.json')))

def parse(name):
    src = open(os.path.join(ROOT, name, 'System.m'), encoding='utf-8', errors='ignore').read()
    def grab(tag):
        m = re.search(r'mpc\.' + tag + r'\s*=\s*\[(.*?)\];', src, re.S)
        rows = []
        for ln in m.group(1).splitlines():
            ln = ln.split('%')[0].strip().rstrip(';').strip()
            if ln: rows.append([float(t) for t in ln.split()])
        return np.array(rows)
    bus, gen, br = grab('bus'), grab('gen'), grab('branch')
    n = len(bus); load = bus[:, 2]; cap = np.zeros(n)
    for g in gen:
        if g[7] > 0: cap[int(g[0]) - 1] += g[8]
    I = np.array([int(r[0]) - 1 for r in br]); J = np.array([int(r[1]) - 1 for r in br])
    deg = np.bincount(np.concatenate([I, J]), minlength=n)
    return dict(n=n, load=load, cap=cap, I=I, J=J, total=load.sum(), deg=deg)

def phi(c, keep):
    if keep.all():
        return 1.0
    n = c['n']; rows = keep[c['I']] & keep[c['J']]
    a = c['I'][rows]; b = c['J'][rows]
    if len(a) == 0:
        idx = np.where(keep)[0]
        return float(np.minimum(c['load'][idx], c['cap'][idx]).sum() / c['total'])
    g = csr_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    dem = np.bincount(lab[keep], weights=c['load'][keep], minlength=lab.max() + 1)
    gen = np.bincount(lab[keep], weights=c['cap'][keep], minlength=lab.max() + 1)
    return float(np.minimum(dem, gen).sum() / c['total'])

def blocks_of(c):
    G = nx.Graph(); G.add_nodes_from(range(c['n']))
    for a, b in zip(c['I'], c['J']): G.add_edge(int(a), int(b))
    comms = list(nx.community.greedy_modularity_communities(G))
    lab = np.zeros(c['n'], dtype=int)
    for j, com in enumerate(comms):
        for i in com: lab[i] = j
    return lab, len(comms), G

def fail_mask(rng, n, p, lab, rho, nsim):
    """keep[s,i] = True means bus i survives in sample s."""
    thr = norm.ppf(p)
    nb = int(lab.max()) + 1
    U = rng.standard_normal((nsim, nb))[:, lab]        # (nsim, n) block shock
    E = rng.standard_normal((nsim, n))
    Z = np.sqrt(rho) * U + np.sqrt(1.0 - rho) * E
    return Z >= thr

P = 0.02
NSIM = 6000
RHO = [0.0, 0.3, 0.6, 0.9]
out = {}
for name in ['IEEE24', 'IEEE39', 'IEEE118', 'UK']:
    c = parse(name); n = c['n']
    lab, nb, G = blocks_of(c)
    sizes = np.bincount(lab)
    print(f"\n=== {name}: n={n}, {nb} blocks, sizes {sizes.tolist()} ===")
    betw = nx.betweenness_centrality(G)
    load_order = np.argsort(-c['load'])
    deg_order = np.argsort(-c['deg'])
    betw_order = [i for i, _ in sorted(betw.items(), key=lambda kv: -kv[1])]
    rng = np.random.default_rng(20261127)
    out[name] = {'n': n, 'blocks': int(nb), 'block_sizes': sizes.tolist(), 'rho': {}}
    for rho in RHO:
        keep = fail_mask(rng, n, P, lab, rho, NSIM)
        emp = 1.0 - keep.mean()
        def Eprot(prot):
            v = np.empty(NSIM)
            for s in range(NSIM):
                k2 = keep[s].copy()
                for i in prot: k2[i] = True
                v[s] = phi(c, k2)
            return float(v.mean())
        base = Eprot([])
        row = {'emp_fail_rate': round(float(emp), 5), 'base': round(base, 5)}
        for k in (1, 3):
            W = [int(x) for x in V1[name]['worst'][k - 1]]
            gains = {}
            gains['worst'] = 100 * (Eprot(W) - base) / (1 - base)
            gains['load'] = 100 * (Eprot(load_order[:k]) - base) / (1 - base)
            gains['degree'] = 100 * (Eprot(deg_order[:k]) - base) / (1 - base)
            gains['betw'] = 100 * (Eprot(betw_order[:k]) - base) / (1 - base)
            rr = []
            for _ in range(10):
                rr.append(Eprot(rng.permutation(n)[:k]))
            gains['random'] = 100 * (float(np.mean(rr)) - base) / (1 - base)
            row[k] = {kk: round(float(v), 1) for kk, v in gains.items()}
        out[name]['rho'][str(rho)] = row
        print(f"  rho={rho}: fail%={emp*100:.2f} base={base:.4f} | k=1 {row[1]} | k=3 {row[3]}")
json.dump(out, open(os.path.join(HERE, 'E1_correlated.json'), 'w'), indent=1)
print("\nwritten E1_correlated.json")
