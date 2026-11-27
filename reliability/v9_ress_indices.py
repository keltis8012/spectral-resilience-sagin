
"""Two published RESS indices as protection rankings, on the same systems.

E_N = (1/(n(n-1))) sum_{i != j} 1/d_ij   (Wang et al., RESS 241 (2024) 109681, Eq. 10)
LCC = M/N                                 (structural resilience measure, same paper)

Node ranking uses the deterministic marginal on the intact graph,
I_i = f(G) - f(G - {i}); the top-k set is then scored with the same
protection-gain functional as Table 2 on common random numbers.
"""
import re, os, json
import numpy as np, networkx as nx
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from paths import ROOT  # datasets/matpower; override with MATPOWER_ROOT
HERE = os.path.dirname(os.path.abspath(__file__))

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
    return dict(n=n, load=load, cap=cap, total=load.sum(),
                I=np.array([int(r[0])-1 for r in br]), J=np.array([int(r[1])-1 for r in br]))

def served(c, keep):
    n = c['n']; m = keep[c['I']] & keep[c['J']]
    a, b = c['I'][m], c['J'][m]
    if len(a) == 0:
        idx = np.where(keep)[0]
        return float(np.minimum(c['load'][idx], c['cap'][idx]).sum() / c['total'])
    g = csr_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    dem = np.bincount(lab[keep], weights=c['load'][keep], minlength=lab.max()+1)
    gen = np.bincount(lab[keep], weights=c['cap'][keep], minlength=lab.max()+1)
    return float(np.minimum(dem, gen).sum() / c['total'])

def graph(c, drop=None):
    n = c['n']; G = nx.Graph(); G.add_nodes_from(range(n)); G.add_edges_from(zip(c['I'].tolist(), c['J'].tolist()))
    if drop is not None: G.remove_node(drop)
    return G

def lcc(G):
    if G.number_of_nodes() == 0: return 0.0
    return max(len(x) for x in nx.connected_components(G)) / G.number_of_nodes()

def eff(G):
    if G.number_of_nodes() < 2: return 0.0
    return nx.global_efficiency(G)

p = 0.02
out = {}
print(f"{'system':<9}{'index':<8}{'top-3':<22}{'gain k=1':>9}{'gain k=3':>9}")
for name in ['IEEE24', 'IEEE39', 'IEEE118', 'UK']:
    c = parse(name); n = c['n']
    G0 = graph(c)
    for label, f in [('E_N', eff), ('LCC', lcc)]:
        base = f(G0)
        imp = np.array([base - f(graph(c, drop=i)) for i in range(n)])
        ranking = list(np.argsort(-imp))
        # protection gain with CRN
        rng = np.random.default_rng(6060)
        ne = 4000
        keep = rng.random((ne, n)) >= p
        v0 = np.array([served(c, keep[s]) for s in range(ne)])
        b = v0.mean()
        def gain(prot):
            v = np.empty(ne)
            for s in range(ne):
                k2 = keep[s].copy()
                for i in prot: k2[i] = True
                v[s] = served(c, k2)
            return 100 * (v.mean() - b) / (1 - b)
        g1 = gain(ranking[:1]); g3 = gain(ranking[:3])
        out.setdefault(name, {})[label] = dict(top=[int(x)+1 for x in ranking[:3]], g1=round(float(g1),1), g3=round(float(g3),1))
        print(f"{name:<9}{label:<8}{str([int(x)+1 for x in ranking[:3]]):<22}{g1:>9.1f}{g3:>9.1f}")
json.dump(out, open(os.path.join(HERE, 'V9_ress_indices.json'), 'w'), indent=1)
