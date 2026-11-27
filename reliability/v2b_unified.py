
"""INDEPENDENT VERIFICATION, stage 2.
Recomputes (a) expected retention and loss ratios at three failure rates and
(b) the protection-gain table, with a different RNG, different sampler and
reported standard errors."""
import re, os, json
import numpy as np, networkx as nx
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from paths import ROOT  # datasets/matpower; override with MATPOWER_ROOT
HERE = os.path.dirname(os.path.abspath(__file__))
V1 = json.load(open(os.path.join(HERE, 'V1_case_profile.json')))
V9 = json.load(open(os.path.join(HERE, 'V9_ress_indices.json')))
rng = np.random.default_rng(424242)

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

print('=== (a) expected retention, LOLP, and loss ratio at three rates ===')
out = {}
for name in ['IEEE24', 'IEEE39', 'IEEE118', 'UK']:
    c = parse(name); n = c['n']; rho = V1[name]['rho']
    xs = np.arange(len(rho)) / n
    rec = {}
    for p in (0.01, 0.02, 0.05):
        nsim = 20000
        keep = rng.random((nsim, n)) >= p
        vals = np.array([phi(c, keep[s]) for s in range(nsim)])
        E = vals.mean(); se = vals.std() / np.sqrt(nsim)
        rq = float(np.interp(p, xs, rho))
        rec[str(p)] = dict(E=round(float(E), 5), se=round(float(se), 5),
                           LOLP=round(float((vals < 1 - 1e-9).mean()), 3),
                           rho_p=round(rq, 4), ratio=round((1 - rq) / (1 - E), 2))
    out[name] = rec
    print(f"  {name}: E .01={rec['0.01']['E']} .02={rec['0.02']['E']} .05={rec['0.05']['E']} | "
          f"LOLP .02={rec['0.02']['LOLP']} | ratios {rec['0.01']['ratio']}/{rec['0.02']['ratio']}/{rec['0.05']['ratio']}")
    print(f"      1-(1-p)^nd with nd={int((c['load']>0).sum())}: "
          f"{round(1-(1-0.02)**int((c['load']>0).sum()),3)}")

print()
print('=== (b) protection gain (% of removable unserved demand), p=0.02 ===')
p = 0.02; nsim = 6000
dec = {}
for name in ['IEEE24', 'IEEE39', 'IEEE118', 'UK']:
    c = parse(name); n = c['n']
    keep = rng.random((nsim, n)) >= p
    def Eprot(prot):
        v = np.empty(nsim)
        for s in range(nsim):
            k2 = keep[s].copy()
            for i in prot: k2[i] = True
            v[s] = phi(c, k2)
        return v.mean(), v.std() / np.sqrt(nsim)
    base, base_se = Eprot([])
    G = nx.Graph(); G.add_nodes_from(range(n))
    for a, b in zip(c['I'], c['J']): G.add_edge(int(a), int(b))
    betw = nx.betweenness_centrality(G)
    load_order = np.argsort(-c['load'])
    deg_order = np.argsort(-c['deg'])
    betw_order = [i for i, _ in sorted(betw.items(), key=lambda kv: -kv[1])]
    dec[name] = {'base': round(float(base), 4), 'rows': {}}
    for k in (1, 3):
        w = V1[name]['worst'][k - 1]          # 0-based, verified independently
        g = {}
        g['worst'], _ = Eprot(list(w))
        g['load'], _ = Eprot(list(load_order[:k]))
        g['degree'], _ = Eprot(list(deg_order[:k]))
        g['betw'], _ = Eprot(list(betw_order[:k]))
        rnd = []
        for t in range(20):
            rnd.append(Eprot(list(rng.permutation(n)[:k]))[0])
        g['random'] = float(np.mean(rnd))
        ses = {}
        for lab, key in (('eff', 'E_N'), ('lcc', 'LCC')):
            top = [x - 1 for x in V9[name][key]['top'][:k]]
            g[lab], _s = Eprot(top); ses[lab] = 100 * _s / (1 - base)
        g['load'], _s = Eprot(list(load_order[:k])); ses['load'] = 100 * _s / (1 - base)
        dec[name].setdefault('se', {})[k] = {kk: round(float(vv), 2) for kk, vv in ses.items()}
        dec[name]['rows'][k] = {kk: round(100 * (vv - base) / (1 - base), 1) for kk, vv in g.items()}
        print(f"  {name} k={k}: {dec[name]['rows'][k]}")
json.dump(dict(prob=out, decision=dec), open(os.path.join(HERE, 'V2b_unified_decision.json'), 'w'), indent=1)
