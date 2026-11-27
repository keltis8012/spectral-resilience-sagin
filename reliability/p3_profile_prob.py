
"""Failure profiles, probabilistic reliability metrics and importance measures
on standard transmission systems."""
import re, os, json
import numpy as np

from paths import ROOT  # datasets/matpower; override with MATPOWER_ROOT
CASES = ['IEEE24', 'IEEE39', 'IEEE118', 'UK']
HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(20261125)

def parse_case(name):
    txt = open(os.path.join(ROOT, name, 'System.m'), encoding='utf-8', errors='ignore').read()
    def block(key):
        m = re.search(r'mpc\.' + key + r'\s*=\s*\[(.*?)\];', txt, re.S)
        rows = []
        for line in m.group(1).split('\n'):
            line = line.split('%')[0].replace(';', ' ').strip()
            if line:
                vals = [float(x) for x in re.split(r'[\s\t]+', line) if x != '']
                if vals: rows.append(vals)
        return np.array(rows)
    bus = block('bus'); gen = block('gen'); br = block('branch')
    n = bus.shape[0]
    demand = bus[:, 2].astype(float)
    gencap = np.zeros(n)
    for row in gen:
        if int(row[7]) > 0:
            gencap[int(row[0]) - 1] += row[8]
    edges = [(int(r[0]) - 1, int(r[1]) - 1) for r in br]
    # simple neighbour lists for union-find
    return dict(name=name, n=n, demand=demand, gencap=gencap, edges=edges,
                total=demand.sum(), deg=np.zeros(n))

class Grid:
    def __init__(self, c):
        self.n = c['n']; self.demand = c['demand']; self.gencap = c['gencap']
        self.edges = c['edges']; self.total = c['total']
        self.deg = np.zeros(self.n)
        for (u, v) in self.edges:
            self.deg[u] += 1; self.deg[v] += 1
    def served(self, alive):
        parent = list(range(self.n))
        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]; a = parent[a]
            return a
        for (u, v) in self.edges:
            if alive[u] and alive[v]:
                ru, rv = find(u), find(v)
                if ru != rv: parent[ru] = rv
        demo = {}; gen = {}
        for i in range(self.n):
            if not alive[i]: continue
            r = find(i)
            demo[r] = demo.get(r, 0.0) + self.demand[i]
            gen[r] = gen.get(r, 0.0) + self.gencap[i]
        s = 0.0
        for r in demo:
            s += min(demo[r], gen[r])
        return s / self.total if self.total > 0 else 1.0

def profile_greedy(g, steps):
    alive = [True] * g.n
    rho = [1.0]; order = []
    for k in range(1, steps + 1):
        best, bestv = None, None
        for i in range(g.n):
            if not alive[i]: continue
            alive[i] = False
            v = g.served(alive)
            alive[i] = True
            if bestv is None or v < bestv:
                bestv, best = v, i
        alive[best] = False
        order.append(best)
        rho.append(bestv)
    return rho, order

def mc_metrics(g, p, nsim, protected=frozenset()):
    phis = np.empty(nsim)
    for s in range(nsim):
        alive = rng.random(g.n) >= p
        for i in protected: alive[i] = True
        phis[s] = g.served(alive)
    return phis

out = {}
for name in CASES:
    c = parse_case(name); g = Grid(c)
    steps = min(g.n - 1, 24)
    rho, order = profile_greedy(g, steps)
    rec = dict(n=g.n, nbranch=len(g.edges), total_MW=round(float(g.total),1),
               profile=[round(x, 5) for x in rho])
    # greedy worst-case order, first 10
    rec['worst_order'] = [int(i) + 1 for i in order[:10]]
    # probabilistic metrics
    probs = {}
    for p in (0.01, 0.02, 0.05):
        phis = mc_metrics(g, p, 4000)
        probs[str(p)] = dict(E_phi=round(float(phis.mean()), 5),
                             LOLP=round(float((phis < 1 - 1e-9).mean()), 4),
                             E_unserved=round(float(1 - phis.mean()), 5))
    rec['prob'] = probs
    # importance at p=0.02: E[phi | i works] - E[phi | i fails]
    p0 = 0.02; nsim = 2000
    base_alive = [rng.random(g.n) >= p0 for _ in range(nsim)]
    def phi_with(fixed_fail):
        v = 0.0
        for s in range(nsim):
            alive = base_alive[s].copy()
            for i in fixed_fail: alive[i] = False
            v += g.served(alive)
        # E[phi | i fails]: others random. For 'works' case use base with i alive.
        return v / nsim
    Efail = np.array([phi_with([i]) for i in range(g.n)])
    Ework = np.array([ (lambda i: (lambda: None))(i) for i in range(g.n)])
    # E[phi | i works]
    Eworks = []
    for i in range(g.n):
        v = 0.0
        for s in range(nsim):
            alive = base_alive[s].copy(); alive[i] = True
            v += g.served(alive)
        Eworks.append(v / nsim)
    Eworks = np.array(Eworks)
    imp = Eworks - Efail
    rec['importance_top'] = [int(i) + 1 for i in np.argsort(-imp)[:10]]
    out[name] = rec
    print(name, 'rho(1/N..4/N)=', rec['profile'][1:5], '| E[phi] p=0.02:', probs['0.02'])
    print('   worst-case order:', rec['worst_order'][:6], '| importance order:', rec['importance_top'][:6])

json.dump(out, open(os.path.join(HERE,'p3_profile_prob.json'),'w'), indent=1)
