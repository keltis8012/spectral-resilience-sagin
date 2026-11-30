
"""Exact failure profile on the transmission systems: exhaustive enumeration over
removal sets up to the largest budget that is feasible."""
import re, os, json, itertools
import numpy as np
from paths import ROOT  # datasets/matpower; override with MATPOWER_ROOT
HERE = os.path.dirname(os.path.abspath(__file__))

def parse_case(name):
    txt = open(os.path.join(ROOT, name, 'System.m'), encoding='utf-8', errors='ignore').read()
    def block(k):
        m = re.search(r'mpc\.' + k + r'\s*=\s*\[(.*?)\];', txt, re.S); rows = []
        for line in m.group(1).split('\n'):
            line = line.split('%')[0].replace(';', ' ').strip()
            if line:
                v = [float(x) for x in re.split(r'[\s\t]+', line) if x != '']
                if v: rows.append(v)
        return np.array(rows)
    bus = block('bus'); gen = block('gen'); br = block('branch')
    n = bus.shape[0]; dem = bus[:, 2].astype(float); gc = np.zeros(n)
    for r in gen:
        if int(r[7]) > 0: gc[int(r[0]) - 1] += r[8]
    return dict(n=n, dem=dem, gc=gc, total=dem.sum(),
                edges=[(int(r[0]) - 1, int(r[1]) - 1) for r in br])

def served(c, failed):
    n = c['n']; alive = np.ones(n, bool); alive[list(failed)] = False
    par = list(range(n))
    def f(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    for (u, v) in c['edges']:
        if alive[u] and alive[v]:
            ru, rv = f(u), f(v)
            if ru != rv: par[ru] = rv
    d = {}; g = {}
    for i in range(n):
        if not alive[i]: continue
        r = f(i); d[r] = d.get(r, 0.0) + c['dem'][i]; g[r] = g.get(r, 0.0) + c['gc'][i]
    return sum(min(d[r], g[r]) for r in d) / c['total']

out = {}
plan = {'IEEE24': 4, 'IEEE39': 4, 'IEEE118': 3, 'UK': 4}
for name, kmax in plan.items():
    c = parse_case(name); n = c['n']
    rho = [1.0]; worst = []
    for k in range(1, kmax + 1):
        best, bv = None, None
        for S in itertools.combinations(range(n), k):
            v = served(c, S)
            if bv is None or v < bv - 1e-12: bv, best = v, S
        rho.append(round(float(bv), 4)); worst.append([int(x) + 1 for x in best])
    out[name] = dict(n=n, rho_exact=rho, worst_sets=worst)
    print(name, 'exact rho:', rho, '| worst sets:', worst)
json.dump(out, open(os.path.join(HERE, 'p11_exact_profile.json'), 'w'), indent=1)
