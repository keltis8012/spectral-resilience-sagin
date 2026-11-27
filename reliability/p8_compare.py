
"""Compare the structural served-demand functional with a DC power-flow
served-demand functional along the worst-case removal path."""
import re, os, json
import numpy as np
from scipy.optimize import linprog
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
    return dict(name=name, n=n, dem=dem, gc=gc, total=dem.sum(),
                edges=[(int(r[0]) - 1, int(r[1]) - 1) for r in br],
                bus=bus, gen=gen, br=br)

def structural(c, failed):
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

def dcopf(c, failed):
    bus, gen, br = c['bus'], c['gen'], c['br']; n = bus.shape[0]
    alive = np.ones(n, bool); alive[list(failed)] = False
    Pd = bus[:, 2].copy(); Pd[~alive] = 0.0; total = bus[:, 2].sum()
    lines = []
    for r in br:
        i, j = int(r[0]) - 1, int(r[1]) - 1
        if alive[i] and alive[j] and abs(r[3]) > 1e-9:
            lines.append((i, j, 1.0 / r[3], r[5] if r[5] > 0 else 1e6))
    gens = [(int(r[0]) - 1, r[8]) for r in gen if int(r[7]) > 0 and r[8] > 0 and alive[int(r[0]) - 1]]
    if not lines: return 0.0
    ng = len(gens); nv = n + ng + n
    cost = np.zeros(nv); cost[n + ng:] = -Pd
    Aeq = []; beq = []
    row = np.zeros(nv); row[0] = 1; Aeq.append(row); beq.append(0.0)
    for i in range(n):
        row = np.zeros(nv)
        for (u, v, b, rate) in lines:
            if u == i: row[u] += b; row[v] -= b
            elif v == i: row[v] += b; row[u] -= b
        for k, (gi, pmax) in enumerate(gens):
            if gi == i: row[n + k] -= 1.0
        row[n + ng + i] += Pd[i]
        Aeq.append(row); beq.append(0.0)
    Aub = []; bub = []
    for (u, v, b, rate) in lines:
        row = np.zeros(nv); row[u] += b; row[v] -= b
        Aub.append(row); bub.append(rate); Aub.append(-row); bub.append(rate)
    bounds = [(None, None)] * n + [(0.0, pmax) for (gi, pmax) in gens] + [(0.0, 1.0)] * n
    res = linprog(cost, A_ub=np.array(Aub), b_ub=np.array(bub), A_eq=np.array(Aeq),
                  b_eq=np.array(beq), bounds=bounds, method='highs')
    return 0.0 if not res.success else float(-res.fun) / total

out = {}
for name in ['IEEE24', 'IEEE39', 'IEEE118', 'UK']:
    c = parse_case(name); n = c['n']
    S = [structural(c, [])]; D = [dcopf(c, [])]
    failed = []
    for k in range(1, 7):
        best, bv = None, None
        for i in range(n):
            if i in failed: continue
            v = structural(c, failed + [i])
            if bv is None or v < bv: bv, best = v, i
        failed.append(best)
        S.append(structural(c, failed)); D.append(dcopf(c, failed))
    gaps = [round(s - d, 4) for s, d in zip(S, D)]
    out[name] = dict(structural=[round(x,4) for x in S], dc=[round(x,4) for x in D], gap=gaps)
    print(name)
    print('  structural:', [round(x,4) for x in S])
    print('  dc power :', [round(x,4) for x in D])
    print('  gap      :', gaps)
json.dump(out, open(os.path.join(HERE,'p8_structural_vs_dc.json'),'w'), indent=1)
