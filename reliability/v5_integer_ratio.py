
"""Compare the worst/expected loss ratio at integer removal budgets (q = k/N),
which avoids interpolation at fractional buses."""
import re, os, json
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from paths import ROOT  # datasets/matpower; override with MATPOWER_ROOT
HERE = os.path.dirname(os.path.abspath(__file__))
V1 = json.load(open(os.path.join(HERE, 'V1_case_profile.json')))
rng = np.random.default_rng(555)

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
                I=np.array([int(r[0]) - 1 for r in br]), J=np.array([int(r[1]) - 1 for r in br]))

def phi(c, keep):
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

print(f"{'system':<9}{'N':>4}{'p=1/N':>8}{'rho(1/N)':>10}{'E[phi]':>9}{'ratio':>8}   {'p=2/N':>8}{'rho(2/N)':>10}{'E':>9}{'ratio':>8}")
out = {}
for name in ['IEEE24', 'IEEE39', 'IEEE118', 'UK']:
    c = parse(name); n = c['n']; rho = V1[name]['rho']
    row = {}
    for k in (1, 2):
        if k >= len(rho): continue
        p = k / n; nsim = 12000
        keep = rng.random((nsim, n)) >= p
        vals = np.array([phi(c, keep[s]) for s in range(nsim)])
        E = vals.mean(); r = (1 - rho[k]) / (1 - E)
        row[k] = dict(p=round(p, 4), rho=rho[k], E=round(float(E), 4), ratio=round(float(r), 2))
    out[name] = row
    r1 = row.get(1, {}); r2 = row.get(2, {})
    print(f"{name:<9}{n:>4}{r1.get('p',0):>8.4f}{r1.get('rho',0):>10.4f}{r1.get('E',0):>9.4f}{r1.get('ratio',0):>8.2f}"
          f"   {r2.get('p',0):>8.4f}{r2.get('rho',0):>10.4f}{r2.get('E',0):>9.4f}{r2.get('ratio',0):>8.2f}")
json.dump(out, open(os.path.join(HERE, 'V5_integer_ratio.json'), 'w'), indent=1)
