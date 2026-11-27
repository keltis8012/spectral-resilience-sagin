
"""INDEPENDENT VERIFICATION, stage 1.
Fresh implementation: scipy csgraph for components, different parsing, no reuse
of the earlier union-find. Recomputes case statistics, exact profiles, worst sets
and demand ranks."""
import re, os, json, itertools
import numpy as np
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
            if not ln: continue
            rows.append([float(t) for t in ln.split()])
        return np.array(rows)
    bus, gen, br = grab('bus'), grab('gen'), grab('branch')
    n = len(bus)
    load = bus[:, 2]
    cap = np.zeros(n)
    for g in gen:
        if g[7] > 0:
            cap[int(g[0]) - 1] += g[8]
    I = np.array([int(r[0]) - 1 for r in br]); J = np.array([int(r[1]) - 1 for r in br])
    return dict(n=n, load=load, cap=cap, I=I, J=J, nb=len(br), total=load.sum())

def phi(c, failed):
    n = c['n']
    keep = np.ones(n, bool); keep[list(failed)] = False
    rows = keep[c['I']] & keep[c['J']]
    a = c['I'][rows]; b = c['J'][rows]
    if len(a) == 0:
        # no edges at all: every surviving bus is its own island
        comp = np.where(keep)[0]
        dem = np.zeros(n); gen = np.zeros(n)
        dem[comp] = c['load'][comp]; gen[comp] = c['cap'][comp]
        return float(np.minimum(dem, gen)[comp].sum() / c['total'])
    g = csr_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    dem = np.bincount(lab[keep], weights=c['load'][keep], minlength=lab.max() + 1)
    gen = np.bincount(lab[keep], weights=c['cap'][keep], minlength=lab.max() + 1)
    # components with no kept node contribute 0; that is fine
    return float(np.minimum(dem, gen).sum() / c['total'])

res = {}
for name, kmax in [('IEEE24', 4), ('IEEE39', 4), ('IEEE118', 3), ('UK', 4)]:
    c = parse(name)
    base = phi(c, ())
    rho = [1.0]; wsets = []
    for k in range(1, kmax + 1):
        best, bv = None, None
        for S in itertools.combinations(range(c['n']), k):
            v = phi(c, S)
            if bv is None or v < bv - 1e-12:
                bv, best = v, S
        rho.append(round(bv, 4)); wsets.append(list(best))
    rank = int(np.argsort(-c['load']).tolist().index(wsets[0][0])) + 1
    res[name] = dict(n=c['n'], branches=int(c['nb']), demand=round(float(c['total']), 1),
                     base=round(float(base), 6), rho=rho, worst=wsets,
                     worst_single_load_rank=rank,
                     worst_single_load=round(float(c['load'][wsets[0][0]]), 1))
    print(name, json.dumps(res[name]))
json.dump(res, open(os.path.join(HERE, 'V1_case_profile.json'), 'w'), indent=1)
