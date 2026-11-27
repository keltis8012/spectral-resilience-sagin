
"""Regression tests for every number the manuscript takes from this directory.

Covers: case statistics; the exact profiles and worst-case sets of Table 1; the
expected retention at p=0.02; the routing aggregate; the three published RESS
indices read off the profile; and the correlated-failure check of supplement S4.8
(saved grid, live sampler calibration, and one live end-to-end run);

The expected values below are the ones printed in the manuscript. Run with

    python test_regression.py            # full suite (about 2-3 minutes)
    python test_regression.py --fast     # skip the Monte Carlo blocks

Any failure means the manuscript and the code have diverged.
"""
import re, os, sys, json
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

HERE = os.path.dirname(os.path.abspath(__file__))
from paths import ROOT  # datasets/matpower; override with MATPOWER_ROOT
FAST = '--fast' in sys.argv

FAILS = []
def check(name, got, want, tol):
    ok = abs(got - want) <= tol
    print(('PASS ' if ok else 'FAIL ') + f'{name}: got {got:.4f}, expected {want:.4f} +- {tol}')
    if not ok: FAILS.append(name)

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
    return dict(n=n, load=load, cap=cap, nb=len(br), total=load.sum(),
                I=np.array([int(r[0]) - 1 for r in br]), J=np.array([int(r[1]) - 1 for r in br]))

def phi(c, failed):
    n = c['n']; keep = np.ones(n, bool); keep[list(failed)] = False
    m = keep[c['I']] & keep[c['J']]
    a, b = c['I'][m], c['J'][m]
    if len(a) == 0:
        idx = np.where(keep)[0]
        return float(np.minimum(c['load'][idx], c['cap'][idx]).sum() / c['total'])
    g = csr_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    dem = np.bincount(lab[keep], weights=c['load'][keep], minlength=lab.max()+1)
    gen = np.bincount(lab[keep], weights=c['cap'][keep], minlength=lab.max()+1)
    return float(np.minimum(dem, gen).sum() / c['total'])

print('--- case statistics ---')
CASES = {'IEEE24': (24, 38, 2850.0), 'IEEE39': (39, 46, 6254.2),
         'IEEE118': (118, 186, 3733.1), 'UK': (29, 99, 56325.9)}
Cs = {}
for k, (n, nb, tot) in CASES.items():
    c = parse(k); Cs[k] = c
    check(f'{k} buses', c['n'], n, 0)
    check(f'{k} branches', c['nb'], nb, 0)
    check(f'{k} demand MW', c['total'], tot, 0.1)

print('--- exact profile, Table 1 ---')
EXPECT_RHO = {
    'IEEE24': [0.8832, 0.7558, 0.5642, 0.3568],
    'IEEE39': [0.8235, 0.7148, 0.6216, 0.5129],
    'IEEE118': [0.9258, 0.8910, 0.8452],
    'UK': [0.8272, 0.7320, 0.6479, 0.5691],
}
EXPECT_WORST = {'IEEE24': [[18], [13, 23], [15, 16, 23], [13, 15, 16, 23]],
                'IEEE39': [[39], [20, 39], [4, 6, 39], [4, 6, 20, 39]]}
cached = os.path.join(HERE, 'V1_case_profile.json')
if os.path.exists(cached):
    V1 = json.load(open(cached))
    for k in CASES:
        for i, want in enumerate(EXPECT_RHO[k]):
            check(f'{k} rho({i+1}/N)', V1[k]['rho'][i + 1], want, 5e-4)
        for i, ws in enumerate(EXPECT_WORST.get(k, [])):
            got = [x + 1 for x in V1[k]['worst'][i]]
            print(('PASS ' if got == ws else 'FAIL ') + f'{k} worst set k={i+1}: {got} vs {ws}')
            if got != ws: FAILS.append(f'{k} worst k={i+1}')
else:
    print('note: V1_case_profile.json missing, skipping cached profile checks')

print('--- expected retention at p=0.02, Table 1 ---')
EXPECT_E = {'IEEE24': 0.979, 'IEEE39': 0.976, 'IEEE118': 0.980, 'UK': 0.980}
if not FAST:
    rng = np.random.default_rng(20261126)
    for k in CASES:
        c = Cs[k]; nsim = 8000
        keep = rng.random((nsim, c['n'])) >= 0.02
        vals = np.array([phi(c, np.where(~keep[s])[0]) for s in range(nsim)])
        check(f'{k} E[phi] p=0.02', vals.mean(), EXPECT_E[k], 0.002)

print('--- routing aggregate, Section 7.7 ---')
EXPECT_REACH_W, EXPECT_REACH_D, TOL = 0.690, 0.931, 0.06
V4 = os.path.join(HERE, 'V4_routing.json')
if os.path.exists(V4):
    rows = json.load(open(V4))
    rw = np.mean([r['rw'] for r in rows]); rd = np.mean([r['rd'] for r in rows])
    check('routing reach worst-case', rw, EXPECT_REACH_W, TOL)
    check('routing reach degree', rd, EXPECT_REACH_D, TOL)
    frac_p = sum(1 for r in rows if r['rw'] < 1-1e-9) / len(rows)
    check('fraction of instances losing a pair', frac_p, 42/45, 0.06)
else:
    print('note: V4_routing.json missing, skipping routing checks')

print('--- published RESS indices vs load ranking, Section 4.1 ---')
UNI = os.path.join(HERE, 'V2b_unified_decision.json')
if os.path.exists(UNI):
    d = json.load(open(UNI))['decision']
    # one run, one seed (424242), one sample size (6000): the text and Table 1 agree by construction
    EXPECT = {'IEEE24': (14.9, 9.7, 29.4), 'IEEE39': (11.5, 11.5, 31.3),
              'IEEE118': (3.4, 1.7, 14.1), 'UK': (8.8, 3.8, 36.6)}
    for k, (e1, e2, e3) in EXPECT.items():
        check(f'{k} RESS efficiency k=3', d[k]['rows']['3']['eff'], e1, 0.15)
        check(f'{k} RESS component-share k=3', d[k]['rows']['3']['lcc'], e2, 0.15)
        check(f'{k} load ranking k=3 (Table 1)', d[k]['rows']['3']['load'], e3, 0.15)
else:
    print('note: V2b_unified_decision.json missing')

print('--- correlated-failure check, supplement S4.8 ---')
E1P = os.path.join(HERE, 'E1_paired.json')
E1C = os.path.join(HERE, 'E1_correlated.json')
if os.path.exists(E1P) and os.path.exists(E1C):
    EP = json.load(open(E1P)); EC = json.load(open(E1C))
    cells = [d for sysd in EP.values() for d in sysd.values()]
    nz = [d for d in cells if d['diff'] != 0]
    # the manuscript quotes: 1.1 to 15.1 points, paired SE at most 1.3, t 3.7 to 14.1
    check('correlated min advantage', min(d['diff'] for d in nz), 1.1, 0.05)
    check('correlated max advantage', max(d['diff'] for d in nz), 15.1, 0.05)
    check('correlated max paired SE', max(d['se'] for d in nz), 1.3, 0.05)
    check('correlated min t', min(d['t'] for d in nz), 3.7, 0.05)
    check('correlated max t', max(d['t'] for d in nz), 14.1, 0.05)
    # the load ranking must never fall below the worst-case set, at any rho
    neg = [d for d in cells if d['diff'] < 0]
    print(('PASS ' if not neg else 'FAIL ') + f'load ranking never trails the worst-case set ({len(neg)} violations)')
    if neg: FAILS.append('correlated ordering')
    # the British system ties at every rho because the two rules select the same three buses
    ukties = all(abs(d['diff']) < 1e-9 for d in EP['UK'].values())
    print(('PASS ' if ukties else 'FAIL ') + f'UK 29-bus ties at every rho: {ukties}')
    if not ukties: FAILS.append('correlated UK tie')
    # the sampler must keep the marginal failure probability at p = 0.02
    rates = [EC[k]['rho'][r]['emp_fail_rate'] for k in EC for r in EC[k]['rho']]
    check('correlated min realised failure rate', min(rates), 0.02, 0.004)
    check('correlated max realised failure rate', max(rates), 0.02, 0.004)
else:
    print('note: E1_paired.json / E1_correlated.json missing, skipping cached correlated checks')

if os.path.exists(E1P):
    import networkx as nx
    from scipy.stats import norm
    def _blocks(c):
        G = nx.Graph(); G.add_nodes_from(range(c['n']))
        for a, b in zip(c['I'], c['J']): G.add_edge(int(a), int(b))
        comms = list(nx.community.greedy_modularity_communities(G))
        lab = np.zeros(c['n'], dtype=int)
        for j, com in enumerate(comms):
            for i in com: lab[i] = j
        return lab
    print('--- correlated sampler calibration (live, 40000 latent draws) ---')
    rng2 = np.random.default_rng(20261127)
    for k in ['IEEE24', 'UK']:
        c = Cs[k]; lab = _blocks(c); nb = int(lab.max()) + 1
        for rho in (0.0, 0.6):
            N = 40000
            U = rng2.standard_normal((N, nb))[:, lab]
            E = rng2.standard_normal((N, c['n']))
            Z = np.sqrt(rho) * U + np.sqrt(1 - rho) * E
            fails = Z < norm.ppf(0.02)
            check(f'{k} rho={rho} realised marginal', fails.mean(), 0.02, 0.002)
            idx = np.where(lab == 0)[0]
            if len(idx) >= 2:
                got = float(np.corrcoef(Z[:, idx[0]], Z[:, idx[1]])[0, 1])
                check(f'{k} rho={rho} within-block latent corr', got, rho, 0.02)
    print('--- correlated experiment end to end (live, IEEE 24-bus, rho=0.6) ---')
    if not FAST:
        c = Cs['IEEE24']; lab = _blocks(c); nb = int(lab.max()) + 1
        NS = 2000; rho = 0.6
        rng3 = np.random.default_rng(20260101)
        U = rng3.standard_normal((NS, nb))[:, lab]
        E = rng3.standard_normal((NS, c['n']))
        keepm = (np.sqrt(rho) * U + np.sqrt(1 - rho) * E) >= norm.ppf(0.02)
        def _gv(prot):
            v = np.empty(NS)
            for s in range(NS):
                kk = keepm[s].copy()
                for i in prot: kk[i] = True
                v[s] = phi(c, np.where(~kk)[0])
            return float(v.mean())
        b = _gv([])
        W = [int(x) for x in V1['IEEE24']['worst'][2]]
        L = list(np.argsort(-c['load'])[:3])
        gL = 100 * (_gv(L) - b) / (1 - b); gW = 100 * (_gv(W) - b) / (1 - b)
        print(f'       live rho=0.6 k=3: load {gL:.1f} vs worst {gW:.1f}')
        ok = gL > gW
        print(('PASS ' if ok else 'FAIL ') + f'live correlated run: load ranking ahead ({gL:.1f} > {gW:.1f})')
        if not ok: FAILS.append('correlated live ordering')

print()
if FAILS:
    print(f'{len(FAILS)} FAILURE(S): ' + ', '.join(FAILS))
    sys.exit(1)
print('all checks passed')
