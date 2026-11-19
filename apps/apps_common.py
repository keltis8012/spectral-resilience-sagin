# -*- coding: utf-8 -*-
"""RESS-v3 "PROFILE" -- application-side experiment library (E6/E7/E8).

Self-contained: builds the 19 real constellation graphs from the released TLE
snapshots, synthetic graph families, the three-layer SAGIN design, failure
profiles, the closed-form certificate bracket (T6), and the redundancy
decision quantities (P2).

Read-only inputs:
  tle/                : 19 TLE snapshots (released with the data package)
Outputs go to ../outputs/apps and ../figures_apps only.

Everything is deterministic: fixed research epoch, fixed seeds.
"""
import os
import sys
import json
import csv
import time
import math
import datetime as dt

import numpy as np
import networkx as nx

try:
    from scipy.spatial import cKDTree
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components as _sp_cc
    _HAVE_SCIPY = True
except Exception:                                     # pragma: no cover
    _HAVE_SCIPY = False

# ----------------------------------------------------------------------------
# paths
# ----------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("PROFILE_ROOT", os.path.dirname(_HERE))
TLE_DIR = os.environ.get("PROFILE_TLE_DIR", os.path.join(ROOT, "datasets", "hf_tle"))
APPS_DIR = _HERE
OUT_DIR = os.path.join(ROOT, "outputs", "apps")
FIG_DIR = os.path.join(ROOT, "figures_apps")
RES_DIR = os.path.join(ROOT, "results")
for _d in (OUT_DIR, FIG_DIR, RES_DIR):
    os.makedirs(_d, exist_ok=True)

# fixed research epoch (same constant as the released data pipeline)
RESEARCH_EPOCH = dt.datetime(2026, 8, 10, 6, 0, 0, tzinfo=dt.timezone.utc)

# per-constellation inter-satellite link threshold (km).  This is the FINAL
# protocol table of the pipeline (same table as criterion_protocol.py CALIB):
# every graph is connected at the fixed research epoch.  ORIG is the raw
# physical link budget, kept for the connectivity audit only.
CALIB = {
    'beidou': 20700.0, 'eutelsat': 48000.0, 'galileo': 22400.0,
    'globalstar': 5800.0, 'glonass': 19500.0, 'gps': 16800.0,
    'hulianwang': 3200.0, 'intelsat': 44400.0, 'iridium': 4200.0,
    'kuiper': 2500.0, 'oneweb': 3625.0, 'orbcomm': 6900.0,
    'planet': 4200.0, 'qianfan': 2700.0, 'sbas': 39500.0, 'ses': 30500.0,
    'spire': 3900.0, 'starlink': 2800.0, 'telesat': 60000.0,
}
ORIG = {
    'starlink': 1500.0, 'oneweb': 2500.0, 'kuiper': 1500.0, 'hulianwang': 2000.0,
    'qianfan': 2000.0, 'iridium': 4200.0, 'globalstar': 4000.0, 'orbcomm': 2000.0,
    'beidou': 6000.0, 'galileo': 8000.0, 'glonass': 6000.0, 'gps': 7000.0,
    'ses': 5000.0, 'intelsat': 8000.0, 'eutelsat': 8000.0, 'planet': 3000.0,
    'spire': 3000.0, 'telesat': 2000.0, 'sbas': 10000.0,
}
CONSTELLATIONS = list(CALIB.keys())

# subsampling protocol for very large snapshots (identical to the released
# profile pipeline: a prefix that keeps several orbital planes)
SAMPLE_LIMIT = {'starlink': 150, 'oneweb': 120, 'kuiper': 120,
                'hulianwang': 120, 'qianfan': 120}

SEED = 20260810


# ----------------------------------------------------------------------------
# TLE loading / SGP4 propagation
# ----------------------------------------------------------------------------
def load_tles(name, limit=None):
    """Return [(name, line1, line2), ...] from the released TLE snapshot."""
    path = os.path.join(TLE_DIR, name + '.tle')
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    lines = [l.strip() for l in open(path, encoding='utf-8', errors='ignore') if l.strip()]
    out = []
    for i in range(0, len(lines) - 2, 3):
        n, l1, l2 = lines[i], lines[i + 1], lines[i + 2]
        if l1.startswith('1 ') and l2.startswith('2 '):
            out.append((n, l1, l2))
            if limit is not None and len(out) >= limit:
                break
    return out


def epoch_jd():
    from sgp4.conveniences import jday
    e = RESEARCH_EPOCH
    return jday(e.year, e.month, e.day, e.hour, e.minute, e.second)


def positions(name, limit=None):
    """SGP4 positions (km, ECI) at the fixed research epoch."""
    from sgp4.api import Satrec
    sats = load_tles(name, limit=limit)
    jd, fr = epoch_jd()
    pos, keep = [], []
    for k, (_, l1, l2) in enumerate(sats):
        try:
            sat = Satrec.twoline2rv(l1, l2)
            e, r, _ = sat.sgp4(jd, fr)
        except Exception:
            e, r = 1, None
        if e == 0 and r is not None:
            pos.append(np.asarray(r, float))
            keep.append(k)
    return np.asarray(pos), keep, sats


def build_constellation(name, limit=None):
    """Build the ISL graph of one constellation at the research epoch."""
    if limit is None:
        limit = SAMPLE_LIMIT.get(name)
    P, keep, sats = positions(name, limit=limit)
    thr = CALIB[name]
    G = nx.Graph()
    G.add_nodes_from(keep)
    if len(P) >= 2:
        tree = cKDTree(P)
        for a, b in sorted(tree.query_pairs(thr)):
            d = float(np.linalg.norm(P[a] - P[b]))
            cap = max(1, int(round(1000.0 * max(0.0, 1.0 - d / (2.0 * thr)))))
            G.add_edge(keep[a], keep[b], dist=d, cap=cap)
    G.graph.update(name=name, n_sats=len(sats), n_propagated=len(P),
                   link_km=thr, epoch=RESEARCH_EPOCH.isoformat())
    return G


# ----------------------------------------------------------------------------
# synthetic families
# ----------------------------------------------------------------------------
def synthetic_graphs():
    """The five synthetic families of the capture study (+ one ER control)."""
    g = {}
    g['star40'] = nx.star_graph(39)
    g['cycle40'] = nx.cycle_graph(40)
    g['grid6'] = nx.convert_node_labels_to_integers(nx.grid_2d_graph(6, 6))
    g['BA40'] = nx.barabasi_albert_graph(40, 2, seed=1)
    g['K20'] = nx.complete_graph(20)
    g['ER40'] = nx.gnp_random_graph(40, 0.10, seed=2)
    return g


# ----------------------------------------------------------------------------
# performance functionals
# ----------------------------------------------------------------------------
def phi_gcc(G):
    """Largest connected component size (absolute)."""
    if G.number_of_nodes() == 0:
        return 0.0
    return float(max((len(c) for c in nx.connected_components(G)), default=0))


def phi_gcc_matrix(A):
    """GCC of a graph given as a scipy.sparse adjacency matrix (fast path)."""
    n, lab = _sp_cc(A, directed=False)
    if n == 0:
        return 0.0
    return float(np.bincount(lab).max())


# ----------------------------------------------------------------------------
# failure profiles (Phi-B: GCC)
# ----------------------------------------------------------------------------
def profile_attack_order(G, order, phi=phi_gcc):
    """Retention profile of a *given* removal order (length N+1)."""
    N = G.number_of_nodes()
    phi0 = phi(G)
    prof = np.zeros(N + 1)
    prof[0] = 1.0
    H = G.copy()
    for k, v in enumerate(order, 1):
        if v in H:
            H.remove_node(v)
        prof[k] = phi(H) / phi0 if phi0 > 0 else 0.0
    return prof


def incident_capacity(G, v):
    """Capability proxy = sum of incident link capacities (1.0 if unweighted)."""
    s = 0.0
    for _, _, d in G.edges(v, data=True):
        s += float(d.get('cap', 1.0))
    return s


def profile_static(G, key, seed=SEED, phi=phi_gcc):
    """Failures in a static centrality order."""
    if key == 'degree':
        order = sorted(G.nodes(), key=lambda v: (-G.degree(v), v))
    elif key == 'betweenness':
        bc = nx.betweenness_centrality(G)
        order = sorted(G.nodes(), key=lambda v: (-bc[v], v))
    elif key == 'random':
        rng = np.random.default_rng(seed)
        order = list(G.nodes())
        rng.shuffle(order)
    elif key == 'capability':
        # capability = incident link weight (distance-derived), see sagin module
        order = sorted(G.nodes(), key=lambda v: (-incident_capacity(G, v), v))
    else:
        raise ValueError(key)
    return profile_attack_order(G, order, phi=phi)


def greedy_attack_order(G, phi=phi_gcc):
    """Myopic worst-case removal order: each step deletes the node whose
    removal minimises phi (ties broken by higher degree, then label)."""
    N = G.number_of_nodes()
    H = G.copy()
    order = []
    for _ in range(N):
        if H.number_of_nodes() == 0:
            break
        best_v, best = None, None
        for v in sorted(H.nodes()):
            H.remove_node(v)
            val = phi(H)
            H.add_node(v)
            for u in list(G.neighbors(v)):
                if u in H:
                    H.add_edge(v, u)
            key = (val, -G.degree(v), v)
            if best is None or key < best:
                best, best_v = key, v
        order.append(best_v)
        H.remove_node(best_v)
    return order


def profile_greedy(G, phi=phi_gcc):
    return profile_attack_order(G, greedy_attack_order(G, phi=phi), phi=phi)


def profile_myopic_adaptive(G, phi=phi_gcc):
    """Pointwise minimum over feasible removal sequences.

    Each component profile is realised by an actual removal order, hence
    >= the exact worst-case profile pointwise; the pointwise minimum is
    therefore still a valid upper bound and is the protocol used for the
    certificate study (a tighter feasible profile => a conservative capture
    rate).  Variants: pure damage greedy, degree order, betweenness order.
    """
    p_g = profile_greedy(G, phi=phi)
    p_d = profile_static(G, 'degree', phi=phi)
    if G.number_of_nodes() <= 160:
        p_b = profile_static(G, 'betweenness', phi=phi)
    else:
        p_b = p_d
    return np.minimum(np.minimum(p_g, p_d), p_b)


# ----------------------------------------------------------------------------
# certificate bracket (Theorem T6)
# ----------------------------------------------------------------------------
def lower_bracket(G):
    """L_k / Phi(G): T6 count bound, S = the k largest-degree vertices.

    L_k = (N-k) / (1 + sum_{v in S}(deg v - 1)) / Phi(G), clipped to [0,1].
    """
    N = G.number_of_nodes()
    phi0 = phi_gcc(G)
    deg = np.array([d for _, d in G.degree()], float)
    cs = np.cumsum(np.sort(deg)[::-1] - 1.0)
    L = np.zeros(N + 1)
    for k in range(1, N + 1):
        den = 1.0 + cs[k - 1]
        L[k] = (N - k) / den / phi0 if den > 0 and phi0 > 0 else 0.0
    L[0] = 1.0
    return np.clip(L, 0.0, 1.0)


class MaskEngine:
    """Bitmask engine for repeated largest-component queries on one graph.

    Used by the decision/protection experiments, where the same graph is
    queried O(N^2) times during a worst-case removal profile.
    """

    def __init__(self, G):
        self.G = G
        self.nodes = sorted(G.nodes(), key=lambda v: str(v))
        self.idx = {v: i for i, v in enumerate(self.nodes)}
        N = len(self.nodes)
        self.N = N
        self.bits = [1 << i for i in range(N)]
        self.adj = [0] * N
        for v in self.nodes:
            m = 0
            for u in G.neighbors(v):
                m |= self.bits[self.idx[u]]
            self.adj[self.idx[v]] = m
        self.full = (1 << N) - 1
        self.phi0 = float(_gcc_bitmask(self.adj, self.full))

    def gcc(self, alive):
        return float(_gcc_bitmask(self.adj, alive))

    def gcc_without(self, alive, v):
        return float(_gcc_bitmask(self.adj, alive & ~self.bits[self.idx[v]]))


def eps_uniform(prof):
    """epsilon_{phi=1}(rho) = integral_0^1 rho dq (trapezoid on the k/N grid)."""
    N = len(prof) - 1
    q = np.linspace(0.0, 1.0, N + 1)
    return float(np.trapz(prof, q))


def eps_phi(prof, phi_fn, M=4001):
    """epsilon_phi(rho) = int rho(q) phi(q) dq / int phi dq."""
    N = len(prof) - 1
    q = np.linspace(0.0, 1.0, M)
    rho = np.interp(q, np.linspace(0.0, 1.0, N + 1), prof)
    w = phi_fn(q)
    return float(np.trapz(rho * w, q) / np.trapz(w, q))


def rho_at(prof, q):
    N = len(prof) - 1
    return np.interp(q, np.linspace(0.0, 1.0, N + 1), prof)


# ----------------------------------------------------------------------------
# redundancy / decision quantities (P2)
# ----------------------------------------------------------------------------
def redundancy_profile(prof, r):
    """(R_r rho)(q) = 1 for q<r, rho(q-r) for q>=r, on the k/N grid."""
    N = len(prof) - 1
    q = np.linspace(0.0, 1.0, N + 1)
    out = np.where(q < r, 1.0, np.interp(np.maximum(q - r, 0.0), q, prof))
    return out


def eps_redundancy(prof, r, phi_fn=None, M=8001):
    """epsilon_phi(R_r rho); phi=None means uniform (phi == 1)."""
    N = len(prof) - 1
    q = np.linspace(0.0, 1.0, M)
    rho = np.interp(q, np.linspace(0.0, 1.0, N + 1), prof)
    sh = np.where(q < r, 1.0, np.interp(np.maximum(q - r, 0.0), q, rho))
    if phi_fn is None:
        return float(np.trapz(sh, q))
    w = phi_fn(q)
    return float(np.trapz(sh * w, q) / np.trapz(w, q))


def eps_redundancy_grid(prof, phi_fn=None, R=801):
    r = np.linspace(0.0, 1.0, R)
    E = np.array([eps_redundancy(prof, x, phi_fn) for x in r])
    return r, E


def q_at_level(prof, level):
    """inf{ q : rho(q) <= level } on the piecewise-linear profile."""
    N = len(prof) - 1
    q = np.linspace(0.0, 1.0, N + 1)
    idx = np.nonzero(prof <= level + 1e-12)[0]
    if len(idx) == 0:
        return 1.0
    i = int(idx[0])
    if i == 0:
        return 0.0
    p0, p1 = prof[i - 1], prof[i]
    if p0 <= level:
        return float(q[i - 1])
    if p0 == p1:
        return float(q[i - 1])
    t = (p0 - level) / (p0 - p1)
    return float(q[i - 1] + t * (q[i] - q[i - 1]))


def rstar_quantile(prof, kappa):
    """P2 quantile rule, with the paper's convention p = c/v, kappa = 1 - p.

    Optimal set (see optimum_interval):
      0 < kappa < 1 :  [1 - q2, 1 - q1], q1 = inf{q: rho(q) <= kappa}
      kappa = 0     :  [0, 1 - q_0]      (price equals value: no purchase)
      kappa = 1     :  {1}               (free redundancy: buy the maximum)
      kappa < 0     :  {0}               (price above value)
      kappa > 1     :  {1}
    The returned scalar is the right end of the optimal interval (the
    quantile-rule value 1 - q_kappa) where that is defined.
    """
    lo, hi = optimum_interval(prof, kappa)
    return float(hi)


def _crossing_down(prof, level, tol=1e-12):
    """inf{ q : rho(q) <= level } for the piecewise-linear profile."""
    N = len(prof) - 1
    q = np.linspace(0.0, 1.0, N + 1)
    idx = np.nonzero(prof <= level + tol)[0]
    if len(idx) == 0:
        return 1.0
    i = int(idx[0])
    if i == 0:
        return 0.0
    p0, p1 = prof[i - 1], prof[i]
    if p0 <= level + tol:
        return float(q[i - 1])
    if p0 == p1:
        return float(q[i - 1])
    t = (p0 - level) / (p0 - p1)
    return float(q[i - 1] + t * (q[i] - q[i - 1]))


def _crossing_up(prof, level, tol=1e-12):
    """sup{ q : rho(q) >= level } for the piecewise-linear profile."""
    N = len(prof) - 1
    q = np.linspace(0.0, 1.0, N + 1)
    idx = np.nonzero(prof >= level - tol)[0]
    if len(idx) == 0:
        return 0.0
    i = int(idx[-1])
    if i == N:
        return 1.0
    p0, p1 = prof[i], prof[i + 1]
    if p0 == p1:
        return float(q[i])
    t = (p0 - level) / (p0 - p1)
    return float(q[i] + t * (q[i + 1] - q[i]))


def optimum_interval(prof, kappa):
    """Set of maximisers of v eps(r) - c r, p = c/v, kappa = 1 - p.

    With q1 = inf{q: rho(q) <= kappa} and q2 = sup{q: rho(q) >= kappa}, the
    optimal stand-by fraction set is [1-q2, 1-q1]; it is a single point when
    the profile crosses the level without a plateau, and the interval is the
    mirror image of the plateau at level kappa.
    """
    if kappa < 0.0:
        return (0.0, 0.0)
    if kappa >= 1.0:
        return (1.0, 1.0)
    q1 = _crossing_down(prof, kappa)
    q2 = _crossing_up(prof, kappa)
    if q2 < q1:
        q2 = q1
    return (1.0 - q2, 1.0 - q1)


def _profile_greedy_variant(G, tie, phi=phi_gcc):
    """One feasible greedy removal protocol.

    tie = 'label'        : first minimum in node-label order
    tie = 'degree'       : minimum damage, ties broken by higher degree
    tie = 'betweenness'  : candidates scanned in betweenness order, first minimum
    """
    N = G.number_of_nodes()
    H = G.copy()
    prof = np.zeros(N + 1)
    prof[0] = 1.0
    phi0 = phi(G)
    for k in range(1, N + 1):
        if H.number_of_nodes() == 0:
            prof[k:] = prof[k - 1]
            break
        cand = sorted(H.nodes())
        if tie == 'betweenness':
            bc = nx.betweenness_centrality(H)
            cand = sorted(cand, key=lambda v: (-bc[v], v))
        best_v, best = None, None
        for v in cand:
            H.remove_node(v)
            ev = phi(H)
            H.add_node(v)
            for u in list(G.neighbors(v)):
                if u in H:
                    H.add_edge(v, u)
            key = ev if tie != 'degree' else (ev, -G.degree(v), v)
            if best is None or (key < best if tie == 'degree' else ev < best):
                best, best_v = key, v
        H.remove_node(best_v)
        prof[k] = phi(H) / phi0
    return prof


def profile_envelope_variants(G, phi=phi_gcc):
    """Feasible greedy protocols and their pointwise envelope (worst case we can
    construct pointwise).  Every member is a real removal sequence, so the
    envelope is still a valid upper bound on the exact worst-case profile."""
    var = {
        'greedy_label': _profile_greedy_variant(G, 'label', phi=phi),
        'greedy_degree': _profile_greedy_variant(G, 'degree', phi=phi),
        'greedy_betweenness': _profile_greedy_variant(G, 'betweenness', phi=phi),
    }
    var['envelope_best_of_variants'] = np.minimum.reduce(list(var.values()))
    return var


def profile_best2(G, phi=phi_gcc):
    """Backward-compatible alias: two-variant envelope (label / betweenness)."""
    v = profile_envelope_variants(G, phi=phi)
    return np.minimum(v['greedy_label'], v['greedy_betweenness'])


def rstar_saturation(prof, delta, R=2001, phi_fn=None):
    """Saturation rule: smallest r with eps_phi(R_r rho) >= eps(1) - delta."""
    r = np.linspace(0.0, 1.0, R)
    E = np.array([eps_redundancy(prof, x, phi_fn) for x in r])
    target = E[-1] - delta
    idx = np.nonzero(E >= target)[0]
    return float(r[idx[0]]) if len(idx) else 1.0


def implied_kappa(prof, r):
    """kappa_imp = rho(1-r): the cost ratio at which r is exactly optimal."""
    return float(rho_at(prof, 1.0 - r))


# ----------------------------------------------------------------------------
# exact profile for small graphs (enumeration with early exit)
# ----------------------------------------------------------------------------
def _gcc_bitmask(adjbits, alive, comp_cache=None):
    """Largest connected component size of the subgraph induced by bitmask
    'alive'; adjbits[i] is the integer neighbour mask of node i."""
    best = 0
    rem = alive
    while rem:
        start = rem & -rem
        comp = start
        frontier = start
        rem ^= start
        while frontier:
            nb = 0
            f = frontier
            while f:
                b = f & -f
                f ^= b
                nb |= adjbits[b.bit_length() - 1]
            frontier = nb & rem
            rem ^= frontier
            comp |= frontier
        c = comp.bit_count()
        if c > best:
            best = c
            if best == alive.bit_count():
                break
    return best


def exact_profile(G, kmax=None, combo_cap=3_000_000):
    """Exact worst-case profile min_{|S|=k} GCC(G-S)/GCC(G) for small N.

    Bitmask enumeration of removal sets; a k-level is stopped as soon as GCC=1
    is attained (unbeatable for k<N).  NaN + status returned if C(N,k) exceeds
    the enumeration cap.
    """
    import itertools
    N = G.number_of_nodes()
    if N > 26:
        raise ValueError('exact_profile is for N <= 26')
    nodes = sorted(G.nodes())
    idx = {v: i for i, v in enumerate(nodes)}
    adjbits = [0] * N
    for v in nodes:
        m = 0
        for u in G.neighbors(v):
            m |= 1 << idx[u]
        adjbits[idx[v]] = m
    full = (1 << N) - 1
    bits = [1 << i for i in range(N)]
    phi0 = phi_gcc(G)
    prof = np.zeros(N + 1)
    prof[0] = 1.0
    if kmax is None:
        kmax = N
    for k in range(1, kmax + 1):
        nck = math.comb(N, k)
        if nck > combo_cap:
            prof[k:] = np.nan
            return prof, 'capped@C(%d,%d)=%d' % (N, k, nck)
        best = None
        for S in itertools.combinations(range(N), k):
            mask = full
            for i in S:
                mask ^= bits[i]
            val = _gcc_bitmask(adjbits, mask) / phi0
            if best is None or val < best:
                best = val
                if best <= 1.0 / phi0 + 1e-15:
                    break
        prof[k] = best
    return prof, 'exact'


# ----------------------------------------------------------------------------
# statistics helpers
# ----------------------------------------------------------------------------
def spearman(x, y):
    from scipy.stats import spearmanr
    r, p = spearmanr(np.asarray(x, float), np.asarray(y, float))
    return float(r), float(p)


def cluster_bootstrap_ci(values, n_boot=10000, seed=SEED, alpha=0.05):
    """Percentile bootstrap CI of the mean over i.i.d. cluster means."""
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(v.mean()), float(lo), float(hi)


# ----------------------------------------------------------------------------
# io helpers
# ----------------------------------------------------------------------------
def write_csv(path, header, rows):
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    return path


def write_json(path, obj):
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1)
    return path


def run_meta(script, t0, extra=None):
    import platform
    meta = {
        'script': os.path.basename(script),
        'python': platform.python_version(),
        'numpy': np.__version__,
        'networkx': nx.__version__,
        'packages': 'RESS-v3 experiment pipeline',
        'runtime_s': round(time.time() - t0, 2),
        'epoch': RESEARCH_EPOCH.isoformat(),
        'tle_dir': TLE_DIR,
        'seed_global': SEED,
    }
    if extra:
        meta.update(extra)
    return meta
