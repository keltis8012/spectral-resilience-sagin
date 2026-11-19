# -*- coding: utf-8 -*-
"""build_graphs.py -- 19 real constellations + 9 synthetic graphs for section 7.3
=============================================================================
Protocol (fixed by 00_plan/MASTER_PLAN.md E1 and the experiment pipeline config):
  TLE source : <repo>/datasets/hf_tle/<name>.tle      (byte-identical to
               paper/github_release/spectral-resilience-sagin/tle/, MD5-checked)
  epoch      : 2026-08-10 06:00:00 UTC, SGP4 propagation
  link rule  : (i,j) adjacent iff ||r_i - r_j|| < link_km(name)   [strict <]
  link_km    : ORIG per-constellation values of the pipeline
               (criterion_protocol.py: ORIG dict)
  sampling   : starlink first 150 records; oneweb/kuiper/hulianwang/qianfan first
               120; every other constellation in full.  Records are taken in TLE
               file order (the pipeline's rule), so the graph is deterministic.
  performance: Phi = order of the largest connected component (GCC)

If the experiment pipeline has already materialised graphs under
02_experiments/outputs/core/ (a JSON with the same schema), that file is used
instead so that section 7.3 stays on the pipeline's objects.  Otherwise the graphs
are built here from TLE and written to 02_experiments/outputs/baselines/graphs.json.

Run:  python build_graphs.py
"""
import json
import os
import sys

import numpy as np
import networkx as nx
from sgp4.api import Satrec
from sgp4.conveniences import jday

sys.stdout.reconfigure(encoding='utf-8')

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(os.path.join(HERE, '..', 'outputs', 'baselines'))
CORE = os.path.abspath(os.path.join(HERE, '..', 'outputs', 'core'))
TLE_DIR = r'D:\Paper\Theory of Resilience Metrics for Heterogeneous Nodes\datasets\hf_tle'

EPOCH = (2026, 8, 10, 6, 0, 0)          # fixed research epoch (UTC)

# ORIG link thresholds (km), verbatim from the pipeline (criterion_protocol.py)
ORIG = {
    'starlink': 1500, 'oneweb': 2500, 'kuiper': 1500, 'hulianwang': 2000,
    'qianfan': 2000, 'iridium': 4200, 'globalstar': 4000, 'orbcomm': 2000,
    'beidou': 6000, 'galileo': 8000, 'glonass': 6000, 'gps': 7000,
    'ses': 5000, 'intelsat': 8000, 'eutelsat': 8000, 'planet': 3000,
    'spire': 3000, 'telesat': 2000, 'sbas': 10000,
}
# CALIB link thresholds (km) from criterion_protocol.py: smallest threshold at
# which a single mean-field calibration reaches GCC/N >= 0.99 (sensitivity regime).
CALIB = {
    'beidou': 20700, 'eutelsat': 48000, 'galileo': 22400, 'globalstar': 5800,
    'glonass': 19500, 'gps': 16800, 'hulianwang': 3200, 'intelsat': 44400,
    'iridium': 4200, 'kuiper': 2500, 'oneweb': 3625, 'orbcomm': 6900,
    'planet': 4200, 'qianfan': 2700, 'sbas': 39500, 'ses': 30500,
    'spire': 3900, 'starlink': 2800, 'telesat': 60000,
}

# name aliases used by the TLE file names
REAL = ['beidou', 'eutelsat', 'galileo', 'globalstar', 'glonass', 'gps',
        'hulianwang', 'intelsat', 'iridium', 'kuiper', 'oneweb', 'orbcomm',
        'planet', 'qianfan', 'sbas', 'ses', 'spire', 'starlink', 'telesat']

SAMPLE_LIMIT = {'starlink': 150, 'oneweb': 120, 'kuiper': 120,
                'hulianwang': 120, 'qianfan': 120}


def load_tles(path, limit=None):
    sats = []
    with open(path, encoding='utf-8', errors='ignore') as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    for i in range(0, len(lines) - 2, 3):
        name, l1, l2 = lines[i], lines[i + 1], lines[i + 2]
        if l1.startswith('1 ') and l2.startswith('2 '):
            sats.append((name, l1, l2))
            if limit and len(sats) >= limit:
                break
    return sats


def positions(sats):
    jd, fr = jday(*EPOCH)
    pos = []
    for _, l1, l2 in sats:
        try:
            e, r, _ = Satrec.twoline2rv(l1, l2).sgp4(jd, fr)
        except Exception:
            e, r = 1, None
        pos.append(np.array(r, dtype=float) if e == 0 and r is not None else None)
    return pos


def build_graph(sats, link_km):
    pos = positions(sats)
    valid = [i for i, p in enumerate(pos) if p is not None]
    n = len(valid)
    edges = []
    for a in range(n):
        pa = pos[valid[a]]
        for b in range(a + 1, n):
            if float(np.linalg.norm(pa - pos[valid[b]])) < link_km:
                edges.append([a, b])
    return n, edges


def synthetic_graphs():
    """The nine-graph synthetic family of the model-scale ordering test."""
    out = {}
    out['K20'] = nx.complete_graph(20)
    out['K40'] = nx.complete_graph(40)
    out['star40'] = nx.star_graph(39)
    out['cycle40'] = nx.cycle_graph(40)
    out['grid6x6'] = nx.convert_node_labels_to_integers(nx.grid_2d_graph(6, 6))
    out['BA40'] = nx.barabasi_albert_graph(40, 3, seed=7)
    out['ER40'] = nx.gnp_random_graph(40, 0.12, seed=7)
    out['path40'] = nx.path_graph(40)
    db = nx.Graph()
    db.add_nodes_from(range(40))
    db.add_edges_from((u, v) for u in range(15) for v in range(u + 1, 15))
    db.add_edges_from((u, v) for u in range(25, 40) for v in range(u + 1, 40))
    db.add_edges_from((u, u + 1) for u in range(14, 25))
    out['dumbbell'] = db
    return {k: (g.number_of_nodes(), [[int(u), int(v)] for u, v in g.edges()])
            for k, g in out.items()}


def thresholds(regime):
    return CALIB if regime == 'calib' else ORIG


def try_core():
    """Use pipeline graphs if already materialised (same schema)."""
    cands = [os.path.join(CORE, 'graphs.json'),
             os.path.join(CORE, 'graphs_19c.json')]
    for f in cands:
        if os.path.exists(f):
            with open(f, encoding='utf-8') as fh:
                d = json.load(fh)
            if isinstance(d, dict) and 'graphs' in d:
                print('using pipeline graphs from', f)
                return d['graphs']
    return None


def main():
    regime = 'orig'
    if '--regime' in sys.argv:
        regime = sys.argv[sys.argv.index('--regime') + 1]
    THR = thresholds(regime)
    os.makedirs(OUT, exist_ok=True)
    graphs = try_core() if regime == 'orig' else None
    provenance = 'pipeline:02_experiments/outputs/core'
    if graphs is None:
        provenance = ('built here from TLE (SGP4, epoch 2026-08-10 06:00 UTC), '
                      'regime=' + regime)
        graphs = {}
        for name in REAL:
            path = os.path.join(TLE_DIR, name + '.tle')
            sats = load_tles(path, limit=SAMPLE_LIMIT.get(name))
            n, edges = build_graph(sats, THR[name])
            G = nx.Graph()
            G.add_nodes_from(range(n))
            G.add_edges_from((u, v) for u, v in edges)
            graphs[name] = dict(n=n, edges=edges, link_km=THR[name],
                               n_tle=len(sats), connected=bool(nx.is_connected(G)),
                               gcc=max((len(c) for c in nx.connected_components(G)), default=0),
                               kind='real')
            print(f"{name:<12} n_tle={len(sats):>5} N={n:>4} E={len(edges):>5} "
                  f"link={THR[name]:>6} conn={graphs[name]['connected']}")
        graphs.update({k: dict(n=v[0], edges=v[1], link_km=None, n_tle=v[0],
                               connected=bool(nx.is_connected(
                                   nx.Graph([(u, vv) for u, vv in v[1]]))),
                               gcc=v[0], kind='synth')
                       for k, v in synthetic_graphs().items()})

    payload = dict(provenance=provenance, epoch_utc='2026-08-10T06:00:00Z',
                   regime=regime, graphs=graphs)
    path = os.path.join(OUT, 'graphs_%s.json' % regime)
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(payload, fh, indent=1)
    if regime == 'orig':
        with open(os.path.join(OUT, 'graphs.json'), 'w', encoding='utf-8') as fh:
            json.dump(payload, fh, indent=1)
    print('\nwrote', path, 'with', len(graphs), 'graphs')


if __name__ == '__main__':
    main()
