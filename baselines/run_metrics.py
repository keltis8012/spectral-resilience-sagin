# -*- coding: utf-8 -*-
"""run_metrics.py -- baseline metric matrix on 19 constellations + 9 synthetic graphs.

Reads  ../outputs/baselines/graphs_<regime>.json
Writes ../outputs/baselines/metric_matrix_<regime>.csv
       ../outputs/baselines/profiles_<regime>.npz

regime = orig (pipeline primary protocol) | calib (GCC>=0.99 sensitivity regime)

Every row is one graph; every metric column is oriented "larger = more resilient".
The T5 scale identity eps - R_profile = 1/(2N) is verified on every row.

Run:  python run_metrics.py --regime orig
"""
import csv
import json
import os
import sys
import time

import numpy as np
import networkx as nx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_lib as BL

sys.stdout.reconfigure(encoding='utf-8')
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(os.path.join(HERE, '..', 'outputs', 'baselines'))

METRIC_COLS = ['eps', 'R_profile', 'R_attack', 'H_deg', 'E_glob', 'VI_norm',
               'natconn', 'lambda2', 'zhou', 'guo', 'xiao', 'gao']


def load_graph(rec):
    G = nx.Graph()
    G.add_nodes_from(range(rec['n']))
    G.add_edges_from((int(u), int(v)) for u, v in rec['edges'])
    return G


def main():
    regime = 'orig'
    if '--regime' in sys.argv:
        regime = sys.argv[sys.argv.index('--regime') + 1]
    path = os.path.join(OUT, 'graphs_%s.json' % regime)
    with open(path, encoding='utf-8') as fh:
        payload = json.load(fh)
    graphs = payload['graphs']
    print('regime', regime, '| provenance:', payload.get('provenance'))

    rows, profs = [], {}
    t_all = time.time()
    for name, rec in graphs.items():
        t0 = time.time()
        G = load_graph(rec)
        prof, order, g0, conn = BL.greedy_profile(G)
        met = BL.all_metrics(G, prof=prof, order=order)
        met['ncomp'] = nx.number_connected_components(G)
        met['gcc_frac'] = g0 / max(G.number_of_nodes(), 1)
        met['runtime_s'] = round(time.time() - t0, 3)
        ident = met['eps'] - met['R_profile'] - 1.0 / (2 * met['N'])
        met['t5_residual'] = ident
        met['name'] = name
        met['kind'] = rec['kind']
        rows.append(met)
        profs[name] = prof
        print('%-12s N=%3d E=%4d gcc0=%3d %s  eps=%.4f R=%.4f H=%.4f E=%.4f '
              'Z=%.4f G=%.4f X=%.4f  t=%.1fs'
              % (name, met['N'], met['E'], g0, 'C' if conn else '-',
                 met['eps'], met['R_profile'], met['H_deg'], met['E_glob'],
                 met['zhou'], met['guo'], met['xiao'], met['runtime_s']))
    print('total %.1f s' % (time.time() - t_all))

    os.makedirs(OUT, exist_ok=True)
    csv_path = os.path.join(OUT, 'metric_matrix_%s.csv' % regime)
    cols = (['name', 'kind', 'N', 'E', 'gcc0', 'gcc_frac', 'ncomp', 'connected',
             'runtime_s', 't5_residual'] + METRIC_COLS)
    with open(csv_path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow(r)
    npz_path = os.path.join(OUT, 'profiles_%s.npz' % regime)
    np.savez_compressed(npz_path, **profs)
    max_res = max(abs(r['t5_residual']) for r in rows)
    print('max |eps - R_profile - 1/(2N)| = %.2e' % max_res)
    print('wrote', csv_path)
    print('wrote', npz_path)
    if max_res > 1e-12:
        print('WARNING: T5 identity residual above 1e-12')
        sys.exit(1)


if __name__ == '__main__':
    main()
