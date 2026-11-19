# -*- coding: utf-8 -*-
"""run_witness.py -- deterministic failure witness + augmentation-monotonicity scan.

(A) Deterministic failure witness (section 7.3, Theorem-1 determinism argument).
    Find four successive SINGLE-EDGE augmentations G_0 -> G_1 -> G_2 -> G_3 -> G_4
    such that the failure profile is pointwise IDENTICAL at every step
    (max|delta rho| <= 1e-12).  Any admissible score is a function of the profile,
    hence must be exactly constant along the chain; the changes of the candidate
    scores on that chain are therefore a deterministic certificate that they are
    not functions of the profile (no sampling involved).

(B) Augmentation-monotonicity scan (necessary condition implied by A1).
    Adding edges weakly increases the profile pointwise, so an A1-monotone score
    may not decrease when a single edge is added.  We test that on a deterministic
    sample of non-edges per graph and count decreases.

Reads  ../outputs/baselines/graphs_calib.json
Writes ../outputs/baselines/witness_augmentations.csv
       ../outputs/baselines/augmentation_monotonicity.csv
       ../outputs/baselines/witness_summary.json

Run:  python run_witness.py [--regime calib]
"""
import itertools
import json
import os
import sys

import numpy as np
import networkx as nx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_lib as BL

sys.stdout.reconfigure(encoding='utf-8')
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(os.path.join(HERE, '..', 'outputs', 'baselines'))
TOL = 1e-12


def load_graph(rec):
    G = nx.Graph()
    G.add_nodes_from(range(rec['n']))
    G.add_edges_from((int(u), int(v)) for u, v in rec['edges'])
    return G


def profile_unchanged(G, prof, u, v):
    G2 = G.copy()
    G2.add_edge(u, v)
    p2, order2, g0, conn = BL.greedy_profile(G2)
    n = min(len(prof), len(p2))
    d = float(np.max(np.abs(p2[:n] - prof[:n]))) if n else 0.0
    return d, G2, p2, order2


def find_witness(graphs):
    """Search the synthetic family for 4 successive profile-preserving edges."""
    best = None
    for name, rec in graphs.items():
        if rec['kind'] != 'synth':
            continue
        G0 = load_graph(rec)
        n = G0.number_of_nodes()
        prof, order, g0, conn = BL.greedy_profile(G0)
        chain = []
        G = G0.copy()
        prof_cur = prof
        for step in range(4):
            found = None
            for u, v in itertools.combinations(range(n), 2):
                if G.has_edge(u, v):
                    continue
                d, G2, p2, o2 = profile_unchanged(G, prof_cur, u, v)
                if d <= TOL:
                    found = (u, v, G2, p2, o2)
                    break
            if found is None:
                break
            u, v, G, prof_cur, order = found
            chain.append((u, v))
        if len(chain) == 4 and (best is None or n < best[1]):
            best = (name, n, chain)
    return best


def metrics_of(G):
    m = dict(H_deg=BL.degree_entropy(G), E_glob=BL.global_efficiency(G),
             natconn=BL.natural_connectivity(G),
             lambda2=BL.algebraic_connectivity(G),
             R_attack=BL.schneider_R_attack(G))
    return m


def main():
    regime = 'calib'
    if '--regime' in sys.argv:
        regime = sys.argv[sys.argv.index('--regime') + 1]
    with open(os.path.join(OUT, 'graphs_%s.json' % regime), encoding='utf-8') as fh:
        graphs = json.load(fh)['graphs']

    # ---------------- (A) deterministic witness ----------------
    wit = find_witness(graphs)
    rows = []
    if wit is None:
        print('no 4-step profile-preserving chain found in the synthetic family')
    else:
        name, n, chain = wit
        G = load_graph(graphs[name])
        prof0, order0, g0, conn = BL.greedy_profile(G)
        m0 = metrics_of(G)
        base = dict(eps=BL.eps_trapezoid(prof0), R_profile=BL.schneider_R_profile(prof0),
                    VI_norm=BL.vertex_integrity_normalized(prof0))
        print('witness on %s (N=%d): chain %s' % (name, n, chain))
        prev_eps = None
        for step, (u, v) in enumerate(chain, 1):
            G.add_edge(u, v)
            prof, order, gcc0, conn = BL.greedy_profile(G)
            d = float(np.max(np.abs(prof - prof0)))
            mm = metrics_of(G)
            eps = BL.eps_trapezoid(prof)
            row = dict(graph=name, step=step, edge='(%d,%d)' % (u, v),
                       max_abs_drho=d, eps=eps, d_eps=eps - base['eps'],
                       R_profile=BL.schneider_R_profile(prof),
                       VI_norm=BL.vertex_integrity_normalized(prof))
            for k in ('H_deg', 'E_glob', 'natconn', 'lambda2', 'R_attack'):
                row[k] = mm[k]
                row['d_' + k] = mm[k] - m0[k]
            rows.append(row)
            print('  step %d: +(%d,%d)  max|drho|=%.1e  dH=%+.4f dE=%+.4f '
                  'dNatC=%+.4f dLam2=%+.4f'
                  % (step, u, v, d, row['d_H_deg'], row['d_E_glob'],
                     row['d_natconn'], row['d_lambda2']))
        import csv
        with open(os.path.join(OUT, 'witness_augmentations.csv'), 'w',
                  newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            for r in rows:
                w.writerow(r)

    # ---------------- (B) augmentation-monotonicity scan ----------------
    rng = np.random.default_rng(11)
    scan = []
    metrics = ('H_deg', 'E_glob', 'natconn', 'lambda2', 'R_attack')
    for name, rec in graphs.items():
        G = load_graph(rec)
        n = G.number_of_nodes()
        nonedges = [(u, v) for u, v in itertools.combinations(range(n), 2)
                    if not G.has_edge(u, v)]
        if len(nonedges) > 60:
            idx = np.sort(rng.choice(len(nonedges), size=60, replace=False))
            nonedges = [nonedges[i] for i in idx]
        if not nonedges:
            continue
        m0 = metrics_of(G)
        cnt = {k: 0 for k in metrics}
        worst = {k: 0.0 for k in metrics}
        for (u, v) in nonedges:
            G2 = G.copy()
            G2.add_edge(u, v)
            m1 = metrics_of(G2)
            for k in metrics:
                drop = m0[k] - m1[k]
                if drop > 1e-12:
                    cnt[k] += 1
                    worst[k] = max(worst[k], drop)
        scan.append(dict(graph=name, kind=rec['kind'], n_cand=len(nonedges),
                         **{k: cnt[k] for k in metrics},
                         **{'maxdrop_' + k: worst[k] for k in metrics}))
        print('%-12s cand=%2d  decr: ' % (name, len(nonedges)) +
              ' '.join('%s=%d' % (k, cnt[k]) for k in metrics))
    import csv
    with open(os.path.join(OUT, 'augmentation_monotonicity.csv'), 'w',
              newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(scan[0].keys()))
        w.writeheader()
        for r in scan:
            w.writerow(r)
    tot = {k: sum(r[k] for r in scan) for k in metrics}
    ncand = sum(r['n_cand'] for r in scan)
    print('\naugmentation-monotonicity violations (all graphs):')
    for k in metrics:
        print('  %-10s %3d / %3d single-edge additions decrease the score (max drop %.4f)'
              % (k, tot[k], ncand, max(r['maxdrop_' + k] for r in scan)))
    with open(os.path.join(OUT, 'witness_summary.json'), 'w', encoding='utf-8') as fh:
        json.dump(dict(regime=regime, witness=wit[0] if wit else None,
                       witness_chain=wit[2] if wit else None,
                       n_cand=ncand, decreases=tot), fh, indent=1)
    print('wrote witness CSV/JSON')


if __name__ == '__main__':
    main()
