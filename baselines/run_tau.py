# -*- coding: utf-8 -*-
"""run_tau.py -- Kendall tau matrix, ranking reversals, rank table (section 7.3).

Reads  ../outputs/baselines/metric_matrix_<regime>.csv
Writes ../outputs/baselines/tau_matrix_<regime>.csv
       ../outputs/baselines/tau_summary_<regime>.json
       ../outputs/baselines/reversals_<regime>.csv
       ../outputs/baselines/rank_table_<regime>.csv

Statistics
  - Kendall tau-b over the full sample (28 graphs = 19 real + 9 synthetic),
    and separately over the 19 real constellations and the 9 synthetic graphs.
    tau-b is used because several metrics tie exactly (e.g. lambda_2 = 0).
  - reversal = a pair (i,j) with sign(x_i-x_j) != sign(eps_i-eps_j), eps = ours.
  - For the Schneider row we additionally test the exact explanation of every
    reversal by the scale identity eps - R = 1/(2N) (Theorems 5): a reversal is
    'shift-explained' iff |eps_i - eps_j| < |1/(2N_i) - 1/(2N_j)|.

Run:  python run_tau.py --regime orig
"""
import csv
import itertools
import json
import os
import sys

import numpy as np
from scipy.stats import kendalltau

sys.stdout.reconfigure(encoding='utf-8')
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(os.path.join(HERE, '..', 'outputs', 'baselines'))

METRICS = ['eps', 'R_profile', 'R_attack', 'H_deg', 'E_glob', 'VI_norm',
           'natconn', 'lambda2', 'zhou', 'guo', 'xiao', 'gao']
LABEL = {
    'eps': 'eps (ours, phi=1)', 'R_profile': 'Schneider R (profile)',
    'R_attack': 'Schneider R (adaptive-degree attack)',
    'H_deg': 'degree entropy', 'E_glob': 'global efficiency',
    'VI_norm': 'vertex integrity (norm.)', 'natconn': 'natural connectivity',
    'lambda2': 'algebraic connectivity', 'zhou': 'Zhou 2025 (proxy)',
    'guo': 'Guo 2025 (proxy)', 'xiao': 'Xiao 2025 (proxy)',
    'gao': 'Gao 2018 structure entropy (aux)',
}


def load(regime):
    path = os.path.join(OUT, 'metric_matrix_%s.csv' % regime)
    with open(path, encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in METRICS + ['N']:
            r[k] = float(r[k])
    return rows


def tau(x, y):
    if len(x) < 3 or np.all(np.asarray(x) == x[0]) or np.all(np.asarray(y) == y[0]):
        return float('nan')
    return float(kendalltau(x, y, variant='b').statistic)


def main():
    regime = 'orig'
    if '--regime' in sys.argv:
        regime = sys.argv[sys.argv.index('--regime') + 1]
    rows = load(regime)
    groups = {
        'all28': rows,
        'real19': [r for r in rows if r['kind'] == 'real'],
        'synth9': [r for r in rows if r['kind'] == 'synth'],
    }
    summary = {}
    # ---- tau matrix on the full sample
    mat = []
    for a in METRICS:
        line = []
        for b in METRICS:
            line.append('%+.4f' % tau([r[a] for r in rows], [r[b] for r in rows]))
        mat.append(line)
    with open(os.path.join(OUT, 'tau_matrix_%s.csv' % regime), 'w',
              newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['metric'] + METRICS)
        for a, line in zip(METRICS, mat):
            w.writerow([a] + line)
    print('Kendall tau-b vs eps (all 28 graphs):')
    for m in METRICS[1:]:
        t = tau([r['eps'] for r in rows], [r[m] for r in rows])
        print('  %-42s %+0.4f' % (LABEL[m], t))

    # ---- per-group tau vs eps
    for gname, g in groups.items():
        if len(g) < 3:
            continue
        summary[gname] = dict(n=len(g), tau_vs_eps={})
        for m in METRICS[1:]:
            summary[gname]['tau_vs_eps'][m] = round(
                tau([r['eps'] for r in g], [r[m] for r in g]), 6)
        summary[gname]['tau_vs_eps']['R_profile'] = round(
            tau([r['eps'] for r in g], [r['R_profile'] for r in g]), 6)

    print('\nKendall tau-b vs eps by sample:')
    print('  %-42s %8s %8s %8s' % ('metric', 'all28', 'real19', 'synth9'))
    for m in METRICS[1:]:
        vals = []
        for gname in ('all28', 'real19', 'synth9'):
            g = groups[gname]
            vals.append(tau([r['eps'] for r in g], [r[m] for r in g]))
        print('  %-42s %+8.4f %+8.4f %+8.4f' % (LABEL[m], *vals))

    # ---- reversal detail vs eps
    detail = []
    for gname, g in groups.items():
        for i, j in itertools.combinations(range(len(g)), 2):
            si = np.sign(g[i]['eps'] - g[j]['eps'])
            if si == 0:
                continue
            for m in METRICS[1:]:
                sj = np.sign(g[i][m] - g[j][m])
                if sj == 0 or si == sj:
                    continue
                shift = abs(1.0 / (2 * g[i]['N']) - 1.0 / (2 * g[j]['N']))
                gap = abs(g[i]['eps'] - g[j]['eps'])
                detail.append(dict(
                    group=gname, metric=m, a=g[i]['name'], b=g[j]['name'],
                    Na=g[i]['N'], Nb=g[j]['N'],
                    eps_a=g[i]['eps'], eps_b=g[j]['eps'],
                    x_a=g[i][m], x_b=g[j][m],
                    gap=gap, shift=shift,
                    shift_explained=int((m == 'R_profile') and (gap < shift))))
    with open(os.path.join(OUT, 'reversals_%s.csv' % regime), 'w',
              newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(detail[0].keys()))
        w.writeheader()
        for d in detail:
            w.writerow(d)
    print('\nreversals vs eps, by metric (all 28 graphs):')
    for m in METRICS[1:]:
        sub = [d for d in detail if d['group'] == 'all28' and d['metric'] == m]
        n_pairs = len(rows) * (len(rows) - 1) // 2
        print('  %-42s %3d / %3d' % (LABEL[m], len(sub), n_pairs))
    rp = [d for d in detail if d['group'] == 'all28' and d['metric'] == 'R_profile']
    if rp:
        expl = sum(d['shift_explained'] for d in rp)
        print('  Schneider-R reversals explained by the 1/(2N) shift: %d / %d'
              % (expl, len(rp)))
        summary['R_shift_explained'] = '%d/%d' % (expl, len(rp))

    # same check restricted to the 19 real graphs
    rr = [d for d in detail if d['group'] == 'real19' and d['metric'] == 'R_profile']
    if rr:
        expl = sum(d['shift_explained'] for d in rr)
        nreal = len([r for r in rows if r['kind'] == 'real'])
        n_pairs_real = nreal * (nreal - 1) // 2
        print('  19 real constellations: R reversals %d / %d pairs, shift-explained %d'
              % (len(rr), n_pairs_real, expl))
        summary['real19_R_reversals'] = len(rr)
        summary['real19_R_shift_explained'] = expl

    # ---- rank table (for Figure F6b: star vs cliques under each metric)
    names = [r['name'] for r in rows]
    rank = {}
    for m in METRICS:
        vals = np.array([r[m] for r in rows], dtype=float)
        order = np.argsort(-vals)
        rk = np.empty(len(vals), dtype=int)
        rk[order] = np.arange(1, len(vals) + 1)
        rank[m] = rk
    with open(os.path.join(OUT, 'rank_table_%s.csv' % regime), 'w',
              newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['graph', 'kind', 'N'] + METRICS)
        for idx, r in enumerate(rows):
            w.writerow([r['name'], r['kind'], int(r['N'])] +
                       [int(rank[m][idx]) for m in METRICS])

    with open(os.path.join(OUT, 'tau_summary_%s.json' % regime), 'w',
              encoding='utf-8') as fh:
        json.dump(summary, fh, indent=1)
    print('\nwrote tau matrix / reversals / rank table / summary for regime', regime)


if __name__ == '__main__':
    main()
