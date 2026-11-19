# -*- coding: utf-8 -*-
"""run_epochs.py -- 96 orbital epochs: temporal span of every score vs invariance
of the profile classification (section 7.3(d), Figure F7 input).

Setup (identical graph protocol as build_graphs.py, only the epoch varies):
  constellation : Iridium, first 24 records and all 80 records
  epoch grid    : 2026-08-10 06:00 UTC + k * (T/96), k = 0..95,
                  T = orbital period from the TLE mean motion (rev/day)
  link threshold: 4200 km for both (the pipeline's ORIG Iridium value)
  performance   : Phi = GCC, profile = greedy worst-case removal

Reported
  (i)  temporal span of each score: (max - min)/mean * 100 across the 96 epochs;
  (ii) classification invariance: for the four admissible spectra of the theory
       (non-increasing phi) the redundancy curve must be concave, and for the
       three inadmissible (increasing) spectra it must be non-concave; we count
       the epochs at which this holds for all seven spectra at once.

Writes ../outputs/baselines/temporal_96epochs.csv
       ../outputs/baselines/temporal_span.csv
       ../outputs/baselines/temporal_classification.csv
       ../outputs/baselines/temporal_summary.json

Run:  python run_epochs.py
"""
import csv
import json
import os
import sys
from datetime import datetime, timedelta

import numpy as np
import networkx as nx
from sgp4.api import Satrec
from sgp4.conveniences import jday

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_lib as BL
from build_graphs import load_tles, TLE_DIR

sys.stdout.reconfigure(encoding='utf-8')
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(os.path.join(HERE, '..', 'outputs', 'baselines'))
T0 = datetime(2026, 8, 10, 6, 0, 0)
K = 96
THR = 4200.0


def build_at(sats, t, thr):
    jd, fr = jday(t.year, t.month, t.day, t.hour, t.minute, t.second)
    pos = []
    for _, l1, l2 in sats:
        e, r, _ = Satrec.twoline2rv(l1, l2).sgp4(jd, fr)
        pos.append(np.array(r) if e == 0 else None)
    G = nx.Graph()
    G.add_nodes_from(range(len(sats)))
    for i in range(len(sats)):
        if pos[i] is None:
            continue
        for j in range(i + 1, len(sats)):
            if pos[j] is not None and float(np.linalg.norm(pos[i] - pos[j])) < thr:
                G.add_edge(i, j)
    for i in range(len(sats)):
        if pos[i] is None:
            G.remove_node(i)
    return G


SPECTRA = {
    'decr_linear': lambda q: 2 * (1 - q),
    'decr_uniform': lambda q: np.ones_like(q),
    'decr_convex': lambda q: 3 * (1 - q) ** 2,
    'decr_concave': lambda q: 1.5 * np.sqrt(1 - q),
    'incr_linear': lambda q: 2 * q,
    'incr_convex': lambda q: 3 * q ** 2,
    'incr_exp': lambda q: np.exp(3 * q),
}
ADM = ['decr_linear', 'decr_uniform', 'decr_convex', 'decr_concave']
INC = ['incr_linear', 'incr_convex', 'incr_exp']
RGRID = (0.0, 0.1, 0.2, 0.3, 0.4)


def redundancy_curve(prof, phi, r_grid=RGRID, M=300):
    n = len(prof) - 1
    q = np.linspace(0, 1, M)
    rho = np.interp(q, np.linspace(0, 1, n + 1), prof)
    w = np.asarray(phi(q), dtype=float)
    vals = []
    for r in r_grid:
        sh = int(r * M)
        s = np.roll(rho, sh)
        s[:sh] = 1.0
        vals.append(float(BL._TRAPZ(s * w, q) / BL._TRAPZ(w, q)))
    return np.array(vals)


def classify(vals, tol=1e-9):
    if len(vals) < 3:
        return 'short'
    g = np.diff(vals)
    concave = all(g[i] >= g[i + 1] - tol for i in range(len(g) - 1))
    convex = all(g[i] <= g[i + 1] + tol for i in range(len(g) - 1))
    if concave and not convex:
        return 'concave'
    if convex and not concave:
        return 'convex'
    if concave and convex:
        return 'linear'
    return 'non-monotone'


def period_minutes(sats):
    n = float(sats[0][2][52:63])
    return 1440.0 / n


def run_set(tag, limit, rows, cls_rows):
    sats = load_tles(os.path.join(TLE_DIR, 'iridium.tle'), limit=limit)
    per = period_minutes(sats)
    print('\n%s: %d satellites, period %.2f min, %d epochs, link %.0f km'
          % (tag, len(sats), per, K, THR))
    ts = [T0 + timedelta(minutes=per * k / K) for k in range(K)]
    for k, t in enumerate(ts):
        G = build_at(sats, t, THR)
        prof, order, g0, conn = BL.greedy_profile(G)
        met = BL.all_metrics(G, prof=prof, order=order, include_gao=False)
        met.update(set=tag, epoch=k, minute=round(per * k / K, 2),
                   N=G.number_of_nodes(), E=G.number_of_edges(),
                   ncomp=nx.number_connected_components(G),
                   gcc_frac=g0 / max(G.number_of_nodes(), 1))
        rows.append(met)
        cl = {s: classify(redundancy_curve(prof, SPECTRA[s])) for s in SPECTRA}
        cls_rows.append(dict(set=tag, epoch=k, **cl))
        if k % 16 == 0:
            print('  epoch %2d  N=%d E=%d  eps=%.4f  E_glob=%.4f' %
                  (k, met['N'], met['E'], met['eps'], met['E_glob']))
    return per


def main():
    rows, cls_rows = [], []
    per = {}
    per['iridium24'] = run_set('iridium24', 24, rows, cls_rows)
    per['iridium80'] = run_set('iridium80', 80, rows, cls_rows)

    metrics = ['eps', 'R_profile', 'R_attack', 'H_deg', 'E_glob', 'VI_norm',
               'natconn', 'lambda2', 'zhou', 'guo', 'xiao']
    span = []
    for s in ('iridium24', 'iridium80'):
        sub = [r for r in rows if r['set'] == s]
        for m in metrics:
            v = np.array([r[m] for r in sub], dtype=float)
            span.append(dict(set=s, metric=m, mean=float(v.mean()),
                             min=float(v.min()), max=float(v.max()),
                             span_pct=float((v.max() - v.min()) / v.mean() * 100.0),
                             cv_pct=float(v.std(ddof=1) / v.mean() * 100.0)))
            print('%-10s %-10s mean=%.4f  span=%5.1f%%  cv=%5.1f%%'
                  % (s, m, v.mean(), span[-1]['span_pct'], span[-1]['cv_pct']))

    # classification invariance
    cls_sum = {}
    for s in ('iridium24', 'iridium80'):
        sub = [r for r in cls_rows if r['set'] == s]
        n_adm_ok = sum(1 for r in sub if all(r[a] in ('concave', 'linear') for a in ADM))
        n_inc_ok = sum(1 for r in sub if all(r[i] != 'concave' for i in INC))
        both = sum(1 for r in sub
                   if all(r[a] in ('concave', 'linear') for a in ADM)
                   and all(r[i] != 'concave' for i in INC))
        cls_sum[s] = dict(epochs=len(sub), admissible_all_concave=n_adm_ok,
                          inadmissible_all_nonconcave=n_inc_ok, both=both)
        print('%s classification: admissible concave %d/%d, inadmissible '
              'non-concave %d/%d, both %d/%d'
              % (s, n_adm_ok, len(sub), n_inc_ok, len(sub), both, len(sub)))

    os.makedirs(OUT, exist_ok=True)
    cols = ['set', 'epoch', 'minute', 'N', 'E', 'ncomp', 'gcc_frac',
            'eps', 'R_profile', 'R_attack', 'H_deg', 'E_glob', 'VI_norm',
            'natconn', 'lambda2', 'zhou', 'guo', 'xiao']
    with open(os.path.join(OUT, 'temporal_96epochs.csv'), 'w', newline='',
              encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow(r)
    with open(os.path.join(OUT, 'temporal_span.csv'), 'w', newline='',
              encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(span[0].keys()))
        w.writeheader()
        for r in span:
            w.writerow(r)
    with open(os.path.join(OUT, 'temporal_classification.csv'), 'w', newline='',
              encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(cls_rows[0].keys()))
        w.writeheader()
        for r in cls_rows:
            w.writerow(r)
    with open(os.path.join(OUT, 'temporal_summary.json'), 'w', encoding='utf-8') as fh:
        json.dump(dict(period_min=per, link_km=THR, epochs=K,
                       classification=cls_sum), fh, indent=1)
    print('\nwrote temporal CSVs')


if __name__ == '__main__':
    main()
