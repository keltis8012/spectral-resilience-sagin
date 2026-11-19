# -*- coding: utf-8 -*-
"""Regenerate the decision curves with fine quadrature and re-derive the
saturation quantities self-consistently.

The previous e7_decision_curves.csv used C.eps_uniform(C.redundancy_profile(...)),
i.e. trapezoid on the coarse N+1 profile grid; that is O(h^2) accurate in the
value but its finite difference is biased near profile kinks by up to ~0.04.
Here eps(r) is integrated on a fine grid (C.eps_redundancy, M = 8001), which is
the same integral to <1e-8 and is differentiable to ~1e-4.
kappa_imp is defined by kappa_imp = rho(1 - r_sat) = 1 - eps'(r_sat).
"""
import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import apps_common as C
import sagin as S
import e7_decision as E

R_GRID = np.linspace(0.0, 1.0, 4001)
DELTAS = (0.01, 0.05)


def curve_fine(prof):
    return np.array([C.eps_redundancy(prof, r) for r in R_GRID])


def sat(prof, eps):
    out = {}
    for delta in DELTAS:
        target = eps[-1] - delta
        idx = np.nonzero(eps >= target)[0][0]
        rs = float(R_GRID[idx])
        kap = C.implied_kappa(prof, rs)                     # rho(1-rs)
        # independent finite-difference check of 1 - eps'(rs)
        h = R_GRID[1] - R_GRID[0]
        lo, hi = max(idx - 2, 0), min(idx + 2, len(R_GRID) - 1)
        coef = np.polyfit(R_GRID[lo:hi + 1], eps[lo:hi + 1], 2)
        d1 = 2 * coef[0] * rs + coef[1]
        out[delta] = (rs, kap, 1.0 - d1)
    return out


def main():
    srows, crows, ver = [], [], []
    for n_u in (6, 12, 24):
        G = S.build_sagin(n_u)
        tag = 'SAGIN_%d' % n_u
        prof = C.profile_myopic_adaptive(G)
        eps = curve_fine(prof)
        for r, e in zip(R_GRID, eps):
            crows.append([tag, 'main_all_nodes', float(r), float(e)])
        for delta, (rs, kap, kfd) in sat(prof, eps).items():
            srows.append([tag, 'main_all_nodes', delta, rs,
                          float(C.eps_redundancy(prof, rs)), kap, 1 - kap])
            ver.append([tag, 'main_all_nodes', delta, rs, kap, kfd, kfd - kap])
        print('%s main  eps(1)=%.12f eps(0)=%.6f' % (tag, eps[-1], eps[0]))
        for delta in DELTAS:
            rs, kap, kfd = sat(prof, eps)[delta]
            print('   d=%.2f r_sat=%.5f kappa=%.4f  1-eps_fd=%.4f  diff=%.4f'
                  % (delta, rs, kap, kfd, kfd - kap))
    pd.DataFrame(crows, columns=['design', 'protocol', 'r', 'eps']).to_csv(
        os.path.join(C.OUT_DIR, 'e7_decision_curves.csv'), index=False)
    pd.DataFrame(srows, columns=['design', 'protocol', 'delta', 'r_sat', 'eps_sat',
                                 'kappa_imp', 'p_imp']).to_csv(
        os.path.join(C.OUT_DIR, 'e7_saturation.csv'), index=False)

    # restricted-attack protocols, same fine quadrature
    import networkx as nx
    rows2, srows2 = [], []
    for n_u in (6, 12, 24):
        G = S.build_sagin(n_u)
        eng = C.MaskEngine(G)
        tag = 'SAGIN_%d' % n_u
        P = set(v for v in G.nodes() if G.nodes[v]['layer'] == 'ground')
        prof2 = E.profile_protected(G, P, engine=eng)
        attack = [v for v in eng.nodes if v not in P]
        deg = dict(G.degree())
        bc = nx.betweenness_centrality(G)
        o_deg = sorted(attack, key=lambda v: (-deg[v], str(v)))
        o_bc = sorted(attack, key=lambda v: (-bc[v], str(v)))
        prof3 = np.minimum.reduce([prof2,
                                   E._profile_protected_one(G, P, eng, o_deg),
                                   E._profile_protected_one(G, P, eng, o_bc)])
        for name, p in (('space_air_3var', prof3), ('space_air_2var', prof2)):
            eps = curve_fine(p)
            for r, e in zip(R_GRID, eps):
                rows2.append([tag, name, float(r), float(e)])
            for delta, (rs, kap, kfd) in sat(p, eps).items():
                srows2.append([tag, name, delta, rs, float(C.eps_redundancy(p, rs)),
                               kap, 1 - kap])
                print('%s %-14s d=%.2f r_sat=%.5f kappa=%.4f 1-eps_fd=%.4f'
                      % (tag, name, delta, rs, kap, kfd))
    pd.DataFrame(rows2, columns=['design', 'protocol', 'r', 'eps']).to_csv(
        os.path.join(C.OUT_DIR, 'e7_restricted_curves.csv'), index=False)
    pd.DataFrame(srows2, columns=['design', 'protocol', 'delta', 'r_sat', 'eps_sat',
                                  'kappa_imp', 'p_imp']).to_csv(
        os.path.join(C.OUT_DIR, 'e7_restricted_saturation.csv'), index=False)
    C.write_csv(os.path.join(C.OUT_DIR, 'e7_kappa_consistency.csv'),
                ['design', 'protocol', 'delta', 'r_sat', 'kappa_imp_rho',
                 'one_minus_eps_fd', 'diff'], ver)
    print('max |1-eps_fd - kappa_imp| over main protocol = %.2e'
          % max(abs(v[6]) for v in ver))
    print('-> done')


if __name__ == '__main__':
    main()
