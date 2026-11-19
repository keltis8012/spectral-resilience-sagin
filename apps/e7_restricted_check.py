# -*- coding: utf-8 -*-
"""Restricted-attack protocol check for the SAGIN decision designs.

Protocol 'space_air_attack': the 12 gateway stations are immune, so the
worst-case removal order runs over the 80 satellites + n_u UAV relays only.
Two estimators are reported:

  space_air_3var : pointwise minimum over three feasible restricted removal
                   orders (damage greedy / static degree / static betweenness)
                   -- the same estimator family as the primary all-node
                   protocol used in e7_decision.py part A.
  space_air_2var : the estimator used by e7_protected_profile in the E7 run
                   (pointwise minimum over the degree-tie and label-tie damage
                   greedy orders); this is what e7_saturation_protocols.csv
                   currently stores.

For each protocol: eps(r) on the same 4001-point grid as the primary protocol,
r_sat(delta) = min{r: eps(r) >= eps(1) - delta}, kappa_imp = rho(1 - r_sat),
p_imp = 1 - kappa_imp.

Outputs: outputs/apps/e7_restricted_curves.csv
         outputs/apps/e7_restricted_saturation.csv
"""
import os
import sys
import numpy as np
import pandas as pd
import networkx as nx

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import apps_common as C
import sagin as S
import e7_decision as E

R_GRID = np.linspace(0.0, 1.0, 4001)
DESIGNS = [6, 12, 24]


def restricted_profile_3var(G, engine):
    P = set(v for v in G.nodes() if G.nodes[v]['layer'] == 'ground')
    out = []
    out.append(E.profile_protected(G, P, engine=engine))          # greedy, degree tie
    E_ = engine
    attack = [v for v in E_.nodes if v not in P]
    deg = dict(G.degree())
    for key in ('degree', 'betweenness'):
        if key == 'degree':
            order = sorted(attack, key=lambda v: (-deg[v], str(v)))
        else:
            bc = nx.betweenness_centrality(G)
            order = sorted(attack, key=lambda v: (-bc[v], str(v)))
        out.append(E._profile_protected_one(G, P, E_, order))
    return np.minimum.reduce(out)


def curve(prof):
    return np.array([C.eps_uniform(C.redundancy_profile(prof, r)) for r in R_GRID])


def sat_from_curve(eps):
    out = {}
    for delta in (0.01, 0.05):
        target = eps[-1] - delta
        idx = np.nonzero(eps >= target)[0]
        rs = float(R_GRID[idx[0]]) if len(idx) else 1.0
        out[delta] = rs
    return out


def main():
    rows, srows = [], []
    for n_u in DESIGNS:
        G = S.build_sagin(n_u)
        eng = C.MaskEngine(G)
        tag = 'SAGIN_%d' % n_u
        prof2 = E.profile_protected(
            G, set(v for v in G.nodes() if G.nodes[v]['layer'] == 'ground'), engine=eng)
        prof3 = restricted_profile_3var(G, eng)
        for name, prof in (('space_air_3var', prof3), ('space_air_2var', prof2)):
            eps = curve(prof)
            for r, e in zip(R_GRID, eps):
                rows.append([tag, name, float(r), float(e)])
            sat = sat_from_curve(eps)
            for delta, rs in sat.items():
                kap = C.implied_kappa(prof, rs)
                srows.append([tag, name, delta, rs,
                              float(C.eps_uniform(C.redundancy_profile(prof, rs))),
                              kap, 1.0 - kap])
                print('%s %-14s delta=%.2f r_sat=%.4f kappa_imp=%.4f p_imp=%.4f'
                      % (tag, name, delta, rs, kap, 1.0 - kap))
    pd.DataFrame(rows, columns=['design', 'protocol', 'r', 'eps']).to_csv(
        os.path.join(C.OUT_DIR, 'e7_restricted_curves.csv'), index=False)
    pd.DataFrame(srows, columns=['design', 'protocol', 'delta', 'r_sat', 'eps_sat',
                                 'kappa_imp', 'p_imp']).to_csv(
        os.path.join(C.OUT_DIR, 'e7_restricted_saturation.csv'), index=False)
    print('->', os.path.join(C.OUT_DIR, 'e7_restricted_curves.csv'))


if __name__ == '__main__':
    main()
