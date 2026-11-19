# -*- coding: utf-8 -*-
"""Finalise saturation tables.

1) e7_saturation.csv (main protocol) in its original 6-column schema.
2) e7_saturation_protocols.csv (restricted space+air, two-variant estimator)
   regenerated from the same fine-quadrature curves, with profile_end_value.
"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import apps_common as C, sagin as S, e7_decision as E
import networkx as nx

D = C.OUT_DIR
R = np.linspace(0, 1, 4001)


def fine(prof):
    return np.array([C.eps_redundancy(prof, r) for r in R])


srows, prows = [], []
for n_u in (6, 12, 24):
    G = S.build_sagin(n_u); tag = 'SAGIN_%d' % n_u
    prof = C.profile_myopic_adaptive(G)
    eps = fine(prof)
    for delta in (0.01, 0.05):
        idx = np.nonzero(eps >= 1 - delta)[0][0]
        rs = float(R[idx]); kap = C.implied_kappa(prof, rs)
        srows.append([tag, delta, rs, float(C.eps_redundancy(prof, rs)), kap, 1 - kap])
    eng = C.MaskEngine(G)
    P = set(v for v in G.nodes() if G.nodes[v]['layer'] == 'ground')
    pr2 = E.profile_protected(G, P, engine=eng)
    e2 = fine(pr2)
    for delta in (0.01, 0.05):
        idx = np.nonzero(e2 >= 1 - delta)[0][0]
        rs = float(R[idx]); kap = C.implied_kappa(pr2, rs)
        prows.append([tag, 'space_air_attack', delta, rs,
                      float(C.eps_redundancy(pr2, rs)), kap, 1 - kap, float(pr2[-1])])
pd.DataFrame(srows, columns=['design', 'delta', 'r_sat', 'eps_sat',
                             'kappa_imp', 'p_imp']).to_csv(
    os.path.join(D, 'e7_saturation.csv'), index=False)
pd.DataFrame(prows, columns=['design', 'protocol', 'delta', 'r_sat', 'eps_sat',
                             'kappa_imp', 'p_imp', 'profile_end_value']).to_csv(
    os.path.join(D, 'e7_saturation_protocols.csv'), index=False)
print(pd.DataFrame(srows, columns=['design','delta','r_sat','eps_sat','kappa_imp','p_imp']).to_string(index=False))
print()
print(pd.DataFrame(prows, columns=['design','protocol','delta','r_sat','eps_sat','kappa_imp','p_imp','profile_end_value']).to_string(index=False))
