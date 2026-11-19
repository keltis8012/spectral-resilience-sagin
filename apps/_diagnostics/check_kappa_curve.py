# -*- coding: utf-8 -*-
"""Resolve kappa_imp from e7_decision_curves.csv by local differentiation."""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import apps_common as C, sagin as S

D = C.OUT_DIR
cur = pd.read_csv(os.path.join(D, 'e7_decision_curves.csv'))
print('curve rows', len(cur), 'designs', cur.design.nunique(),
      'grid steps', cur.groupby('design').size().to_dict())
for n_u in (6, 12, 24):
    G = S.build_sagin(n_u); tag = 'SAGIN_%d' % n_u
    g = cur[cur.design == tag].sort_values('r')
    r = g.r.values; e = g.eps.values
    prof = C.profile_myopic_adaptive(G)
    N = len(prof) - 1
    q = np.linspace(0, 1, N + 1)
    print('== %s N=%d eps(1)=%.12f  eps(0)=%.6f (trapz %.6f)'
          % (tag, N, e[-1], e[0], C.eps_uniform(prof)))
    for delta in (0.01, 0.05):
        target = e[-1] - delta
        idx = np.nonzero(e >= target)[0][0]
        rs = r[idx]
        h = r[1] - r[0]
        # local quadratic fit on 5 points centred at idx
        lo, hi = max(idx - 2, 0), min(idx + 2, len(r) - 1)
        coef = np.polyfit(r[lo:hi + 1], e[lo:hi + 1], 2)
        d_quad = 2 * coef[0] * rs + coef[1]
        # one-sided right difference (eps increasing)
        d_right = (e[idx + 1] - e[idx]) / h
        d_left = (e[idx] - e[idx - 1]) / h
        # direct rho(1-rs) from the profile
        rho_direct = float(np.interp(1 - rs, q, prof))
        print('  delta=%.2f r_sat=%.5f  (kink candidates 1-k/N: %s)'
              % (delta, rs, ', '.join('%.6f' % (1 - k / N) for k in range(1, 4))))
        print('    1-kappa from quad=%.4f right=%.4f left=%.4f  | rho(1-rs)=%.4f'
              % (1 - d_quad, 1 - d_right, 1 - d_left, rho_direct))
        print('    eps around: ' + ' '.join('%d:%.7f' % (i, e[i]) for i in range(idx - 2, idx + 3)))
