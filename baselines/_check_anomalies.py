# -*- coding: utf-8 -*-
import csv, os, sys, math
sys.stdout.reconfigure(encoding='utf-8')
OUT = r"D:\Paper\Theory of Resilience Metrics for Heterogeneous Nodes\new20261117\02_experiments\outputs\baselines"
MET = ['eps','R_profile','R_attack','H_deg','E_glob','VI_norm','natconn','lambda2','zhou','guo','xiao','gao']
for reg in ('orig','calib'):
    rows = list(csv.DictReader(open(os.path.join(OUT,'metric_matrix_%s.csv'%reg), encoding='utf-8')))
    print('='*70); print(reg, len(rows), 'rows')
    for m in MET:
        v = [float(r[m]) for r in rows]
        zeros = [r['name'] for r in rows if abs(float(r[m]))<1e-15]
        nan = sum(1 for x in v if math.isnan(x))
        print('  %-10s min=%9.4f max=%9.4f  zeros=%s  nan=%d' % (m, min(v), max(v), zeros, nan))
    # any non-finite / suspicious
    print('  residual max', max(abs(float(r['t5_residual'])) for r in rows))
