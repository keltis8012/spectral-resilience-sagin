import os, sys, numpy as np
sys.path.insert(0, r'D:\Paper\Theory of Resilience Metrics for Heterogeneous Nodes\new20261117\\02_experiments\\apps')
import apps_common as C, e7_decision as E, networkx as nx

G = C.build_constellation('beidou')
N = G.number_of_nodes(); p = 6
eng = C.MaskEngine(G)
P = E.strat_ours(G, p, engine=eng)
prof0 = E.profile_protected(G, set(), engine=eng)
profP = E.profile_protected(G, P, engine=eng)
print('N', N, 'p', p, 'phi0', eng.phi0)
print('k  base  protected')
for k in [0,1,2,3,4,5,6,8,10,15,20,25,30,35,40,45,49,50,55]:
    print('%3d %.4f %.4f' % (k, prof0[k], profP[k]))
print('eps base', C.eps_uniform(prof0), 'eps prot', C.eps_uniform(profP))
# sanity: is base profile non-increasing? is protected >= base pointwise?
print('base monotone', bool(np.all(np.diff(prof0)<=1e-12)), 'prot monotone', bool(np.all(np.diff(profP)<=1e-12)))
d = profP[:50]-prof0[:50]
print('min(prot-base) over k<50', d.min(), 'at k=', int(np.argmin(d)))
# check with a direct exact min for k=1
k=1
exact = min(eng.gcc_without(eng.full, v) for v in eng.nodes)/eng.phi0
print('exact rho(1) =', exact)
