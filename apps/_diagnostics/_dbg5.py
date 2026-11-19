import os, sys, numpy as np
sys.path.insert(0, r'D:\Paper\Theory of Resilience Metrics for Heterogeneous Nodes\new20261117\\02_experiments\\apps')
import apps_common as C, e7_decision as E, sagin as S

G = S.build_sagin(12); N=G.number_of_nodes(); p=10
eng=C.MaskEngine(G)
P=E.strat_ours(G,p,engine=eng)
pb=E.profile_protected(G,set(),engine=eng)
pr=E.profile_protected(G,P,engine=eng)
print('N',N,'p',p,'phi0',eng.phi0)
print('k  base  prot')
for k in [0,1,2,3,5,10,20,40,60,80,90,93,94,95,100,104]:
    print('%3d %.4f %.4f' % (k,pb[k],pr[k]))
d=pr-pb
print('argmin', int(np.argmin(d)), 'min', float(d.min()), 'base/prot there', pb[int(np.argmin(d))], pr[int(np.argmin(d))])
print('eps base', C.eps_uniform(pb), 'eps prot', C.eps_uniform(pr))
# exact rho(1)
ex = min(eng.gcc_without(eng.full,v) for v in eng.nodes)/eng.phi0
print('exact rho(1)=',ex, 'prot[1]=',pr[1])
print('protected set layers:', [G.nodes[v]['layer'] for v in P])
print('gcc of G[P]:', C._gcc_bitmask(eng.adj, sum(eng.bits[eng.idx[v]] for v in P)))
