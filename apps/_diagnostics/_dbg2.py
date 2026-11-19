import os, sys, numpy as np
sys.path.insert(0, r'D:\Paper\Theory of Resilience Metrics for Heterogeneous Nodes\new20261117\\02_experiments\\apps')
import apps_common as C, e7_decision as E, sagin as S, networkx as nx

for name, G in [('beidou', C.build_constellation('beidou')), ('SAGIN_12', S.build_sagin(12))]:
    N=G.number_of_nodes(); p=max(1,int(round(0.1*N)))
    eng=C.MaskEngine(G)
    P_ours=E.strat_ours(G,p,engine=eng)
    order=E.attack_order_restricted(G,set(),engine=eng)
    def eps(P): return C.eps_uniform(E.profile_protected(G,P,engine=eng))
    base=eps(set())
    rnd=[eps(E.strat_random(G,p,seed=7000+s)) for s in range(10)]
    print(f"== {name} N={N} p={p} base eps={base:.4f}")
    print("  attack order[0:8]:", order[:8])
    print("  ours P:", sorted(map(str,P_ours)), " eps=", round(eps(P_ours),4))
    print("  degree P:", sorted(map(str,E.strat_degree(G,p))), " eps=", round(eps(E.strat_degree(G,p)),4))
    print("  random eps mean/min/max:", round(np.mean(rnd),4), round(min(rnd),4), round(max(rnd),4))
    # if protect first p of attack order instead
    P1=set(order[:p]); print("  protect-first-p eps=", round(eps(P1),4))
    # protect last p of attack order
    P2=set(order[-p:]); print("  protect-last-p eps=", round(eps(P2),4))
    # top p by betweenness
    print("  betweenness eps=", round(eps(E.strat_betweenness(G,p)),4))
    print("  schneider eps=", round(eps(E.strat_schneider(G,p)),4))
