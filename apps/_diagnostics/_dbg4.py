import os, sys, numpy as np
sys.path.insert(0, r'D:\Paper\Theory of Resilience Metrics for Heterogeneous Nodes\new20261117\\02_experiments\\apps')
import apps_common as C, e7_decision as E, sagin as S, networkx as nx

for name, G in [('beidou', C.build_constellation('beidou')), ('SAGIN_12', S.build_sagin(12))]:
    N=G.number_of_nodes(); p=max(1,int(round(0.1*N)))
    eng=C.MaskEngine(G)
    def eps(P): return C.eps_uniform(E.profile_protected(G,P,engine=eng))
    base=eps(set())
    P_ours=E.strat_ours(G,p,engine=eng)
    rnd=[eps(E.strat_random(G,p,seed=7000+s)) for s in range(10)]
    print(f"== {name} N={N} p={p} base={base:.4f}")
    for tag,P in [('ours',P_ours),('degree',E.strat_degree(G,p)),
                  ('schneider',E.strat_schneider(G,p)),('betweenness',E.strat_betweenness(G,p)),
                  ('oracle_exh', E.strat_oracle_exhaustive(G,p,engine=eng)[0] if N<=16 else None)]:
        if P is None: continue
        print(f"   {tag:<12} eps={eps(P):.4f}")
    print(f"   random mean={np.mean(rnd):.4f} range {min(rnd):.4f}-{max(rnd):.4f}")
    # pointwise check: protected profile >= base profile
    pr=E.profile_protected(G,P_ours,engine=eng); pb=E.profile_protected(G,set(),engine=eng)
    print("   min(prot-base)=", float(np.min(pr-pb)), " (should be >=0)")
