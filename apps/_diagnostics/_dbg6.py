import os, sys, numpy as np
sys.path.insert(0, r'D:\Paper\Theory of Resilience Metrics for Heterogeneous Nodes\new20261117\\02_experiments\\apps')
import apps_common as C, e7_decision as E, networkx as nx
G = C.build_constellation('starlink'); N=G.number_of_nodes(); p=30
eng = C.MaskEngine(G)
res={}
for tag, P in [('betweenness', E.strat_betweenness(G,p)), ('efficiency', E.strat_efficiency(G,p)),
               ('ours', E.strat_ours(G,p,engine=eng)), ('degree', E.strat_degree(G,p)),
               ('schneider', E.strat_schneider(G,p)), ('random', E.strat_random(G,p,seed=7000))]:
    prof = E.profile_protected(G,P,engine=eng)
    maskP = sum(eng.bits[eng.idx[v]] for v in P)
    core = C._gcc_bitmask(eng.adj, maskP)
    degs = [G.degree(v) for v in P]
    res[tag]=(C.eps_uniform(prof), core, np.mean(degs), prof)
    print(f"{tag:<12} eps={C.eps_uniform(prof):.4f} core_gcc={core} mean_deg={np.mean(degs):.1f} prof@[1,5,15,30,60,90]={[round(prof[k],3) for k in (1,5,15,30,60,90)]}")
print('base eps =', C.eps_uniform(E.profile_protected(G,set(),engine=eng)))
