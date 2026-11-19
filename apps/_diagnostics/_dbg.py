import os, sys, numpy as np, networkx as nx
sys.path.insert(0, r'D:\Paper\Theory of Resilience Metrics for Heterogeneous Nodes\new20261117\\02_experiments\\apps')
import apps_common as C
from scipy.spatial import cKDTree
for name in ('telesat','oneweb'):
    P, keep, sats = C.positions(name, limit=C.SAMPLE_LIMIT.get(name))
    print('==',name,'n_prop',len(P),'thr',C.CALIB[name])
    D = np.linalg.norm(P[:,None,:]-P[None,:,:], axis=2)
    iu = np.triu_indices(len(P),1)
    print('  pairwise dist: min %.0f max %.0f median %.0f' % (D[iu].min(), D[iu].max(), np.median(D[iu])))
    print('  #pairs < thr:', int((D[iu] < C.CALIB[name]).sum()), 'of', len(iu[0]))
    G = nx.Graph(); G.add_nodes_from(keep)
    for a,b in cKDTree(P).query_pairs(C.CALIB[name]): G.add_edge(keep[a],keep[b])
    comps = sorted((len(c) for c in nx.connected_components(G)), reverse=True)
    print('  components:', comps)
