# -*- coding: utf-8 -*-
"""Probe 3: align envelope protocol with the released numbers; Phi_dem timing."""
import os, sys, time
import numpy as np
import networkx as nx
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import apps_common as C
from sgp4.api import Satrec

jd, fr = C.epoch_jd()

def profile_best2(G, phi=None):
    """Envelope = pointwise min of two feasible greedy removal orders:
    (A) damage-greedy; (B) damage-greedy with candidates ordered by
    betweenness (adaptive tie-break).  Matches the released protocol."""
    phi = phi or C.phi_gcc
    N = G.number_of_nodes()
    out = []
    for tb in (False, True):
        H = G.copy()
        prof = np.zeros(N+1); prof[0] = 1.0
        phi0 = phi(G)
        for k in range(1, N+1):
            if H.number_of_nodes() == 0:
                prof[k:] = prof[k-1]; break
            cand = sorted(H.nodes())
            if tb:
                bc = nx.betweenness_centrality(H)
                cand = sorted(cand, key=lambda v: (-bc[v], v))
            best_v, best = None, None
            for v in cand:
                H.remove_node(v); ev = phi(H)
                H.add_node(v)
                for u in list(G.neighbors(v)):
                    if u in H: H.add_edge(v, u)
                if best is None or ev < best:
                    best, best_v = ev, v
            H.remove_node(best_v)
            prof[k] = phi(H)/phi0
        out.append(prof)
    return np.minimum(out[0], out[1])

# --- Iridium 24 @4200 ---
sats = C.load_tles('iridium', limit=24)
P = []
for _, l1, l2 in sats:
    e, r, _ = Satrec.twoline2rv(l1, l2).sgp4(jd, fr)
    P.append(np.asarray(r))
P = np.asarray(P); G = nx.Graph(); G.add_nodes_from(range(len(P)))
for a, b in cKDTree(P).query_pairs(4200.0): G.add_edge(a, b)
t = time.time(); env = profile_best2(G); dt = time.time()-t
print(f"Iridium24@4200 N={G.number_of_nodes()} E={G.number_of_edges()} conn={nx.is_connected(G)}")
print(f"  envelope best2 eps={C.eps_uniform(env):.4f}  (target .1771)  time={dt:.2f}s")
print(f"  plain greedy eps={C.eps_uniform(C.profile_greedy(G)):.4f} (target .262)")
# old target values transcribed from the released threat table (see memo)
hub = C.profile_static(G, 'betweenness'); print(f"  hub eps={C.eps_uniform(hub):.4f} (target .2361)")
rng = np.random.default_rng(42); N=G.number_of_nodes()
pr = np.zeros(N+1)
for s in range(3):
    o=list(G.nodes()); rng.shuffle(o); pr += C.profile_attack_order(G,o)
pr/=3; print(f"  random(3 seeds) eps={C.eps_uniform(pr):.4f} (target .3600)")

# --- Starlink 49 batch ---
all_sats = C.load_tles('starlink', limit=300)
cand=[]
for i,(_,l1,l2) in enumerate(all_sats):
    e,r,_ = Satrec.twoline2rv(l1,l2).sgp4(jd,fr)
    if e==0: cand.append((float(np.linalg.norm(r)-6378.137), i))
cand.sort(); batch=[all_sats[i] for _,i in cand[:49]]
P2=[]
for _,l1,l2 in batch:
    e,r,_=Satrec.twoline2rv(l1,l2).sgp4(jd,fr); P2.append(np.asarray(r))
P2=np.asarray(P2); alts=np.array([np.linalg.norm(p)-6378.137 for p in P2])
G2=nx.Graph(); G2.add_nodes_from(range(len(P2)))
for a,b in cKDTree(P2).query_pairs(1500.0): G2.add_edge(a,b)
t=time.time(); env2 = profile_best2(G2); dt=time.time()-t
print(f"\nStarlink49 N={G2.number_of_nodes()} E={G2.number_of_edges()} conn={nx.is_connected(G2)} phi0={C.phi_gcc(G2)}")
print(f"  envelope best2 eps={C.eps_uniform(env2):.4f} (target .4347) time={dt:.2f}s")
st = C.profile_attack_order(G2, [int(i) for i in np.argsort(alts)])
print(f"  storm eps={C.eps_uniform(st):.4f} (target .5327)")
rng2=np.random.default_rng(2022); N2=G2.number_of_nodes(); pr2=np.zeros(N2+1)
for s in range(3):
    o=list(G2.nodes()); rng2.shuffle(o); pr2 += C.profile_attack_order(G2,o)
pr2/=3; print(f"  random(3 seeds) eps={C.eps_uniform(pr2):.4f} (target .6687)")

# --- Phi_dem prototype ---
print("\n=== Phi_dem prototype on SAGIN ===")
S80 = C.positions('iridium', limit=80)[0]
R_E=6371.0
def geo(lat,lon,h):
    return np.array([(R_E+h)*np.cos(np.radians(lat))*np.cos(np.radians(lon)),
                     (R_E+h)*np.cos(np.radians(lat))*np.sin(np.radians(lon)),
                     (R_E+h)*np.sin(np.radians(lat))])
LAT0,DLAT=10.0,0.533; THEATRES=[(20.0,0.9),(60.0,0.9)]
def build_sagin(n_u,nV=12,seed=0):
    rng=np.random.default_rng(seed); per=n_u//2
    U=[]
    for (lon0,dlon) in THEATRES:
        for j in range(per):
            r_,c=j//3,j%3; U.append(geo(LAT0+r_*DLAT, lon0+c*dlon, 20.0))
    U=np.asarray(U); V=[]
    for (lon0,dlon) in THEATRES:
        for _ in range(nV//2):
            V.append(geo(rng.uniform(LAT0+0.1,LAT0+DLAT-0.1), rng.uniform(lon0+0.1,lon0+2*dlon-0.1),0.0))
    V=np.asarray(V)
    G=nx.Graph()
    for i in range(len(S80)): G.add_node(('S',i),layer='space',p=S80[i])
    for j in range(len(U)): G.add_node(('U',j),layer='air',p=U[j])
    for k in range(nV): G.add_node(('V',k),layer='ground',p=V[k])
    for a,b in cKDTree(S80).query_pairs(4200.0):
        d=float(np.linalg.norm(S80[a]-S80[b]))
        G.add_edge(('S',a),('S',b),cap=max(1,int(round(1000*max(0.0,1-d/8400.0)))))
    dist_su=cKDTree(U)
    for i in range(len(S80)):
        for j in np.where(np.linalg.norm(S80[i]-U,axis=1)<2500.0)[0]:
            d=float(np.linalg.norm(S80[i]-U[j]))
            G.add_edge(('S',i),('U',int(j)),cap=max(1,int(round(1000*max(0.0,1-d/5000.0)))))
    for k in range(nV):
        dd=np.linalg.norm(U-V[k],axis=1)
        for j in np.argsort(dd)[:3]:
            d=float(dd[j])
            G.add_edge(('U',int(j)),('V',k),cap=max(1,int(round(1000*max(0.0,1-d/3000.0)))))
    return G
G3 = build_sagin(12)
print(f"SAGIN n_u=12: N={G3.number_of_nodes()} E={G3.number_of_edges()}")

def fair_rates(H, pairs, dem):
    """shortest-path routing + max-min progressive filling (bottleneck alg)."""
    paths=[]; x=[]
    for s,t in pairs:
        if s not in H or t not in H: paths.append(None); x.append(0.0); continue
        try: p=nx.shortest_path(H,s,t)
        except Exception: paths.append(None); x.append(0.0); continue
        paths.append(p); x.append(float(dem))
    x=np.asarray(x)
    for _ in range(80):
        load={}
        for j,p in enumerate(paths):
            if p is None or x[j]<=0: continue
            for a,b in zip(p[:-1],p[1:]): load[(a,b)]=load.get((a,b),0.0)+x[j]
        worst,we=0.0,None
        for e,l in load.items():
            c=H[e[0]][e[1]]['cap']; r=l/c
            if r>worst: worst,we=r,e
        if we is None or worst<=1+1e-12: break
        c=H[we[0]][we[1]]['cap']; fac=c/load[we]
        for j,p in enumerate(paths):
            if p is not None and any((a,b)==we for a,b in zip(p[:-1],p[1:])): x[j]*=fac
    return x

def phi_dem(H, pairs, dem):
    x=fair_rates(H,pairs,dem)
    return float(np.minimum(x,dem).sum())

# OD pairs: ground -> satellite (10 draws of pairs fixed by seed)
nodes=list(G3.nodes()); grounds=[v for v in nodes if G3.nodes[v]['layer']=='ground']
sats3=[v for v in nodes if G3.nodes[v]['layer']=='space']
rng=np.random.default_rng(7)
pairs=[]
while len(pairs)<10:
    g=grounds[rng.integers(len(grounds))]; s=sats3[rng.integers(len(sats3))]
    if nx.has_path(G3,g,s): pairs.append((g,s))
d0=40.0
dem=np.clip(rng.uniform(0.5,1.5,10)*d0,1,None)
t=time.time(); v=phi_dem(G3,pairs,dem); dt=time.time()-t
print(f"  phi_dem={v:.2f}  one eval={dt*1000:.2f}ms")
t=time.time()
for _ in range(50): phi_dem(G3,pairs,dem)
print(f"  50 evals={time.time()-t:.3f}s -> profile(116x116) est={(time.time()-t)/50*116*116:.1f}s")
