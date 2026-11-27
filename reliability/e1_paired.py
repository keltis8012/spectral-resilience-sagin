
"""E1 stage 2: paired standard errors for the k=3 comparison under correlation."""
import re, os, json
import numpy as np, networkx as nx
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import norm
from paths import ROOT  # datasets/matpower; override with MATPOWER_ROOT
HERE = os.path.dirname(os.path.abspath(__file__))
V1 = json.load(open(os.path.join(HERE, 'V1_case_profile.json')))
def parse(name):
    src = open(os.path.join(ROOT, name, 'System.m'), encoding='utf-8', errors='ignore').read()
    def grab(tag):
        m = re.search(r'mpc\.' + tag + r'\s*=\s*\[(.*?)\];', src, re.S)
        rows = []
        for ln in m.group(1).splitlines():
            ln = ln.split('%')[0].strip().rstrip(';').strip()
            if ln: rows.append([float(t) for t in ln.split()])
        return np.array(rows)
    bus, gen, br = grab('bus'), grab('gen'), grab('branch')
    n=len(bus); load=bus[:,2]; cap=np.zeros(n)
    for g in gen:
        if g[7]>0: cap[int(g[0])-1]+=g[8]
    I=np.array([int(r[0])-1 for r in br]); J=np.array([int(r[1])-1 for r in br])
    deg=np.bincount(np.concatenate([I,J]),minlength=n)
    return dict(n=n,load=load,cap=cap,I=I,J=J,total=load.sum(),deg=deg)
def phi(c,keep):
    if keep.all(): return 1.0
    n=c['n']; rows=keep[c['I']]&keep[c['J']]; a=c['I'][rows]; b=c['J'][rows]
    if len(a)==0:
        idx=np.where(keep)[0]; return float(np.minimum(c['load'][idx],c['cap'][idx]).sum()/c['total'])
    g=csr_matrix((np.ones(len(a)),(a,b)),shape=(n,n))
    _,lab=connected_components(g,directed=False)
    dem=np.bincount(lab[keep],weights=c['load'][keep],minlength=lab.max()+1)
    gen=np.bincount(lab[keep],weights=c['cap'][keep],minlength=lab.max()+1)
    return float(np.minimum(dem,gen).sum()/c['total'])
def blocks_of(c):
    G=nx.Graph(); G.add_nodes_from(range(c['n']))
    for a,b in zip(c['I'],c['J']): G.add_edge(int(a),int(b))
    comms=list(nx.community.greedy_modularity_communities(G))
    lab=np.zeros(c['n'],dtype=int)
    for j,com in enumerate(comms):
        for i in com: lab[i]=j
    return lab
P=0.02; NSIM=8000
print("k=3, paired gain difference (load - worst) with paired SE")
print(f"{'system':<9}{'rho':>5}{'load':>8}{'worst':>8}{'diff':>8}{'SE':>7}{'t':>7}")
out={}
for name in ['IEEE24','IEEE39','IEEE118','UK']:
    c=parse(name); n=c['n']; lab=blocks_of(c); nb=int(lab.max())+1
    rng=np.random.default_rng(31415)
    out[name]={}
    for rho in (0.0,0.3,0.6,0.9):
        thr=norm.ppf(P)
        U=rng.standard_normal((NSIM,nb))[:,lab]
        E=rng.standard_normal((NSIM,n))
        Z=np.sqrt(rho)*U+np.sqrt(1-rho)*E
        keep=Z>=thr
        W=[int(x) for x in V1[name]['worst'][2]]
        L=list(np.argsort(-c['load'])[:3])
        def vals(prot):
            v=np.empty(NSIM)
            for s in range(NSIM):
                k2=keep[s].copy()
                for i in prot: k2[i]=True
                v[s]=phi(c,k2)
            return v
        b=vals([]); wv=vals(W); lv=vals(L)
        def gain(v): return 100*(v.mean()-b.mean())/(1-b.mean())
        d=lv-wv
        se=d.std(ddof=1)/np.sqrt(NSIM)
        dg=100*d.mean()/(1-b.mean())
        seg=100*se/(1-b.mean())
        tval=dg/seg if seg>0 else 0.0
        print(f"{name:<9}{rho:>5.1f}{gain(lv):>8.1f}{gain(wv):>8.1f}{dg:>8.1f}{seg:>7.1f}{tval:>7.1f}")
        out[name][str(rho)]=dict(load=round(float(gain(lv)),1), worst=round(float(gain(wv)),1),
                                 diff=round(float(dg),1), se=round(float(seg),1), t=round(float(tval),1))
json.dump(out, open(os.path.join(HERE,'E1_paired.json'),'w'), indent=1)
print("\nwritten E1_paired.json")
