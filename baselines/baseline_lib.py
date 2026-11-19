# -*- coding: utf-8 -*-
"""baseline_lib.py -- unified baseline metric suite (RESS-v3, task T5 / section 7.3)
================================================================================
All baselines take a simple undirected graph and return ONE scalar in a common
orientation ("larger = more resilient") so that rank statistics are meaningful.
Every formula carries a provenance tag: [PDF p./eq.] = extracted verbatim from a
reference PDF in reference/ (text dumps in baselines/formula_sources/), or
[CLASSIC] = textbook/classic source, or [PROXY] = our substitute for a quantity
that cannot be recovered from TLE-derived topology.

Graph protocol (fixed by the experiment pipeline, see build_graphs.py):
  TLE source  : datasets/hf_tle/<name>.tle
  epoch       : 2026-08-10 06:00:00 UTC (SGP4 propagation)
  link rule   : nodes i,j adjacent iff ||r_i-r_j|| < link_km(name)
  link_km     : ORIG per-constellation calibration (criterion_protocol.py ORIG)
  sampling    : starlink first 150, oneweb/kuiper/hulianwang/qianfan first 120,
                all other constellations in full
  performance : Phi = order of the largest connected component (GCC)

Failure profile (shared object):
  rho(k/N) = GCC(G - S_k) / GCC(G),   S_k = greedy worst-case k-node removal
  rho is stored on the grid k=0..N and is pointwise non-increasing.

Dependencies: numpy, networkx (>=3).
"""
from __future__ import annotations

import numpy as np
import networkx as nx

# numpy < 2.0 has np.trapz; numpy >= 2.0 has np.trapezoid
_TRAPZ = getattr(np, 'trapezoid', np.trapz)


class BitGraph:
    """Undirected graph on nodes 0..n-1 stored as per-node neighbour bitmasks."""

    def __init__(self, n, edges):
        self.n = int(n)
        self.adj = [0] * self.n
        for u, v in edges:
            if u == v:
                continue
            self.adj[int(u)] |= 1 << int(v)
            self.adj[int(v)] |= 1 << int(u)

    @classmethod
    def from_nx(cls, G):
        nodes = sorted(G.nodes())
        idx = {v: i for i, v in enumerate(nodes)}
        return cls(len(nodes), [(idx[u], idx[v]) for u, v in G.edges()])

    def full_mask(self):
        return (1 << self.n) - 1

    def max_comp_size(self, mask):
        """Order of the largest connected component induced by node mask."""
        best = 0
        unseen = mask
        adj = self.adj
        while unseen:
            low = unseen & -unseen
            unseen ^= low
            frontier = low
            comp = low
            while frontier:
                f = frontier
                nxt = 0
                while f:
                    b = f & -f
                    nxt |= adj[b.bit_length() - 1]
                    f ^= b
                nxt &= unseen
                unseen ^= nxt
                frontier = nxt
                comp |= nxt
            c = comp.bit_count()
            if c > best:
                best = c
                if best == self.n:
                    return best
        return best

    def degrees(self):
        return [a.bit_count() for a in self.adj]

    def components(self, mask):
        """Sizes of the connected components induced by node mask (descending)."""
        out = []
        unseen = mask
        adj = self.adj
        while unseen:
            low = unseen & -unseen
            unseen ^= low
            frontier = low
            comp = low
            while frontier:
                f = frontier
                nxt = 0
                while f:
                    b = f & -f
                    nxt |= adj[b.bit_length() - 1]
                    f ^= b
                nxt &= unseen
                unseen ^= nxt
                frontier = nxt
                comp |= nxt
            out.append(comp.bit_count())
        return sorted(out, reverse=True)


def gcc(G):
    """Order of the largest connected component (Phi)."""
    if G.number_of_nodes() == 0:
        return 0
    return max((len(c) for c in nx.connected_components(G)), default=0)


def greedy_profile(G):
    """Greedy (myopic) worst-case profile of Phi = GCC.

    Returns (rho, order, gcc0, connected):
      rho[k]      = GCC(G - S_k)/gcc0 for k = 0..N  (rho[0] = 1)
      order       = list of removed node labels (length N)
      gcc0        = GCC(G)
      connected   = nx.is_connected(G)
    Ties are broken by the smallest node label (deterministic).  The result is an
    upper bound on the exact worst-case profile (greedy removal).
    """
    nodes = sorted(G.nodes())
    bg = BitGraph.from_nx(G)
    n = bg.n
    gcc0 = bg.max_comp_size(bg.full_mask())
    prof = np.zeros(n + 1)
    prof[0] = 1.0
    mask = bg.full_mask()
    order = []
    for k in range(n):
        best_val = None
        best_v = None
        m = mask
        while m:
            b = m & -m
            i = b.bit_length() - 1
            m ^= b
            val = bg.max_comp_size(mask ^ (1 << i))
            if best_val is None or val < best_val:
                best_val = val
                best_v = i
        mask ^= 1 << best_v
        order.append(nodes[best_v])
        prof[k + 1] = (best_val / gcc0) if gcc0 > 0 else 0.0
    return prof, order, gcc0, bool(nx.is_connected(G))


def phi_uniform(q):
    return np.ones_like(np.asarray(q, dtype=float))


def eps_trapezoid(prof, phi=None):
    """Spectral score eps_phi(rho) = int_0^1 rho(q) phi(q) dq (trapezoid on grid).

    phi defaults to the uniform spectrum phi == 1, for which the trapezoid rule is
    exact on a piecewise-linear profile.
    """
    n = len(prof) - 1
    q = np.linspace(0.0, 1.0, n + 1)
    prof = np.asarray(prof, dtype=float)
    if phi is None:
        return float(_TRAPZ(prof, q))
    w = np.asarray(phi(q), dtype=float)
    return float(_TRAPZ(prof * w, q) / _TRAPZ(w, q))


def schneider_R_profile(prof):
    """Schneider robustness index read off a profile (schneider2011):
        R = (1/N) sum_{Q=1}^{N} rho(Q/N)      (normalisation 1/N, not 1/(N-1))
    On a realised profile the scale identity gives eps_{phi=1} = R + 1/(2N).
    """
    return float(np.mean(np.asarray(prof, dtype=float)[1:]))


def schneider_R_attack(G):
    """Schneider's original protocol: adaptive highest-degree node removal.

    R = (1/N) sum_{Q=1}^{N} s(Q),   s(Q) = GCC(G - S_Q)/N,
    S_Q grown by removing, at every step, a currently highest-degree node
    (ties -> smallest label).  This is the degrees-recomputed targeted attack.
    """
    H = nx.convert_node_labels_to_integers(G, first_label=0, ordering='sorted')
    n = H.number_of_nodes()
    if n == 0:
        return 0.0
    vals = []
    for _ in range(n):
        deg = dict(H.degree())
        v = max(deg, key=lambda u: (deg[u], -u))
        H.remove_node(v)
        vals.append(gcc(H) / n)
    return float(np.mean(vals))


def degree_entropy(G):
    """Normalised degree (Shannon) entropy
        H = -sum_i p_i ln p_i / ln N,   p_i = d_i / sum_j d_j.
    The Shannon form is the one used by the SAGIN entropy literature
    (zhou2025 Eq. 27; gao2018 Eq. 9), applied there to importance scores rather
    than degrees; the degree-distribution version is a standard heuristic.
    Range [0,1]; H = 1 iff the degree distribution is uniform.
    """
    n = G.number_of_nodes()
    if n <= 1:
        return 0.0
    d = np.array([k for _, k in G.degree()], dtype=float)
    tot = d.sum()
    if tot <= 0:
        return 0.0
    p = d / tot
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / np.log(n))


def global_efficiency(G):
    """Latora-Marchiori global efficiency (latora2001):
        E = 1/(N(N-1)) sum_{i != j} 1/d_ij      (1/inf := 0)
    """
    n = G.number_of_nodes()
    if n < 2:
        return 0.0
    tot = 0.0
    for _, dist in nx.all_pairs_shortest_path_length(G):
        for j, dij in dist.items():
            if dij > 0:
                tot += 1.0 / dij
    return float(tot / (n * (n - 1)))


def natural_connectivity(G):
    """Natural connectivity (wu2010): bar(lambda) = ln((1/N) sum_i e^{lambda_i}),
    lambda_i eigenvalues of the adjacency matrix.  Monotone in the edge set."""
    n = G.number_of_nodes()
    if n == 0:
        return 0.0
    A = nx.to_numpy_array(G, nodelist=sorted(G.nodes()), dtype=float)
    ev = np.linalg.eigvalsh(A)
    m = ev.max()
    return float(m + np.log(np.mean(np.exp(ev - m))))


def algebraic_connectivity(G):
    """Fiedler value lambda_2 (fiedler1973): second smallest Laplacian eigenvalue;
    0 if the graph is disconnected."""
    n = G.number_of_nodes()
    if n < 2:
        return 0.0
    L = nx.laplacian_matrix(G, nodelist=sorted(G.nodes())).astype(float).toarray()
    ev = np.linalg.eigvalsh(L)
    return float(max(ev[1], 0.0))


def vertex_integrity_normalized(prof):
    """Normalised vertex integrity read off a profile.

    Integrity (Barefoot-Entringer-Swart 1987; goddard1990):
        I(G) = min_{S in V} { |S| + m(G-S) },   m = order of the largest component.
    For k = |S| the inner minimisation is m_k = N rho(k/N), hence
        I(G)/N = min_k { k/N + rho(k/N) } = min_{q in [0,1]} { q + rho(q) }.
    We return I(G)/N in [0,1] (K_N -> 1, empty -> 0).  With the greedy profile this
    is an upper bound on the exact I(G)/N (exact integrity is NP-hard); the same
    greedy profile is used for every candidate that reads rho.
    """
    n = len(prof) - 1
    q = np.arange(n + 1, dtype=float) / n
    return float(np.min(q + np.asarray(prof, dtype=float)))


# ----------------------------------------------------------------------------
# 3. three published SAGIN metrics (one faithful, two proxies)
# ----------------------------------------------------------------------------
def zhou_proxy(G, order):
    """Zhou et al. 2025 (IEEE IoT-J) time-varying network resilience metric.

    Faithful parts, verbatim from the PDF (p.9, Eqs. 21-28):
        U_k = (1/|N_k|) sum_{m in N_k} min{Q_m, Q_k}                 (21)
        Q_k = KS_k * PC_k(t) * sum_{m in N_k} w_{m,k}                (22)
        V*_k = psi1 f_k + psi2 U_k,   psi1/psi2 = 1                  (24)
        V_k  = V*_k / sum_n V*_n                                     (25)
        Ent  = -sum_k V_k log V_k                                    (27)
        Re   = N_O * Ent / (N * log N)                               (28)

    PROXY substitutions (see BASELINES_MEMO.md):
        PC_k(t) = 1        per-node computing power not in TLE data,
        w_{m,k} = 1        link weight needs an SNR/link budget,
        f_k = 0            absolute-flow measure needs a traffic model,
        Q_k = KS_k*deg_k   therefore.
    Evaluation protocol: Re is a snapshot metric; we integrate it along the shared
    worst-case removal sequence `order`:
        R_Zhou = (1/N) sum_{k=0}^{N-1} Re(G - S_k).
    This is Zhou's entropy functional applied to our graphs, not their reported value.
    """
    H = G.copy()
    n0 = G.number_of_nodes()
    if n0 == 0:
        return 0.0
    vals = []
    for k in range(n0):
        n = H.number_of_nodes()
        if n <= 1:
            pass  # degenerate snapshot: Re = N_O*Ent/(N log N) is 0/0 there
        else:
            core = nx.core_number(H)
            deg = dict(H.degree())
            q = {v: core[v] * deg[v] for v in H.nodes()}
            u = {}
            for v in H.nodes():
                nb = list(H.neighbors(v))
                u[v] = (float(np.mean([min(q[v], q[w]) for w in nb])) if nb else 0.0)
            tot = sum(u.values())
            if tot <= 0:
                vals.append(1.0)
            else:
                V = np.array([u[v] / tot for v in H.nodes()], dtype=float)
                V = V[V > 0]
                ent = float(-(V * np.log(V)).sum())
                vals.append(ent / np.log(n))
        v = order[k]
        if v in H:
            H.remove_node(v)
    return float(np.mean(vals))


def guo_proxy(G):
    """Guo et al. 2025 (IEEE TCOM) service-aware temporal betweenness (SATB).

    Verbatim from the PDF (p.7-8, Eqs. 5-7):
        beta_v = sum_{(Ci,Cj): Iij=1} delta_{Ci->Cj}(Sv),
        delta = 1 if the single shortest path Ci->Cj passes through Sv.
    Guo et al. define a NODE-level time series and report no scalar network
    resilience index; the aggregate is our construction.
    PROXY: single static window, all node pairs active (Iij = 1, their full-demand
    scenario), SATB computed as betweenness centrality (tie-splitting instead of
    one arbitrary shortest path), nodes removed in decreasing SATB order (their
    critical-node ranking), service retention = fraction of still-connected pairs:
        C_k = sum_i c_i(c_i-1) / (N(N-1))   over components of G - S_k,
        R_Guo = (1/N) sum_{k=0}^{N-1} C_k.
    """
    H = nx.convert_node_labels_to_integers(G, first_label=0, ordering='sorted')
    n0 = H.number_of_nodes()
    if n0 < 2:
        return 0.0
    bc = nx.betweenness_centrality(H, normalized=True)
    order = sorted(H.nodes(), key=lambda v: (-bc[v], v))
    vals = []
    HH = H.copy()
    for k in range(n0):
        comps = [len(c) for c in nx.connected_components(HH)]
        pairs = sum(c * (c - 1) for c in comps)
        vals.append(pairs / (n0 * (n0 - 1)))
        HH.remove_node(order[k])
    return float(np.mean(vals))


def xiao_proxy(G, prof=None):
    """Xiao et al. 2025 (Space: Science and Technology) SAGIN resilience indicators.

    Verbatim from the PDF (Eqs. 7-10, 19): network capacity Y = C = F*c_max;
        eta_d = (Y_d - Y_min,xi)/Y_d,
        v_d   = (Y_max - Y_min)/(te - tb),
        R_A   = sum_xi w_xi [w_v e^{-v_d,xi} + w_eta (1 - eta_d,xi)],
        R0    = w_RD R_D + w_RA R_A + w_RC R_C + w_RT R_T.
    R_D, R_C, R_T need attack-category, detection, recovery and reconfiguration
    records that a TLE-derived topology does not contain; only the absorption
    capability R_A is graph-computable.

    PROXY: Y := order of the largest connected component; v_d := eta_d (no attack
    timeline, so the decay RATE is set equal to the decay); w_v = w_eta = 1/2
    (the paper leaves weights free), so
        R_A = Y_min/Y_d = min_v GCC(G-v)/GCC(G) = rho(1/N),
    the worst-case single-step capacity retention (exact for k = 1).
    """
    if prof is not None:
        return float(prof[1]) if len(prof) > 1 else 0.0
    g0 = gcc(G)
    if g0 == 0 or G.number_of_nodes() < 2:
        return 0.0
    best = g0
    for v in list(G.nodes()):
        H = G.copy()
        H.remove_node(v)
        best = min(best, gcc(H))
    return float(best / g0)


def gao_structure_entropy(G, n_iter=None, gamma=0.75, mu=0.25):
    """Gao, Li and Chen 2018 (IEEE Access) invulnerability from structure entropy.

    Verbatim from the PDF (p.4-5, Eqs. 1-9):
        H_n(v_i) = sum_j H_{n-1}(v_j)/k_j * a_ij                    (1)
        I_i = 2/(N(N-1)) sum_{j != i} 1/d_ij                        (5)
        eta_ij = max(CV_i,CV_j)/(CV_i+CV_j)                         (4)
        CE(e_ij) = a_ij I_i eta_ij                                  (6)
        CS(v_i) = gamma CV(v_i) + mu/|S| sum_{j in S} CE(e_ij),
                  gamma = 0.75, mu = 0.25                           (7)
        S_i = CS(v_i)/sum_j CS(v_j)                                 (8)
        E = -sum_i S_i ln S_i                                       (9)
    Returns E/ln N in [0,1].
    PROXY: iteration depth.  The paper stops at the command-hierarchy depth of its
    453-node network (4 levels); TLE-derived graphs have no hierarchy, so we use
    n_iter = max(4, N-1), the full information walk of their Algorithm.
    """
    nodes = sorted(G.nodes())
    n = len(nodes)
    if n < 2:
        return 0.0
    A = nx.to_numpy_array(G, nodelist=nodes, dtype=float)
    deg = A.sum(axis=1)
    M = A / np.where(deg == 0, 1.0, deg)[None, :]
    if n_iter is None:
        n_iter = max(4, n - 1)
    Hv = np.ones(n)
    for _ in range(int(n_iter)):
        Hv = M @ Hv
        s = Hv.sum()
        if s > 1e-300:
            Hv = Hv * (n / s)
        else:
            break
    CV = Hv
    dists = dict(nx.all_pairs_shortest_path_length(G))
    I = np.zeros(n)
    for a, u in enumerate(nodes):
        s = 0.0
        for v2, dij in dists[u].items():
            if dij > 0:
                s += 1.0 / dij
        I[a] = 2.0 * s / (n * (n - 1))
    CS = np.zeros(n)
    for a in range(n):
        nb = np.where(A[a] > 0)[0]
        cvs = []
        for b in nb:
            den = CV[a] + CV[b]
            eta = (max(CV[a], CV[b]) / den) if den > 1e-300 else 0.5
            cvs.append(A[a, b] * I[a] * eta)
        CS[a] = gamma * CV[a] + mu * (float(np.mean(cvs)) if len(cvs) else 0.0)
    tot = CS.sum()
    if tot <= 0:
        return 1.0
    S = CS / tot
    S = S[S > 0]
    ent = float(-(S * np.log(S)).sum())
    return float(ent / np.log(n))


def all_metrics(G, prof=None, order=None, include_gao=True):
    """Full baseline vector for one graph; each value is 'larger = more resilient'."""
    if prof is None:
        prof, order, g0, conn = greedy_profile(G)
    else:
        g0, conn = gcc(G), bool(nx.is_connected(G))
    m = dict(
        N=G.number_of_nodes(),
        E=G.number_of_edges(),
        gcc0=g0,
        connected=conn,
        eps=eps_trapezoid(prof),
        R_profile=schneider_R_profile(prof),
        R_attack=schneider_R_attack(G),
        H_deg=degree_entropy(G),
        E_glob=global_efficiency(G),
        VI_norm=vertex_integrity_normalized(prof),
        natconn=natural_connectivity(G),
        lambda2=algebraic_connectivity(G),
        zhou=zhou_proxy(G, order),
        guo=guo_proxy(G),
        xiao=xiao_proxy(G, prof=prof),
    )
    if include_gao:
        m['gao'] = gao_structure_entropy(G)
    return m
