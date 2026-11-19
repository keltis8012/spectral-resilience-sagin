# -*- coding: utf-8 -*-
"""profiles.py -- failure profiles for the connectivity functional.

Definitions (frozen in the theory document)
-------------------------------------------
Phi-B: Phi(G) = size of the giant connected component (absolute node count).
Failure profile on the grid k = 0..N:   rho(k/N) = min_{|S|=k} Phi(G-S) / N.

Three removal protocols are exposed, with a single API:

* exact_profile_gcc(n, edges)      -- exact rho for N <= 24 (branch and bound,
                                      tree dynamic programme for forests, plus
                                      closed forms for complete graphs).
* adaptive_gcc_profile(n, edges)   -- myopic-adaptive (worst-case-at-each-step)
                                      removal: at every step the node whose
                                      deletion minimises the resulting GCC is
                                      removed.  Exact per step, tie broken by
                                      the smallest node index; it is an upper
                                      bound on the exact profile.
* static_gcc_profile(n, edges, order) -- removal in a fixed order (degree,
                                      betweenness, random); the pointwise
                                      minimum of several such profiles is the
                                      "best-of-k" adversary used for the
                                      large-scale approximation.

All profile arrays returned by this module are ABSOLUTE GCC counts
(length n+1, index k = number of deleted nodes); divide by the initial GCC
(the value at k=0) to obtain rho.  Every realised profile satisfies rho(0)=1
and rho(1)=0, i.e. it lies in the realisation set P0 of the theory document
(the wider cone P only drops the right-endpoint condition).
"""
from __future__ import annotations

import math
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import tle_graph  # noqa: E402


class _Timeout(Exception):
    pass


# ------------------------------------------------------------ adjacency lists
def adj_lists(n, edges):
    adj = [[] for _ in range(n)]
    for u, v in np.asarray(edges, dtype=np.int64).reshape(-1, 2):
        adj[int(u)].append(int(v))
        adj[int(v)].append(int(u))
    return adj


def adj_masks(n, edges):
    masks = [0] * n
    for u, v in np.asarray(edges, dtype=np.int64).reshape(-1, 2):
        u, v = int(u), int(v)
        masks[u] |= 1 << v
        masks[v] |= 1 << u
    return masks


# --------------------------------------------------------- generic primitives
def _components_from_alive(alive, adj):
    """Connected components of the induced subgraph on the alive node list."""
    alive_set = set(alive)
    seen = set()
    comps = []
    for s in alive:
        if s in seen:
            continue
        comp = [s]
        seen.add(s)
        frontier = [s]
        while frontier:
            nxt = []
            for u in frontier:
                for w in adj[u]:
                    if w in alive_set and w not in seen:
                        seen.add(w)
                        comp.append(w)
                        nxt.append(w)
            frontier = nxt
        comps.append(comp)
    return comps


def _gcc_of_alive(alive, adj):
    if not alive:
        return []
    comps = _components_from_alive(alive, adj)
    return max(comps, key=len)


def _best_vertex_in_connected(comp, adj):
    """Vertex of a connected component whose removal leaves the largest part
    as small as possible.  Returns (vertex, max_part_size).

    One iterative Tarjan DFS.  low-link values are updated *during* the
    traversal (a visited non-parent neighbour is necessarily an ancestor in an
    undirected DFS), which is required for correctness: updating low-links
    afterwards misses back edges that skip a generation and over-estimates the
    largest surviving component.
    """
    compset = set(comp)
    m = len(comp)
    if m == 1:
        return comp[0], 0
    disc = {}
    low = {}
    parent = {}
    size = {}
    max_after = {}
    order = []
    root = comp[0]
    disc[root] = 0
    low[root] = 0
    parent[root] = -1
    order.append(root)
    timer = 1
    stack = [(root, iter(adj[root]))]
    while stack:
        u, it = stack[-1]
        advanced = False
        for w in it:
            if w not in compset:
                continue
            if w not in disc:
                disc[w] = timer
                low[w] = timer
                timer += 1
                parent[w] = u
                order.append(w)
                stack.append((w, iter(adj[w])))
                advanced = True
                break
            if w != parent[u] and disc[w] < low[u]:
                low[u] = disc[w]
        if not advanced:
            stack.pop()
            pu = parent[u]
            if pu != -1 and low[u] < low[pu]:
                low[pu] = low[u]
    for u in reversed(order):
        s = 1
        for w in adj[u]:
            if parent.get(w) == u:
                s += size[w]
        size[u] = s
    for u in comp:
        # components after deleting u: the detached child subtrees plus one
        # "remainder" component = everything above u together with the child
        # subtrees that stay attached through a back edge
        detached = []
        attached = 0
        for w in adj[u]:
            if parent.get(w) == u:
                if low[w] >= disc[u]:
                    detached.append(size[w])
                else:
                    attached += size[w]
        rest = attached + (0 if parent[u] == -1 else m - size[u])
        parts = detached + ([rest] if rest > 0 else [])
        max_after[u] = max(parts) if parts else m - 1
    best_v = min(comp, key=lambda u: (max_after[u], u))
    return best_v, max_after[best_v]


def _reference_adaptive_gcc_profile(n, edges):
    """Naive myopic reference (O(N^3)) used only to unit-test the fast path."""
    adj = adj_lists(n, edges)
    alive = list(range(n))
    prof = np.zeros(n + 1)
    if n == 0:
        return prof
    gcc = _gcc_of_alive(alive, adj)
    prof[0] = len(gcc)
    k = 0
    while gcc and alive:
        best_v, best_val = None, None
        for v in list(alive):
            trial = [u for u in alive if u != v]
            val = len(_gcc_of_alive(trial, adj)) if trial else 0
            if best_val is None or val < best_val or (val == best_val and v < best_v):
                best_val, best_v = val, v
        alive.remove(best_v)
        k += 1
        gcc = _gcc_of_alive(alive, adj)
        prof[k] = len(gcc)
    return prof


# ---------------------------------------------------- adaptive myopic profile
def adaptive_gcc_profile(n, edges, max_steps=None):
    """Myopic-adaptive worst-case removal for the GCC functional.

    At each step the vertex of the current giant component whose deletion
    leaves the smallest largest component is removed (ties: smallest index).
    Vertices outside the giant component are never removed while it is
    non-empty, because deleting one leaves the GCC unchanged and is therefore
    dominated.  Once the GCC is empty every remaining deletion gives rho = 0,
    so the tail of the profile is filled with zeros.

    Returns (profile_abs (n+1,), info dict).
    """
    adj = adj_lists(n, edges)
    alive = list(range(n))
    prof = np.zeros(n + 1)
    if n == 0:
        return prof, dict(steps=0, tie_breaks=0)
    gcc = _gcc_of_alive(alive, adj)
    prof[0] = len(gcc)
    k = 0
    steps_log = []
    max_steps = n if max_steps is None else min(max_steps, n)
    while gcc and k < max_steps:
        n_comp = len(gcc)
        v, after = _best_vertex_in_connected(gcc, adj)
        steps_log.append((k + 1, v, n_comp, after))
        alive.remove(v)
        k += 1
        gcc = _gcc_of_alive(alive, adj)
        prof[k] = len(gcc)
    return prof, dict(steps=k, deletion_log=steps_log)


# ------------------------------------------------------ static-order profiles
def static_gcc_profile(n, edges, order):
    """Failure profile for a fixed removal order (absolute GCC counts)."""
    adj = adj_lists(n, edges)
    alive = list(range(n))
    prof = np.zeros(n + 1)
    gcc = _gcc_of_alive(alive, adj)
    prof[0] = len(gcc)
    k = 0
    for v in order:
        v = int(v)
        if v not in alive:
            continue
        in_gcc = v in gcc
        alive.remove(v)
        k += 1
        if in_gcc:
            gcc = _gcc_of_alive(alive, adj)
        prof[k] = len(gcc)
        if not alive:
            break
    return prof


def order_degree(n, edges):
    adj = adj_lists(n, edges)
    return sorted(range(n), key=lambda v: (-len(adj[v]), v))


def order_random(n, seed=0):
    rng = np.random.default_rng(seed)
    return [int(x) for x in rng.permutation(n)]


def order_betweenness(n, edges, k_samples=None, seed=0):
    """Betweenness order; k_samples < n selects the standard k-source estimate."""
    import networkx as nx
    G = tle_graph.graph_nx(n, edges)
    if k_samples is None or k_samples >= n:
        bc = nx.betweenness_centrality(G, normalized=False)
    else:
        bc = nx.betweenness_centrality(G, k=int(k_samples), seed=seed, normalized=False)
    return sorted(range(n), key=lambda v: (-bc[v], v))


def best_of(profiles):
    """Pointwise minimum of several absolute-count profiles."""
    return np.min(np.vstack([np.asarray(p, dtype=float) for p in profiles]), axis=0)


# ------------------------------------------------------- additive functional
def additive_profile(weights):
    """Exact failure profile for Phi-A (additive capability), absolute counts.

    Phi(G-S) = sum of surviving weights, so the worst case deletes the largest
    weights first: profile[k] = 1 - (sum of k largest weights) / total.  The
    returned array is normalised (rho values), not absolute counts.
    """
    w = np.sort(np.asarray(weights, dtype=float))[::-1]
    c = np.concatenate([[0.0], np.cumsum(w)])
    return 1.0 - c / c[-1]


# ------------------------------------------------------------- T6 lower bound
def bracket_lower_counts(n, degrees):
    """T6 bracket L_k in absolute node counts (0 for k = 0)."""
    ext = np.sort(np.asarray(degrees, dtype=float) - 1.0)[::-1]
    cum = np.concatenate([[0.0], np.cumsum(ext)])
    L = np.zeros(n + 1)
    for k in range(1, n + 1):
        den = 1.0 + cum[k]
        L[k] = (n - k) / den if den > 0 else 0.0
    return L


# --------------------------------------------------------------- exact profile
def _is_complete(n, edges):
    return len(edges) == n * (n - 1) // 2


def _forest_parents(n, edges):
    """Return parent array (roots = -1) if the graph is a forest, else None."""
    if len(edges) > n - 1:
        return None
    adj = adj_lists(n, edges)
    parent = [-2] * n
    roots = []
    for s in range(n):
        if parent[s] != -2:
            continue
        parent[s] = -1
        roots.append(s)
        stack = [s]
        while stack:
            u = stack.pop()
            for w in adj[u]:
                if parent[w] == -2:
                    parent[w] = u
                    stack.append(w)
                elif parent[u] != w:
                    return None                     # cycle
    return parent, roots, adj


def _tree_dp_min_deletions(n, adj, parent, roots, m):
    """Min vertex deletions so that every component has at most m nodes."""
    INF = 10 ** 9
    children = [[] for _ in range(n)]
    for v in range(n):
        if parent[v] >= 0:
            children[parent[v]].append(v)
    order = []
    stack = list(roots)
    while stack:
        u = stack.pop()
        order.append(u)
        stack.extend(children[u])
    dp = [None] * n
    for u in reversed(order):
        cur = {1: 0}                                  # u alive, open part size 1
        for c in children[u]:
            cdp = dp[c]
            new = {}
            for s, cost in cur.items():
                for sc, ccost in cdp.items():
                    tot = cost + ccost
                    if sc == 0:                        # child deleted
                        key = s
                        if tot < new.get(key, INF):
                            new[key] = tot
                    else:
                        if sc <= m:                    # cannot happen for open parts
                            pass
                        if s + sc <= m:                # join
                            key = s + sc
                            if tot < new.get(key, INF):
                                new[key] = tot
            cur = new
            if not cur:
                break
        # option: delete u itself
        bestdel = min((dp[c][0] for c in children[u]), default=0)
        cur[0] = min(cur.get(0, INF), 1 + sum(min(dp[c].values()) for c in children[u]))
        dp[u] = cur
    return min(min(dp[r].values()) for r in roots)


def _mask_components(alive, masks):
    """Connected components of a 24-bit node mask (list of masks)."""
    comps = []
    rem = alive
    while rem:
        seed = rem & -rem
        comp = seed
        frontier = seed
        while frontier:
            nb = 0
            f = frontier
            while f:
                b = f & -f
                nb |= masks[b.bit_length() - 1]
                f ^= b
            new = nb & alive & ~comp
            if not new:
                break
            comp |= new
            frontier = new
        comps.append(comp)
        rem &= ~comp
    return comps


def _connected_subset(C, masks, size):
    """Deterministic connected subset of C with the requested size (BFS order)."""
    start = max((i for i in range(64) if (C >> i) & 1),
                key=lambda i: (masks[i] & C).bit_count())
    seen = (1 << start)
    order = [start]
    frontier = [start]
    while len(order) < size and frontier:
        nxt = []
        for u in frontier:
            nb = masks[u] & C & ~seen
            while nb and len(order) < size:
                b = nb & -nb
                i = b.bit_length() - 1
                nb ^= b
                seen |= b
                order.append(i)
                nxt.append(i)
        frontier = nxt
    return order


def _min_deletions_budget_masks(masks, n, m, ub=None, deadline=None):
    """Minimum vertex deletions so that every component has at most m nodes.

    Branch and bound on the budgeted max-component problem.  Branching uses a
    connected (m+1)-subset T of a violating component: every feasible deletion
    set must hit T, so branching over the vertices of T is complete.  The
    lower bound (component_lb) is the *counting* bound: a component of size s
    needs at least the smallest d with s - d <= m (1 + sum of its d largest
    (deg_C - 1)), because deleting d vertices leaves at most 1 + sum(deg-1)
    components each of size <= m.  This is a proven lower bound (it does not
    assume the deleted vertices are independent); ub is an admissible upper
    bound on the answer (a previously computed f(m') with m' <= m).
    """
    if m >= n:
        return 0
    best = n if ub is None else int(ub)
    full = (1 << n) - 1

    def component_lb(C):
        """Necessary deletions inside connected C to bring it to max comp <= m.

        Uses the counting inequality #components(C - S) <= 1 + sum_{v in S}
        (deg_C(v) - 1), hence s - d <= m (1 + sum of the d largest (deg_C - 1)).
        """
        s = C.bit_count()
        degs = sorted(((masks[v] & C).bit_count() for v in range(n) if (C >> v) & 1),
                      reverse=True)
        ext = [d - 1 for d in degs]
        cum = 0
        for d in range(1, s - m + 1):
            cum += ext[d - 1]
            if s - d <= m * (1 + cum):
                return d
        return s - m

    def rec(alive, deleted):
        nonlocal best
        if deadline is not None and time.perf_counter() > deadline:
            raise _Timeout
        comps = _mask_components(alive, masks)
        big = [c for c in comps if c.bit_count() > m]
        if not big:
            if deleted < best:
                best = deleted
            return
        lb = deleted
        for c in big:
            lb += component_lb(c)
        if lb >= best:
            return
        C = max(big, key=int.bit_count)
        T = _connected_subset(C, masks, min(m + 1, n, C.bit_count()))
        for i in T:
            if deleted + 1 >= best:
                break
            rec(alive & ~(1 << i), deleted + 1)

    rec(full, 0)
    return best


def _greedy_budget_solution(masks, n, m):
    """Quick feasible deletion count for budget m (greedy component reduction)."""
    alive = (1 << n) - 1
    deleted = 0
    for _ in range(n):
        comps = _mask_components(alive, masks)
        big = [c for c in comps if c.bit_count() > m]
        if not big:
            return deleted
        C = max(big, key=int.bit_count)
        best_i, best_val = None, None
        cc = C
        while cc:
            b = cc & -cc
            i = b.bit_length() - 1
            cc ^= b
            nxt = _mask_components(alive & ~(1 << i), masks)
            val = max((c.bit_count() for c in nxt), default=0)
            if best_val is None or val < best_val:
                best_val, best_i = val, i
        alive &= ~(1 << best_i)
        deleted += 1
    return deleted


def exact_profile_gcc(n, edges, time_limit=900.0):
    """Exact worst-case GCC profile for N <= 24.

    Returns (profile_abs float array length n+1, info dict).  The profile is
    recovered from f(m) = min deletions with every component <= m:
        profile[k] = min{ m : f(m) <= k }.
    Closed form for complete graphs, tree dynamic programme for forests, and a
    budgeted branch and bound otherwise.  The solution set of budget m-1 is
    feasible for budget m, so f is computed for increasing m with the previous
    value as the initial incumbent.
    """
    t0 = time.perf_counter()
    prof = np.zeros(n + 1)
    info = dict(method=None, n=n, edges=int(len(edges)), seconds=0.0)
    if n == 0:
        return prof, info
    if _is_complete(n, edges):
        prof = np.maximum(n - np.arange(n + 1), 0).astype(float)
        info.update(method="complete", seconds=time.perf_counter() - t0)
        return prof, info

    forest = _forest_parents(n, edges)
    f = np.full(n + 1, np.inf)
    f[0] = n
    f[n] = 0
    deadline = None if time_limit is None else t0 + time_limit
    if forest is not None:
        parent, roots, adj = forest
        for m in range(1, n):
            f[m] = _tree_dp_min_deletions(n, adj, parent, roots, m)
        info["method"] = "tree_dp"
    else:
        masks = adj_masks(n, edges)
        ub = None
        for m in range(1, n):
            if ub is None:
                ub = _greedy_budget_solution(masks, n, m)
            f[m] = _min_deletions_budget_masks(masks, n, m, ub=int(ub), deadline=deadline)
            ub = min(int(f[m]), int(ub))
        info["method"] = "branch_and_bound"
    prof = np.zeros(n + 1)
    for k in range(n + 1):
        ok = np.where(f <= k + 1e-9)[0]
        prof[k] = float(ok.min()) if ok.size else 0.0
    info["seconds"] = time.perf_counter() - t0
    info["f_table"] = [int(v) if np.isfinite(v) else None for v in f]
    return prof, info


# ------------------------------------------------------------- brute force
def brute_force_profile(n, edges, max_n=12):
    """Exhaustive profile (absolute counts); for unit tests with small N."""
    if n > max_n:
        raise ValueError("brute force is exponential; n <= 12")
    import itertools
    adj = adj_lists(n, edges)
    best = {k: n + 1 for k in range(n + 1)}
    all_nodes = list(range(n))
    for k in range(n + 1):
        for S in itertools.combinations(all_nodes, k):
            alive = [v for v in all_nodes if v not in S]
            g = len(_gcc_of_alive(alive, adj)) if alive else 0
            if g < best[k]:
                best[k] = g
    return np.array([best[k] for k in range(n + 1)], dtype=float)


# --------------------------------------------------------------- utilities
def profile_to_rho(prof_abs, n):
    return np.asarray(prof_abs, dtype=float) / float(n)


def degrees(n, edges):
    d = np.zeros(n, dtype=int)
    for u, v in np.asarray(edges, dtype=np.int64).reshape(-1, 2):
        d[int(u)] += 1
        d[int(v)] += 1
    return d
