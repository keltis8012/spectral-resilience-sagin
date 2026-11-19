# -*- coding: utf-8 -*-
"""E7 -- decision experiments on the three-layer SAGIN designs.

Part A (P2, redundancy purchase under a budget):
  three designs SAGIN3(80, n_u, 12), n_u in {6, 12, 24} -> N = 98, 104, 116.
  For a price ratio p = c/v and survival threshold kappa = 1 - p, the P2 rule is
  r*(kappa) = 1 - q_kappa with optimal interval [1-q2, 1-q1].  Compared rules:
    ours (quantile), saturation delta = 1%, 5%, fixed r in {.25,.5,.75,1},
    uniform-random r (10 seeds), and the oracle argmax of v eps - c r.
  Metrics: epsilon, net benefit eps - p r, absolute and relative regret.

Part B (empirical allocation, NOT the P2 theorem):
  protection budget lambda in {0.1, 0.2, 0.3} of the node set; protected nodes
  cannot be removed: rho_P(q) = min_{|S|=qN} Phi(G-(S minus P))/Phi(G).
  Strategies: ours-profile-greedy, degree, betweenness, capability, random,
  Schneider first-removal ranking, global-efficiency ranking, oracle.
  Metrics: epsilon_P under three spectra, regret vs the best computable oracle.

Outputs: outputs/apps/e7_*.csv, outputs/apps/e7_summary.json
"""
import os
import sys
import time
import itertools
import numpy as np
import networkx as nx

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import apps_common as C
import sagin as S

T0 = time.time()
KAPPA = [0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95]
DESIGN_NU = [6, 12, 24]
LAMBDAS = [0.1, 0.2, 0.3]
P_GCC = C.phi_gcc

SPECTRA = {
    'uniform': None,
    'linear_decay': lambda q: 2.0 * (1.0 - q),
    'convex_decay': lambda q: 3.0 * (1.0 - q) ** 2,
}


def _engine(G, engine=None):
    return engine if engine is not None else C.MaskEngine(G)


def attack_order_restricted(G, P, engine=None, tie='degree', bc=None):
    """Myopic worst-case removal order over the unprotected set V minus P.

    Protected nodes stay in the graph (they are immune, not deleted), so the
    component count is always evaluated on the graph that still contains P.
    """
    E = _engine(G, engine)
    alive = E.full                      # graph state (protected nodes included)
    cand = E.full
    for v in P:
        cand &= ~E.bits[E.idx[v]]       # attackable set
    deg = dict(G.degree())
    order = []
    while cand:
        best_v, best = None, None
        rem = cand
        while rem:
            b = rem & -rem
            rem ^= b
            i = b.bit_length() - 1
            v = E.nodes[i]
            val = E.gcc(alive & ~E.bits[i])
            if tie == 'degree':
                key = (val, -deg[v], str(v))
            elif tie == 'betweenness' and bc is not None:
                key = (val, -bc[v], str(v))
            else:
                key = (val, str(v))
            if best is None or key < best:
                best, best_v = key, v
        order.append(best_v)
        alive &= ~E.bits[E.idx[best_v]]
        cand &= ~E.bits[E.idx[best_v]]
    return order


def _profile_protected_one(G, P, E, order):
    N = E.N
    phi0 = E.phi0
    alive = E.full
    cand = E.full
    for v in P:
        cand &= ~E.bits[E.idx[v]]
    n_allowed = cand.bit_count()
    vals = [1.0]
    for v in order:
        alive &= ~E.bits[E.idx[v]]
        vals.append(E.gcc(alive) / phi0 if phi0 > 0 else 0.0)
    prof = np.zeros(N + 1)
    for k in range(N + 1):
        prof[k] = vals[k] if k <= n_allowed else vals[-1]
    prof[0] = 1.0
    return prof


def profile_protected(G, P, engine=None, order=None):
    """Failure profile rho_P(q) = min_{|S|=qN} Phi(G-(S minus P))/Phi(G).

    Removals are chosen only from V minus P, while the protected nodes remain
    part of the graph; for q > |V minus P|/N the profile plateaus at
    Phi(G(P))/Phi(G).  A single myopic order is a noisy estimator of the
    protected profile, so the returned profile is the pointwise minimum over
    two feasible myopic orders (degree-tie and label-tie); both are valid
    upper bounds on the exact worst-case profile, hence so is their minimum.
    """
    E = _engine(G, engine)
    if order is not None:
        return _profile_protected_one(G, P, E, order)
    out = []
    for tie in ('degree', 'label'):
        o = attack_order_restricted(G, P, engine=E, tie=tie)
        out.append(_profile_protected_one(G, P, E, o))
    return np.minimum(out[0], out[1])


def eps_set(prof):
    return {tag: (C.eps_uniform(prof) if fn is None else C.eps_phi(prof, fn))
            for tag, fn in SPECTRA.items()}


def strat_degree(G, p):
    return set(sorted(G.nodes(), key=lambda v: (-G.degree(v), v))[:p])


def strat_betweenness(G, p):
    bc = nx.betweenness_centrality(G)
    return set(sorted(G.nodes(), key=lambda v: (-bc[v], v))[:p])


def strat_capability(G, p):
    cap = {v: C.incident_capacity(G, v) for v in G.nodes()}
    return set(sorted(G.nodes(), key=lambda v: (-cap[v], v))[:p])


def strat_schneider(G, p):
    """Baseline-derived ranking: first-removal damage of the Schneider profile."""
    phi0 = P_GCC(G)
    dmg = {}
    for v in G.nodes():
        H = G.copy()
        H.remove_node(v)
        dmg[v] = phi0 - P_GCC(H)
    return set(sorted(G.nodes(), key=lambda v: (-dmg[v], v))[:p])


def strat_efficiency(G, p):
    """Baseline-derived ranking: drop of global efficiency upon removal."""
    n = G.number_of_nodes()

    def geff(H):
        if H.number_of_nodes() <= 1:
            return 0.0
        tot = 0.0
        for s in H:
            d = nx.single_source_shortest_path_length(H, s)
            tot += sum(1.0 / dist for dist in d.values() if dist > 0)
        return tot / (n * (n - 1))

    e0 = geff(G)
    dmg = {}
    for v in G.nodes():
        H = G.copy()
        H.remove_node(v)
        dmg[v] = e0 - geff(H)
    return set(sorted(G.nodes(), key=lambda v: (-dmg[v], v))[:p])


def strat_random(G, p, seed):
    rng = np.random.default_rng(seed)
    nodes = sorted(G.nodes(), key=lambda v: str(v))
    idx = rng.choice(len(nodes), size=p, replace=False)
    return set(nodes[int(i)] for i in idx)


def strat_ours(G, p, block=5, engine=None):
    """Profile-aware greedy (adaptive): repeatedly protect the node that the
    current worst-case attack would remove first, i.e. the node whose
    protection changes the adversarial order the most; recomputed every
    'block' protections."""
    E = _engine(G, engine)
    P = set()
    while len(P) < p:
        order = attack_order_restricted(G, P, engine=E)
        for v in order[:block]:
            if len(P) < p:
                P.add(v)
            else:
                break
    return P


def strat_oracle_exhaustive(G, p, spec='uniform', engine=None):
    """Global optimum of epsilon_P over all C(N,p) protection sets (small N)."""
    E = _engine(G, engine)
    best, best_set = -1.0, None
    for P in itertools.combinations(sorted(G.nodes(), key=lambda v: str(v)), p):
        prof = profile_protected(G, set(P), engine=E)
        val = C.eps_uniform(prof) if spec == 'uniform' else C.eps_phi(prof, SPECTRA[spec])
        if val > best:
            best, best_set = val, set(P)
    return best_set, best


def strat_oracle_greedy(G, p, shortlist=12, engine=None):
    """Oracle proxy for large graphs: greedy over a shortlist of candidates with
    full epsilon_P re-evaluation at every step."""
    E = _engine(G, engine)
    P = set()
    half = shortlist // 2
    base_nodes = sorted(G.nodes(), key=lambda v: (-G.degree(v), v))[:half]
    bc = nx.betweenness_centrality(G)
    base_nodes += sorted(G.nodes(), key=lambda v: (-bc[v], v))[:half]
    cand_pool = list(dict.fromkeys(base_nodes))
    while len(P) < p:
        best_v, best = None, -1.0
        for v in cand_pool:
            if v in P:
                continue
            val = C.eps_uniform(profile_protected(G, P | {v}, engine=E))
            if val > best:
                best, best_v = val, v
        if best_v is None:
            break
        P.add(best_v)
    return P


def part_a(designs):
    rstar_rows, sat_rows, bud_rows, prot_rows = [], [], [], []
    curves = []
    for tag, G in designs.items():
        N = G.number_of_nodes()
        prof = C.profile_myopic_adaptive(G)
        r_grid = np.linspace(0.0, 1.0, 4001)
        eps = np.array([C.eps_uniform(C.redundancy_profile(prof, r)) for r in r_grid])
        curves += [[tag, float(r), float(e)] for r, e in zip(r_grid, eps)]
        eps1 = eps[-1]
        print(f"  [{tag}] N={N} eps(0)={eps[0]:.4f} eps(1)={eps1:.4f} "
              f"(trapz check {C.eps_uniform(prof):.4f})")
        sat = {}
        for delta in (0.01, 0.05):
            target = eps[-1] - delta
            idx = np.nonzero(eps >= target)[0]
            rs = float(r_grid[idx[0]]) if len(idx) else 1.0
            kap = C.implied_kappa(prof, rs)
            sat[delta] = (rs, kap)
            sat_rows.append([tag, delta, rs,
                             float(C.eps_uniform(C.redundancy_profile(prof, rs))),
                             kap, 1.0 - kap])
        # protocol sensitivity of the saturation rule: ground stations immune
        # (the space+air attack protocol of the earlier capacity study)
        if tag.startswith('SAGIN'):
            E = C.MaskEngine(G)
            Pg = set(v for v in G.nodes() if G.nodes[v]['layer'] == 'ground')
            prot = profile_protected(G, Pg, engine=E)
            for delta in (0.01, 0.05):
                rs2 = C.rstar_saturation(prot, delta)
                kap2 = C.implied_kappa(prot, rs2)
                prot_rows.append([tag, 'space_air_attack', delta, rs2,
                                  float(C.eps_uniform(C.redundancy_profile(prot, rs2))),
                                  kap2, 1.0 - kap2, float(prot[-1])])
        for kappa in KAPPA:
            p = 1.0 - kappa
            lo, hi = C.optimum_interval(prof, kappa)
            assert 0.0 <= lo <= hi <= 1.0 + 1e-12, (tag, kappa, lo, hi)
            net = eps - p * r_grid
            i_or = int(np.argmax(net))
            r_or, eps_or, net_or = float(r_grid[i_or]), float(eps[i_or]), float(net[i_or])
            rstar_rows.append([tag, N, kappa, p, lo, hi, hi - lo,
                               sat[0.01][0], sat[0.05][0], sat[0.01][1], sat[0.05][1],
                               r_or, eps_or, net_or])

            def add(strategy, r):
                e = float(C.eps_uniform(C.redundancy_profile(prof, r)))
                nt = e - p * r
                bud_rows.append([tag, kappa, strategy, float(r), e, nt,
                                 net_or - nt, (net_or - nt) / max(eps_or, 1e-12)])

            add('ours_quantile', hi)
            add('saturation_1pct', sat[0.01][0])
            add('saturation_5pct', sat[0.05][0])
            for x in (0.25, 0.5, 0.75, 1.0):
                add('fixed_%d' % int(x * 100), x)
            rng = np.random.default_rng(12345)
            for sidx in range(10):
                add('random_%d' % sidx, float(rng.uniform(0.0, 1.0)))
            add('oracle', r_or)
    C.write_csv(os.path.join(C.OUT_DIR, 'e7_rstar.csv'),
                ['design', 'N', 'kappa', 'p_price', 'r_lo', 'r_hi', 'plateau_width',
                 'r_sat_1pct', 'r_sat_5pct', 'kappa_imp_1pct', 'kappa_imp_5pct',
                 'r_oracle', 'eps_oracle', 'net_oracle'], rstar_rows)
    C.write_csv(os.path.join(C.OUT_DIR, 'e7_saturation.csv'),
                ['design', 'delta', 'r_sat', 'eps_sat', 'kappa_imp', 'p_imp'], sat_rows)
    C.write_csv(os.path.join(C.OUT_DIR, 'e7_saturation_protocols.csv'),
                ['design', 'protocol', 'delta', 'r_sat', 'eps_sat', 'kappa_imp',
                 'p_imp', 'profile_end_value'], prot_rows)
    # plateau widths must be non-negative
    widths = [r[6] for r in rstar_rows]
    print('  plateau width range: %.4f - %.4f (negative count: %d)'
          % (min(widths), max(widths), sum(1 for w in widths if w < -1e-12)))
    C.write_csv(os.path.join(C.OUT_DIR, 'e7_budget_strategies.csv'),
                ['design', 'kappa', 'strategy', 'r', 'eps', 'net', 'regret_abs', 'regret_pct'],
                bud_rows)
    C.write_csv(os.path.join(C.OUT_DIR, 'e7_decision_curves.csv'),
                ['design', 'r', 'eps'], curves)
    return rstar_rows, sat_rows, bud_rows


def build_networks():
    nets = {}
    for name in C.CONSTELLATIONS:
        G = C.build_constellation(name)
        if nx.is_connected(G):
            nets[name] = G
    for n_u in DESIGN_NU:
        G = S.build_sagin(n_u)
        if nx.is_connected(G):
            nets['SAGIN_%d' % n_u] = G
    return nets


def part_b(nets):
    import math
    rows = []
    for tag, G in nets.items():
        N = G.number_of_nodes()
        if N < 4:
            continue
        fam = 'SAGIN3' if tag.startswith('SAGIN') else 'constellation'
        E = C.MaskEngine(G)
        for lam in LAMBDAS:
            p = max(1, int(round(lam * N)))
            eager = math.comb(N, p) if p <= N else 1
            base = {}
            base['degree'] = eps_set(profile_protected(G, strat_degree(G, p), engine=E))
            base['betweenness'] = eps_set(profile_protected(G, strat_betweenness(G, p), engine=E))
            base['capability'] = eps_set(profile_protected(G, strat_capability(G, p), engine=E))
            base['schneider'] = eps_set(profile_protected(G, strat_schneider(G, p), engine=E))
            base['efficiency'] = eps_set(profile_protected(G, strat_efficiency(G, p), engine=E))
            base['ours_profile_greedy'] = eps_set(
                profile_protected(G, strat_ours(G, p, engine=E), engine=E))
            rs = [eps_set(profile_protected(G, strat_random(G, p, seed=7000 + s), engine=E))
                  for s in range(10)]
            base['random'] = {k: float(np.mean([r[k] for r in rs])) for k in SPECTRA}
            oracle_type = 'none'
            if eager <= 5000:
                P_or, _ = strat_oracle_exhaustive(G, p, engine=E)
                base['oracle'] = eps_set(profile_protected(G, P_or, engine=E))
                oracle_type = 'exhaustive'
            elif fam == 'SAGIN3':
                P_or = strat_oracle_greedy(G, p, engine=E)
                base['oracle'] = eps_set(profile_protected(G, P_or, engine=E))
                oracle_type = 'greedy_shortlist12'
            best = max(v['uniform'] for k, v in base.items()
                       if k in ['degree', 'betweenness', 'capability', 'schneider',
                                'efficiency', 'ours_profile_greedy', 'random'])
            if oracle_type != 'none' and base['oracle']['uniform'] < best:
                # the proxy is only a computable reference; the best strategy is
                # never worse, so the reference is their maximum
                for k in SPECTRA:
                    base['oracle'][k] = max(base['oracle'][k], best)
                oracle_type = oracle_type + '+best_of_strategies'
            ref = base['oracle']['uniform'] if oracle_type != 'none' else float('nan')
            for strat, val in base.items():
                rows.append([tag, fam, N, lam, p, strat, oracle_type,
                             val['uniform'], val['linear_decay'], val['convex_decay'],
                             (ref - val['uniform']) if oracle_type != 'none' else float('nan'),
                             (best - val['uniform'])])
            print(f"  [{tag}] N={N} lam={lam} p={p} oracle={oracle_type} "
                  f"ours={base['ours_profile_greedy']['uniform']:.4f} "
                  f"deg={base['degree']['uniform']:.4f} best={best:.4f}"
                  + (f" or={base['oracle']['uniform']:.4f}" if 'oracle' in base else ''))
    C.write_csv(os.path.join(C.OUT_DIR, 'e7_protection.csv'),
                ['network', 'family', 'N', 'lambda', 'p_protected', 'strategy',
                 'oracle_type', 'eps_uniform', 'eps_linear', 'eps_convex',
                 'regret_vs_reference', 'regret_vs_best_strategy'], rows)
    # summary: win counts and mean regret by strategy
    import collections
    win = collections.Counter()
    reg = collections.defaultdict(list)
    for r in rows:
        if r[11] == 0.0:
            win[r[5]] += 1
        if r[10] == r[10]:
            reg[r[5]].append(r[10])
    print('  win counts (best computable):', dict(win))
    for k in sorted(reg):
        print('  mean regret %-22s %.4f' % (k, float(np.mean(reg[k]))))
    return rows


def main():
    part = sys.argv[1] if len(sys.argv) > 1 else 'all'
    print('=== E7 designs ===')
    designs = {}
    for n_u in DESIGN_NU:
        G = S.build_sagin(n_u)
        designs['SAGIN_%d' % n_u] = G
        print(f"  SAGIN_{n_u}: N={G.number_of_nodes()} E={G.number_of_edges()} "
              f"layers={S.layer_counts(G)} connected={nx.is_connected(G)}")
    C.write_csv(os.path.join(C.OUT_DIR, 'e7_designs.csv'),
                ['design', 'n_u', 'N', 'E', 'n_space', 'n_air', 'n_ground',
                 'Delta', 'rho1', 'connected'],
                [[tag, n_u, G.number_of_nodes(), G.number_of_edges(),
                  S.layer_counts(G)['space'], S.layer_counts(G)['air'],
                  S.layer_counts(G)['ground'],
                  int(max(d for _, d in G.degree())),
                  round(min(P_GCC(G.subgraph([u for u in G if u != v]))
                            for v in G.nodes()) / P_GCC(G), 4),
                  bool(nx.is_connected(G))]
                 for (tag, G), n_u in zip(designs.items(), DESIGN_NU)])

    if part in ('all', 'a'):
        print('\n=== Part A: redundancy decision rules ===')
        part_a(designs)

    if part in ('all', 'b'):
        print('\n=== Part B: node protection ===')
        nets = build_networks()
        print(f"  networks: {len(nets)}")
        part_b(nets)

    meta = C.run_meta(__file__, T0, dict(kappa_grid=KAPPA, lambdas=LAMBDAS,
                                         designs=['SAGIN3(80,%d,12)' % n for n in DESIGN_NU]))
    C.write_json(os.path.join(C.OUT_DIR, 'e7_summary.json'), meta)
    print('E7 runtime %.1f s' % (time.time() - T0))


if __name__ == '__main__':
    main()
