# -*- coding: utf-8 -*-
"""E8 -- capacity functional and real-threat safety margins.

Part 1  service level on the three-layer SAGIN: Phi_dem with max-min fair
        rates, 10 demand-vector draws, cluster bootstrap CI of epsilon_dem.
Part 2  Iridium-24 under three threat modes (debris cloud, hub strike, random).
Part 3  Starlink 49-satellite storm batch (altitude-correlated loss).
Part 4  safety-margin table T7 data.

All graphs are rebuilt from the released TLE snapshot at the fixed research
epoch.  Iridium uses 4200 km links (the released running-instance threshold);
the Starlink storm batch uses 1500 km.
Outputs: outputs/apps/e8_*.csv, e8_summary.json
"""
import os
import sys
import time
import numpy as np
import networkx as nx
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import apps_common as C
import sagin as S

T0 = time.time()
P_GCC = C.phi_gcc


def build_from_prefix(name, limit, thr):
    """Graph from the first 'limit' TLE entries at threshold 'thr' km."""
    from sgp4.api import Satrec
    sats = C.load_tles(name, limit=limit)
    jd, fr = C.epoch_jd()
    pos, keep = [], []
    for k, (_, l1, l2) in enumerate(sats):
        e, r, _ = Satrec.twoline2rv(l1, l2).sgp4(jd, fr)
        if e == 0:
            pos.append(np.asarray(r, float))
            keep.append(k)
    P = np.asarray(pos)
    G = nx.Graph()
    G.add_nodes_from(keep)
    for a, b in sorted(cKDTree(P).query_pairs(thr)):
        G.add_edge(keep[a], keep[b])
    return G, P, keep


def part1(designs, n_draws=10):
    rows = []
    for tag, G in designs.items():
        N = G.number_of_nodes()
        # demand scale is anchored to the baseline single-pair max-flow values:
        # base demand = 0.7 x median max-flow, then a random demand vector per
        # draw (u_j ~ U(0.5, 1.5)).  This is the protocol that makes the
        # functional capacity-limited rather than trivially satisfiable.
        # a demand scenario = an OD-pair draw AND a demand-vector draw; both are
        # resampled, so the cluster bootstrap reflects demand uncertainty of the
        # whole service pattern rather than of the magnitudes alone
        scenarios = []
        for di in range(n_draws):
            pairs_i, _ = S.demand_sets(G, n_pairs=10, n_draws=1, seed=7 + 100 * di, d0=1.0)
            flows = []
            for (s, t) in pairs_i:
                try:
                    flows.append(float(nx.maximum_flow(G, s, t, capacity='cap')[0]))
                except nx.NetworkXError:
                    flows.append(0.0)
            d0 = 0.7 * float(np.median(flows))
            rng = np.random.default_rng(11 + 100 * di)
            dem = np.clip(rng.uniform(0.5, 1.5, len(pairs_i)) * d0, 1.0, None)
            scenarios.append((pairs_i, dem))
        print(f"  [{tag}] {n_draws} demand scenarios (OD pairs + magnitudes resampled), "
              f"mean sum d={np.mean([d.sum() for _, d in scenarios]):.1f}")
        prof_topo = C.profile_myopic_adaptive(G)
        eps_topo = C.eps_uniform(prof_topo)
        eps_list, phi0_list, ratio_list, profs = [], [], [], []
        for di, (pairs, dem) in enumerate(scenarios):
            t = time.time()
            prof = S.profile_dem(G, pairs, dem)
            eps_list.append(C.eps_uniform(prof))
            phi0_list.append(S.phi_dem(G, pairs, dem))
            ratio_list.append(S.phi_mf_proxy(G, pairs, dem) / max(phi0_list[-1], 1e-9))
            profs.append(prof)
            print(f"  [{tag}] draw {di}: eps_dem={eps_list[-1]:.4f} "
                  f"phi0={phi0_list[-1]:.1f} mf/dem={ratio_list[-1]:.3f} "
                  f"({time.time()-t:.1f}s)")
        mean, lo, hi = C.cluster_bootstrap_ci(eps_list)
        print(f"  [{tag}] eps_dem mean={mean:.4f} CI=({lo:.4f},{hi:.4f}) "
              f"draw range=({min(eps_list):.4f},{max(eps_list):.4f})")
        prof_mean = np.mean(np.vstack(profs), axis=0)
        rows.append([tag, N, n_draws, eps_topo, mean, lo, hi,
                     float(np.min(eps_list)), float(np.max(eps_list)),
                     float(np.mean(phi0_list)), float(np.mean(ratio_list))])
        C.write_csv(os.path.join(C.OUT_DIR, 'e8_dem_profiles_%s.csv' % tag),
                    ['q', 'rho_mean_dem', 'rho_topo'],
                    [[k / N, float(prof_mean[k]), float(prof_topo[k])] for k in range(N + 1)])
    C.write_csv(os.path.join(C.OUT_DIR, 'e8_phi_dem.csv'),
                ['design', 'N', 'n_draws', 'eps_topological', 'eps_dem_mean',
                 'ci_lo', 'ci_hi', 'eps_dem_min', 'eps_dem_max',
                 'phi0_mean', 'mf_over_dem_ratio'], rows)
    return rows


def debris_cloud_order(G, seed_node=0, n_cloud=5, seed=0):
    from collections import deque
    order, vis = [], {seed_node}
    q = deque([seed_node])
    while q and len(order) < n_cloud:
        v = q.popleft()
        order.append(v)
        for u in G.neighbors(v):
            if u not in vis and len(order) < n_cloud:
                vis.add(u)
                q.append(u)
    rest = [v for v in G.nodes() if v not in set(order)]
    rng = np.random.default_rng(seed)
    rng.shuffle(rest)
    return order + rest


def random_mean_profile(G, n_seed=3, seed=42):
    rng = np.random.default_rng(seed)
    N = G.number_of_nodes()
    acc = np.zeros(N + 1)
    for _ in range(n_seed):
        order = list(G.nodes())
        rng.shuffle(order)
        acc += C.profile_attack_order(G, order)
    return acc / n_seed


def part2_iridium():
    G, P, keep = build_from_prefix('iridium', 24, 4200.0)
    N = G.number_of_nodes()
    assert nx.is_connected(G), 'Iridium-24 prefix must be connected at 4200 km'
    bc = nx.betweenness_centrality(G)
    hub_order = sorted(G.nodes(), key=lambda v: (-bc[v], v))
    profs = {}
    profs.update(C.profile_envelope_variants(G))
    profs.update({
        'hub': C.profile_attack_order(G, hub_order),
        'debris': C.profile_attack_order(G, debris_cloud_order(G, 0, 5, seed=0)),
        'random': random_mean_profile(G, n_seed=3, seed=42),
    })
    eps = {k: C.eps_uniform(p) for k, p in profs.items()}
    rows = []
    events = {'debris': 5, 'hub': 3, 'random': 3}
    for k, prof in profs.items():
        rows.append(['Iridium-24', k, N, eps[k],
                     eps[k] / eps['envelope_best_of_variants'] - 1.0,
                     float(prof[events.get(k, 3)]),
                     events.get(k, 3) / N if k in events else np.nan])
        C.write_csv(os.path.join(C.OUT_DIR, 'e8_iridium24_%s.csv' % k),
                    ['q', 'retention'], [[i / N, float(prof[i])] for i in range(N + 1)])
    print('  Iridium-24:', {k: round(v, 4) for k, v in eps.items()})
    return rows, eps, profs


def part3_starlink():
    from sgp4.api import Satrec
    sats = C.load_tles('starlink', limit=300)
    jd, fr = C.epoch_jd()
    cand = []
    for i, (_, l1, l2) in enumerate(sats):
        e, r, _ = Satrec.twoline2rv(l1, l2).sgp4(jd, fr)
        if e == 0:
            cand.append((float(np.linalg.norm(r) - 6378.137), i))
    cand.sort()
    batch = [sats[i] for _, i in cand[:49]]
    pos, alts = [], []
    for _, l1, l2 in batch:
        e, r, _ = Satrec.twoline2rv(l1, l2).sgp4(jd, fr)
        pos.append(np.asarray(r, float))
        alts.append(float(np.linalg.norm(r) - 6378.137))
    pos = np.asarray(pos)
    alts = np.asarray(alts)
    G = nx.Graph()
    G.add_nodes_from(range(len(pos)))
    for a, b in cKDTree(pos).query_pairs(1500.0):
        G.add_edge(a, b)
    N = G.number_of_nodes()
    storm_order = [int(i) for i in np.argsort(alts)]
    profs = {}
    profs.update(C.profile_envelope_variants(G))
    profs.update({
        'storm': C.profile_attack_order(G, storm_order),
        'random': random_mean_profile(G, n_seed=3, seed=2022),
    })
    eps = {k: C.eps_uniform(p) for k, p in profs.items()}
    rows = []
    q_event = 40.0 / N
    for k, prof in profs.items():
        rows.append(['Starlink-49-batch', k, N, eps[k],
                     eps[k] / eps['envelope_best_of_variants'] - 1.0,
                     float(prof[40]), q_event])
        C.write_csv(os.path.join(C.OUT_DIR, 'e8_starlink49_%s.csv' % k),
                    ['q', 'retention'], [[i / N, float(prof[i])] for i in range(N + 1)])
    print('  Starlink-49:', {k: round(v, 4) for k, v in eps.items()},
          'alt-range %.0f-%.0f km' % (alts.min(), alts.max()),
          'GCC0=%.0f' % P_GCC(G))
    return rows, eps, profs


def main():
    print('=== Part 1: Phi_dem on three-layer SAGIN ===')
    designs = {}
    for n_u in (6, 12, 24):
        designs['SAGIN_%d' % n_u] = S.build_sagin(n_u)
    rows1 = part1(designs)

    print('\n=== Part 2: Iridium-24 threats ===')
    rows2, eps2, profs2 = part2_iridium()

    print('\n=== Part 3: Starlink 49-satellite storm batch ===')
    rows3, eps3, profs3 = part3_starlink()

    print('\n=== Part 4: safety-margin table T7 ===')
    rows = []
    for r in rows2 + rows3:
        net, scen, N, ep, margin, ret, qev = r
        ref = profs2 if net == 'Iridium-24' else profs3
        eps_env = C.eps_uniform(ref['envelope_best_of_variants'])
        eps_label = C.eps_uniform(ref['greedy_label'])
        rows.append([net, scen, N, round(ep, 4), round(ep / eps_env - 1.0, 4),
                     round(ep / eps_label - 1.0, 4),
                     round(ret, 4), (None if not np.isfinite(qev) else round(qev, 4))])
    C.write_csv(os.path.join(C.OUT_DIR, 'e8_t7_safety_margin.csv'),
                ['network', 'scenario', 'N', 'epsilon', 'margin_vs_best_envelope',
                 'margin_vs_single_greedy', 'retention_at_event', 'event_q'], rows)
    print(f"{'network':<18}{'scenario':<34}{'N':>4}{'eps':>8}{'m_env':>8}{'m_grd':>8}"
          f"{'ret@q':>8}{'q_ev':>7}")
    for r in rows:
        print(f"{r[0]:<18}{r[1]:<34}{r[2]:>4}{r[3]:>8.4f}{r[4]:>8.3f}{r[5]:>8.3f}{r[6]:>8.3f}"
              + (f"{r[7]:>7.3f}" if r[7] is not None else f"{'-':>7}"))

    meta = C.run_meta(__file__, T0, dict(
        iridium_link_km=4200.0, starlink_batch_link_km=1500.0,
        demand_draws=10,
        source='all graphs rebuilt from released TLE at epoch 2026-08-10T06:00Z'))
    C.write_json(os.path.join(C.OUT_DIR, 'e8_summary.json'), meta)
    print('E8 runtime %.1f s' % (time.time() - T0))


if __name__ == '__main__':
    main()
