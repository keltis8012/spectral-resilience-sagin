# -*- coding: utf-8 -*-
"""E6 -- what the closed-form certificate actually captures.

Panel A (23 instances = 18 real constellations + 5 synthetic families):
  rho_1 Delta (theorem constant), integral L, integral rho, capture rate
  int L / int rho, bracket width, the pointwise identity check
  rho_1/L(1) = rho_1 N Delta/(N-1).
Panel B (N = 5..24 exact vs bracket):
  exact worst-case profile by bitmask enumeration (analytic closed forms for
  path/cycle/star/complete used both as data and as an enumeration check),
  myopic-adaptive feasible profile (upper end), T6 lower bound (lower end).

Every profile behind a reported epsilon is written to the CSVs below.
Outputs: outputs/apps/e6_*.csv, e6_summary.json
"""
import os
import sys
import time
import numpy as np
import networkx as nx

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import apps_common as C

T0 = time.time()

# ---------------------------------------------------------------------------
# analytic exact profiles (used for path/cycle/star/complete and as a check)
# ---------------------------------------------------------------------------
def analytic_exact(G):
    N = G.number_of_nodes()
    prof = np.ones(N + 1)
    prof[0] = 1.0
    if nx.is_isomorphic(G, nx.path_graph(N)):
        for k in range(1, N):
            prof[k] = int(np.ceil((N - k) / (k + 1.0))) / N
        prof[N] = 0.0
        return prof, 'path'
    if nx.is_isomorphic(G, nx.cycle_graph(N)):
        for k in range(1, N):
            prof[k] = int(np.ceil((N - k) / float(k))) / N
        prof[N] = 0.0
        return prof, 'cycle'
    degs = sorted(d for _, d in G.degree())
    if degs[-1] == N - 1 and degs[-2] == 1:
        # deleting the hub leaves N-1 isolated vertices; every further deletion
        # keeps the largest component at one vertex until the graph is empty
        for k in range(1, N):
            prof[k] = 1.0 / N
        prof[N] = 0.0
        return prof, 'star'
    if G.number_of_edges() == N * (N - 1) // 2:
        for k in range(N + 1):
            prof[k] = (N - k) / N
        return prof, 'complete'
    return None, None


def family_of_analytic(name):
    return name.split('_')[0]


# ---------------------------------------------------------------------------
# Panel A: 23 instances
# ---------------------------------------------------------------------------
def panel_a():
    rows = []
    prof_rows = []
    instances = []
    for name in C.CONSTELLATIONS:
        G = C.build_constellation(name)
        meta = {'n_isolated': 0, 'gcc_share': 1.0, 'note': ''}
        if not nx.is_connected(G):
            comps = sorted(nx.connected_components(G), key=len, reverse=True)
            if name == 'oneweb':
                # one isolated vertex at the calibrated threshold: the Phi-B
                # study uses the giant component (documented in the audit CSV)
                n_iso = G.number_of_nodes() - len(comps[0])
                G = G.subgraph(comps[0]).copy()
                G.remove_edges_from(list(nx.selfloop_edges(G)))
                meta.update(n_isolated=n_iso, gcc_share=G.number_of_nodes() / (G.number_of_nodes() + n_iso),
                            note='largest connected component used')
            else:
                print('  [skip disconnected]', name)
                continue
        instances.append((name, G, 'constellation', meta))
    for name, G in C.synthetic_graphs().items():
        if name == 'ER40':
            continue                       # control graph, kept out of the 23
        instances.append((name, G, {'star40': 'star', 'cycle40': 'cycle',
                                    'grid6': 'grid', 'BA40': 'scale-free',
                                    'K20': 'complete'}[name],
                          {'n_isolated': 0, 'gcc_share': 1.0, 'note': ''}))

    print(f"{'instance':<12}{'N':>4}{'E':>6}{'Delta':>6}{'rho1':>7}{'rho1D':>8}"
          f"{'intL':>8}{'intRho':>8}{'capture_lb':>11}{'W':>7}{'S1':>9}")
    for name, G, fam, meta in instances:
        N = G.number_of_nodes()
        E = G.number_of_edges()
        deg = np.array([d for _, d in G.degree()], float)
        Delta = int(deg.max())
        phi0 = C.phi_gcc(G)
        # exact rho(1) by single-vertex enumeration
        rho1 = min(C.phi_gcc(G.subgraph([u for u in G if u != v])) for v in G.nodes()) / phi0
        L = C.lower_bracket(G)
        my = C.profile_myopic_adaptive(G)
        iL = C.eps_uniform(L)
        iR = C.eps_uniform(my)
        cap = iL / iR
        W = iR - iL
        L1 = L[1]
        identity = abs(rho1 / L1 - rho1 * N * Delta / (N - 1.0))
        # exact profile where N is small enough (real small constellations)
        exact_note = ''
        eps_exact = np.nan
        if N <= 16:
            pe, st = C.exact_profile(G)
            if np.all(np.isfinite(pe)):
                eps_exact = C.eps_uniform(pe)
                exact_note = st
        row = dict(name=name, family=fam, N=N, E=E, Delta=Delta,
                   n_isolated=meta['n_isolated'], gcc_share=round(meta['gcc_share'], 6),
                   rho1=round(float(rho1), 6),
                   rho1Delta=round(float(rho1 * Delta), 6),
                   L1=round(float(L1), 6),
                   int_L=round(float(iL), 6), int_rho=round(float(iR), 6),
                   capture_lb=round(float(cap), 6), width=round(float(W), 6),
                   deficit1=round(float(rho1 - L1), 6),
                   identity_gap=float('%.3e' % identity),
                   eps_exact=(None if not np.isfinite(eps_exact) else round(float(eps_exact), 6)),
                   exact_status=exact_note,
                   a4_ok=bool(np.all(np.diff(my) <= 1e-12)))
        rows.append(row)
        for k in range(N + 1):
            prof_rows.append([name, fam, N, k / N, float(my[k]), float(L[k])])
        print(f"{name:<12}{N:>4}{E:>6}{Delta:>6}{rho1:>7.3f}{rho1*Delta:>8.2f}"
              f"{iL:>8.4f}{iR:>8.4f}{cap:>9.4f}{W:>7.4f}{identity:>9.1e}")
    return rows, prof_rows


# ---------------------------------------------------------------------------
# Panel B: N = 5..24 exactly solved
# ---------------------------------------------------------------------------
def panel_b():
    rows = []
    checks = []
    Ns = list(range(5, 25))
    for N in Ns:
        graphs = []
        graphs.append(('path', nx.path_graph(N)))
        graphs.append(('cycle', nx.cycle_graph(N)))
        graphs.append(('star', nx.star_graph(N - 1)))
        graphs.append(('complete', nx.complete_graph(N)))
        ba = nx.barabasi_albert_graph(N, 2, seed=100 + N)
        graphs.append(('scale-free', ba if nx.is_connected(ba) else nx.complement(ba)))
        for p_try, seed in ((2.6 / N, 200 + N), (3.2 / N, 300 + N)):
            er = nx.gnp_random_graph(N, p_try, seed=seed)
            if nx.is_connected(er):
                graphs.append(('ER', er))
                break
        if N in (9, 16, 20):
            if N == 9:
                gr = nx.convert_node_labels_to_integers(nx.grid_2d_graph(3, 3))
            elif N == 16:
                gr = nx.convert_node_labels_to_integers(nx.grid_2d_graph(4, 4))
            else:
                gr = nx.convert_node_labels_to_integers(nx.grid_2d_graph(4, 5))
            graphs.append(('grid', gr))
        for fam, G in graphs:
            G = nx.convert_node_labels_to_integers(G)
            if G.number_of_nodes() != N or not nx.is_connected(G):
                continue
            L = C.lower_bracket(G)
            my = C.profile_myopic_adaptive(G)
            pe, st = C.exact_profile(G)
            if not np.all(np.isfinite(pe)):
                print(f'  [capped] N={N} {fam} {st}')
                continue
            pa, aname = analytic_exact(G)
            ana_gap = np.nan
            if pa is not None:
                ana_gap = float(np.nanmax(np.abs(pa - pe)))
                checks.append(dict(N=N, family=aname, max_gap=ana_gap, status='enumeration==analytic'))
            eps_exact = C.eps_uniform(pe)
            eps_L = C.eps_uniform(L)
            eps_g = C.eps_uniform(my)
            viol_L = float(np.max(L - pe))
            viol_g = float(np.max(pe - my))
            rows.append(dict(N=N, family=fam, E=G.number_of_edges(),
                             Delta=int(max(d for _, d in G.degree())),
                             eps_L=round(eps_L, 6), eps_exact=round(eps_exact, 6),
                             eps_greedy=round(eps_g, 6),
                             capture_exact=round(eps_L / eps_exact, 6),
                             capture_lb=round(eps_L / eps_g, 6),
                             interval_position=(round((eps_exact - eps_L) / (eps_g - eps_L), 6)
                                                if eps_g - eps_L > 1e-12 else None),
                             max_L_minus_exact=float('%.3e' % viol_L),
                             max_exact_minus_greedy=float('%.3e' % viol_g),
                             analytic_gap=(None if not np.isfinite(ana_gap) else float('%.2e' % ana_gap))))
            print(f"N={N:2d} {fam:<10} epsL={eps_L:.4f} epsEx={eps_exact:.4f} "
                  f"epsG={eps_g:.4f} capEx={eps_L/eps_exact:.3f} "
                  f"violL={viol_L:.1e} violG={viol_g:.1e}"
                  + ('' if not np.isfinite(ana_gap) else f' |enum-analytic|={ana_gap:.1e}'))
    return rows, checks


def connectivity_audit():
    """Link-threshold protocol audit: CALIB (used here) vs raw physical ORIG."""
    from scipy.spatial import cKDTree
    rows = []
    for name in C.CONSTELLATIONS:
        P, keep, sats = C.positions(name, limit=C.SAMPLE_LIMIT.get(name))
        out = {'name': name, 'n_tle': len(sats), 'n_propagated': len(P),
               'thr_calib': C.CALIB[name], 'thr_orig': C.ORIG.get(name, 4000.0)}
        for tag, thr in (('calib', C.CALIB[name]), ('orig', C.ORIG.get(name, 4000.0))):
            G = nx.Graph()
            G.add_nodes_from(keep)
            if len(P) >= 2:
                for a, b in cKDTree(P).query_pairs(thr):
                    G.add_edge(keep[a], keep[b])
            out['N_' + tag] = G.number_of_nodes()
            out['E_' + tag] = G.number_of_edges()
            out['conn_' + tag] = bool(nx.is_connected(G)) if G.number_of_nodes() else False
        rows.append(out)
    C.write_csv(os.path.join(C.OUT_DIR, 'e6_connectivity_audit.csv'),
                ['name', 'n_tle', 'n_propagated', 'thr_calib', 'thr_orig',
                 'N_calib', 'E_calib', 'conn_calib', 'N_orig', 'E_orig', 'conn_orig'],
                [[r[k] for k in ['name', 'n_tle', 'n_propagated', 'thr_calib', 'thr_orig',
                                 'N_calib', 'E_calib', 'conn_calib', 'N_orig', 'E_orig', 'conn_orig']]
                 for r in rows])
    n_ok = sum(r['conn_calib'] for r in rows)
    n_orig = sum(r['conn_orig'] for r in rows)
    print(f'  connectivity audit: {n_ok}/{len(rows)} connected under CALIB, '
          f'{n_orig}/{len(rows)} under ORIG -> e6_connectivity_audit.csv')
    return rows


def main():
    print('=== connectivity audit ===')
    audit = connectivity_audit()
    print('=== Panel A ===')
    rowsA, profA = panel_a()
    C.write_csv(os.path.join(C.OUT_DIR, 'e6_panel23.csv'),
                ['name', 'family', 'N', 'E', 'Delta', 'n_isolated', 'gcc_share',
                 'rho1', 'rho1Delta', 'L1', 'int_L', 'int_rho', 'capture_lb', 'width',
                 'deficit1', 'identity_gap', 'eps_exact', 'exact_status', 'a4_ok'],
                [[r[k] for k in ['name', 'family', 'N', 'E', 'Delta', 'n_isolated', 'gcc_share',
                                 'rho1', 'rho1Delta', 'L1', 'int_L', 'int_rho', 'capture_lb',
                                 'width', 'deficit1', 'identity_gap', 'eps_exact',
                                 'exact_status', 'a4_ok']] for r in rowsA])
    C.write_csv(os.path.join(C.OUT_DIR, 'e6_profiles23.csv'),
                ['name', 'family', 'N', 'q', 'rho_myopic', 'L_bound'], profA)

    # --- statistics ---
    def stats(sub, tag):
        x = [r['rho1Delta'] for r in sub]
        y = [r['capture_lb'] for r in sub]
        rho, p = C.spearman(x, y)
        caps = np.array([r['capture_lb'] for r in sub])
        out = dict(tag=tag, n=len(sub), spearman_rho1Delta_capture=round(rho, 4),
                   p_value=float('%.3e' % p),
                   capture_median=round(float(np.median(caps)), 4),
                   capture_min=round(float(caps.min()), 4),
                   capture_max=round(float(caps.max()), 4),
                   rho1Delta_median=round(float(np.median(x)), 4))
        print(f"  [{tag}] n={len(sub)} Spearman={rho:.4f} (p={p:.2e}) "
              f"capture median={out['capture_median']} range=({out['capture_min']}-{out['capture_max']})")
        return out

    real = [r for r in rowsA if r['family'] == 'constellation']
    telesat = [r for r in real if r['name'] == 'telesat']
    real_strat = [r for r in real if r['name'] != 'telesat']
    stat_full = stats(rowsA, f'{len(rowsA)} instances (constellations + 5 synthetic families)')
    stat_strat = stats(real_strat, f'{len(real_strat)} constellation cohort')

    fam_stats = {}
    for fam in ['star', 'cycle', 'grid', 'scale-free', 'complete']:
        sub = [r for r in rowsA if r['family'] == fam]
        if sub:
            fam_stats[fam] = dict(n=len(sub),
                                  capture_lb_median=round(float(np.median([r['capture_lb'] for r in sub])), 4),
                                  rho1Delta_median=round(float(np.median([r['rho1Delta'] for r in sub])), 4))
    if real_strat:
        fam_stats['constellation'] = dict(
            n=len(real_strat),
            capture_lb_median=round(float(np.median([r['capture_lb'] for r in real_strat])), 4),
            capture_lb_min=round(float(min(r['capture_lb'] for r in real_strat)), 4),
            capture_lb_max=round(float(max(r['capture_lb'] for r in real_strat)), 4),
            rho1Delta_median=round(float(np.median([r['rho1Delta'] for r in real_strat])), 4))
    if telesat:
        fam_stats['telesat (flagged)'] = dict(n=1, capture_lb=telesat[0]['capture_lb'],
                                              rho1Delta=telesat[0]['rho1Delta'],
                                              note='N=4, disconnected at the calibrated threshold')
    print('  family medians:', fam_stats)

    print('\n=== Panel B: exact vs bracket, N=5..24 ===')
    rowsB, checks = panel_b()
    C.write_csv(os.path.join(C.OUT_DIR, 'e6_exact_vs_bracket.csv'),
                list(rowsB[0].keys()), [[r[k] for k in rowsB[0].keys()] for r in rowsB])
    C.write_csv(os.path.join(C.OUT_DIR, 'e6_analytic_checks.csv'),
                ['N', 'family', 'max_gap_enum_vs_analytic', 'status'],
                [[c['N'], c['family'], c['max_gap'], c['status']] for c in checks])

    # bracket validity over the exact panel
    vl = max(r['max_L_minus_exact'] for r in rowsB)
    vg = min(r['max_exact_minus_greedy'] for r in rowsB)
    captures = np.array([r['capture_exact'] for r in rowsB])
    print(f"  exact-resolvable grid points: {len(rowsB)}; "
          f"bracket violations: L>exact {vl:.1e}, exact>greedy {vg:.1e}")
    print(f"  capture on exact profiles: median {np.median(captures):.3f}, "
          f"range {captures.min():.3f}-{captures.max():.3f}")

    # forest / tree diagnostic (the exact panel makes the count bound's
    # integrated slack visible)
    trees = [r for r in rowsB if r['family'] in ('path', 'star', 'scale-free') and r['N'] <= 24]
    n_conn = sum(r['conn_calib'] for r in audit)
    summary = dict(
        meta=C.run_meta(__file__, T0, dict(
            panel_a_n=len(rowsA), panel_b_n=len(rowsB),
            constellations_connected=n_conn,
            constellations_total=len(audit),
            oneweb='largest connected component used (one isolated vertex at threshold)',
            telesat='excluded: disconnected at the calibrated threshold (N=4)',
            capture_definition='capture_lb = int L / int rho_feasible is a lower bound on '
                                'int L / int rho_exact (panel B reports the exact ratio)',
            link_threshold_protocol='CALIB (criterion_protocol.py table); Iridium 4200 km',
            connectivity_check='see e6_connectivity_audit.csv')),
        statistics=[stat_full, stat_strat],
        family_stats=fam_stats,
        panel_b=dict(n=len(rowsB), max_L_over_exact=float('%.2e' % vl),
                     max_exact_over_greedy=float('%.2e' % vg),
                     capture_exact_median=round(float(np.median(captures)), 4),
                     capture_exact_min=round(float(captures.min()), 4),
                     capture_exact_max=round(float(captures.max()), 4)),
    )
    C.write_json(os.path.join(C.OUT_DIR, 'e6_summary.json'), summary)
    print('\n-> outputs:', C.OUT_DIR)
    print('E6 runtime %.1f s' % (time.time() - T0))


if __name__ == '__main__':
    main()
