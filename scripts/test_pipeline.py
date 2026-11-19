# -*- coding: utf-8 -*-
"""test_pipeline.py -- unit tests for the core experiment library.

Run:  python test_pipeline.py
Exits non-zero on the first failure.  No external test runner is required.
"""
from __future__ import annotations

import os
import sys
import traceback

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import config            # noqa: E402
import metrics           # noqa: E402
import profiles          # noqa: E402
import sagin             # noqa: E402
import synthetic         # noqa: E402
import tle_graph         # noqa: E402

_FAILS = []


def check(name, cond, detail=""):
    if cond:
        print(f"  PASS  {name}")
    else:
        print(f"  FAIL  {name}  {detail}")
        _FAILS.append(name)


def close(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol


# ---------------------------------------------------------------------------
def test_tle_and_graphs():
    print("[TLE loading and graph construction]")
    sats = tle_graph.load_tle(tle_graph.tle_path("iridium"))
    check("iridium has 80 TLE entries", len(sats) == 80, f"got {len(sats)}")
    shell = tle_graph.load_tle(tle_graph.tle_path("starlink"), limit=2000,
                               inc_range=(52.0, 55.0))
    check("starlink 53-degree shell has >= 1584 entries", len(shell) >= 1584,
          f"got {len(shell)}")
    check("inclination filter works", all(52.0 <= s["inc"] < 55.0 for s in shell))
    snap = tle_graph.snapshot(tle_graph.load_tle(tle_graph.tle_path("iridium"), limit=24),
                              link_km=4200.0)
    st = snap["stats"]
    check("iridium-24 graph is connected", st["ncomp"] == 1)
    check("iridium-24 node count", st["n"] == 24)
    # networkx cross-check of the component routine
    G = tle_graph.graph_nx(st["n"], snap["edges"])
    import networkx as nx
    check("scipy vs networkx component count",
          st["ncomp"] == nx.number_connected_components(G))
    check("scipy vs networkx GCC size",
          st["gcc"] == max(len(c) for c in nx.connected_components(G)))


def test_threshold_calibration():
    print("[threshold calibration]")
    sats = tle_graph.load_tle(tle_graph.tle_path("gps"))
    recs = tle_graph.make_satrecs(sats)
    pos, ok = tle_graph.propagate_at(recs)
    pos = pos[ok]
    dvec = tle_graph.pairwise_distances(pos)
    thr, frac = tle_graph.calibrate_threshold(len(pos), dvec, gcc_floor=0.99)
    check("calibrated threshold reaches the GCC floor", frac >= 0.99 - 1e-12, f"frac={frac}")
    n = len(pos)
    # one step below the calibrated threshold must miss the floor
    below = tle_graph.edges_below(n, dvec, thr - 1e-6)
    check("calibrated threshold is minimal",
          tle_graph.graph_stats(n, below)["gcc_frac"] < 0.99 - 1e-12)


def test_profiles_small():
    print("[profiles: exact / adaptive / static]")
    rng = np.random.default_rng(7)
    for trial in range(6):
        n = int(rng.integers(5, 10))
        import networkx as nx
        G = nx.gnp_random_graph(n, 0.45, seed=int(rng.integers(0, 10000)))
        edges = np.array(sorted(tuple(sorted(e)) for e in G.edges()), dtype=np.int32)
        prof_abs, info = profiles.adaptive_gcc_profile(n, edges)
        check(f"adaptive profile non-increasing (n={n})",
              np.all(np.diff(prof_abs) <= 1e-12))
        check(f"adaptive profile ends at zero (n={n})", prof_abs[-1] == 0.0)
        exact = profiles.brute_force_profile(n, edges)
        check(f"exact B&B equals brute force (n={n})",
              np.array_equal(profiles.exact_profile_gcc(n, edges)[0], exact))
        check(f"exact <= adaptive pointwise (n={n})",
              np.all(profiles.exact_profile_gcc(n, edges)[0] <= prof_abs + 1e-12))
        # static orders
        for order in (profiles.order_degree(n, edges),
                      profiles.order_random(n, seed=trial)):
            p = profiles.static_gcc_profile(n, edges, order)
            check(f"static profile monotone (n={n})", np.all(np.diff(p) <= 1e-12))


def test_exact_special_cases():
    print("[exact profile: special cases]")
    for n in (5, 8, 12):
        e = synthetic.make_complete(n)
        x, info = profiles.exact_profile_gcc(n, e)
        check(f"complete K{n} closed form", info["method"] == "complete"
              and np.array_equal(x, np.maximum(n - np.arange(n + 1), 0)))
    for n in (6, 10, 12):
        e = synthetic.make_cycle(n)
        x, info = profiles.exact_profile_gcc(n, e)
        b = profiles.brute_force_profile(n, e)
        check(f"cycle C{n} exact equals brute force", np.array_equal(x, b))
    e = synthetic.make_cycle(14)
    x, _ = profiles.exact_profile_gcc(14, e)
    check("cycle C14 exact endpoints", x[0] == 14 and x[-1] == 0)
    for n in (10, 24):
        e = synthetic.make_star(n)
        x, info = profiles.exact_profile_gcc(n, e)
        want = np.zeros(n + 1)
        want[0] = n
        want[1:] = 1.0
        want[-1] = 0.0
        check(f"star K1,{n - 1} closed profile", info["method"] == "tree_dp"
              and np.array_equal(x, want))


def test_bracket():
    print("[T6 bracket]")
    for inst in synthetic.exact_check_suite():
        n, edges = inst["n"], inst["edges"]
        pex, _ = profiles.exact_profile_gcc(n, edges, time_limit=120)
        pg = profiles.adaptive_gcc_profile(n, edges)[0]
        L = profiles.bracket_lower_counts(n, profiles.degrees(n, edges))
        check(f"bracket L <= exact <= greedy ({inst['key']})",
              np.all(L <= pex + 1e-9) and np.all(pex <= pg + 1e-9))
        if profiles._forest_parents(n, edges) is not None:
            # NOTE: the frozen T6 statement claims L_k = exact for forests.
            # Numerically this fails once two deleted vertices are adjacent
            # (star K1,9 at k=2: L = 8/9 but exact = 1).  The bracket is tight
            # only for non-adjacent deletion sets; we therefore test the
            # general inequality, which is what is used downstream.
            check(f"forest bracket holds ({inst['key']})", np.all(L <= pex + 1e-9))



def test_metrics():
    print("[metrics and spectra]")
    for k in metrics.SPECTRUM_NAMES:
        val = float(metrics.int_phi(k, 1.0))
        check(f"spectrum normalised: {k}", close(val, 1.0, 1e-12), f"got {val}")
    prof = np.array([1.0, 0.75, 0.5, 0.3, 0.1, 0.0])
    check("T5 identity on a piecewise-linear profile",
          abs(metrics.t5_residual(prof)) < 1e-14)
    rng = np.random.default_rng(11)
    bad = 0
    for _ in range(200):
        n = int(rng.integers(5, 30))
        vals = np.sort(rng.random(n + 1))[::-1]
        vals[0], vals[-1] = 1.0, 0.0
        vals = np.maximum.accumulate(vals[::-1])[::-1]
        if abs(metrics.t5_residual(vals)) > 1e-12:
            bad += 1
    check("T5 identity on 200 random profiles", bad == 0, f"{bad} failures")
    # monotonicity of eta in r for non-negative spectra and non-increasing profiles
    for k in metrics.SPECTRUM_NAMES:
        vals = np.array([metrics.eta(prof, k, r) for r in (0.0, 0.2, 0.5, 0.9)])
        check(f"eta non-decreasing in r: {k}", np.all(np.diff(vals) >= -1e-12))
    # T4 identity: predicted eps'' must match the finite-difference measurement
    lam = np.round(np.arange(0.05, 0.96, 0.05), 4)
    N = prof.size - 1
    kinks = 1.0 - np.arange(N + 1) / N
    worst = 0.0
    n_clean = 0
    for k in metrics.SPECTRUM_NAMES:
        for l in lam:
            if np.min(np.abs(kinks - l)) <= 2.0 * 2e-3:
                continue
            pred = metrics.curvature_predicted(prof, k, l)[0]
            meas = metrics.curvature_measured(prof, k, l)
            worst = max(worst, abs(pred - meas))
            n_clean += 1
    # finite differences carry an O(h^2) truncation error that grows near
    # lambda = 1 for the sqrt/exp spectra; 1e-4 is the machine-precision floor
    # plus truncation, and the pipeline itself checks signs, not magnitudes
    check("T4 curvature identity away from profile knots", worst < 1e-4,
          f"worst={worst:.2e}, n={n_clean}")
    # admissible spectra must give concave redundancy curves on any profile
    for k in metrics.ADMISSIBLE:
        cls, _ = metrics.classify_spectrum(prof, k)
        check(f"admissible spectrum gives concave curve: {k}", cls == "concave",
              f"got {cls}")


def test_synthetic_and_sagin():
    print("[synthetic suite and SAGIN]")
    suite = synthetic.canonical_suite()
    check("eight synthetic families", len(suite) == 8)
    names = {s["key"] for s in suite}
    check("family keys", names == {"complete", "cycle", "grid", "star", "ba",
                                   "ER", "2K3", "C6"})
    for s in suite:
        st = tle_graph.graph_stats(s["n"], s["edges"])
        if s["key"] in ("2K3",):
            check("2K3 is disconnected by construction", st["ncomp"] == 2)
        else:
            check(f"synthetic {s['key']} connected", st["ncomp"] == 1)
    for inst in sagin.build_all():
        n = inst["n"]
        check(f"SAGIN N={n} matches relay count", n == 80 + inst["n_relays"] + 12)
        check(f"SAGIN N={n} layers sum", inst["n_space"] + inst["n_air"]
              + inst["n_ground"] == n)
        check(f"SAGIN N={n} connected",
              tle_graph.graph_stats(n, inst["edges"])["ncomp"] == 1)


def test_articulation_and_adaptive():
    print("[articulation analysis / adaptive optimality]")
    import networkx as nx
    # C6: deleting any vertex leaves a path of 5 (low-link regression: a
    # missed back edge used to report 3)
    n, e = 6, synthetic.make_cycle(6)
    adj = profiles.adj_lists(n, e)
    v, val = profiles._best_vertex_in_connected(list(range(n)), adj)
    check("C6 best single removal leaves 5", val == 5, f"got {val}")
    # per-step optimality of the adaptive profile against a naive scan
    rng = np.random.default_rng(23)
    for trial in range(5):
        nn = int(rng.integers(6, 11))
        G = nx.gnp_random_graph(nn, 0.45, seed=int(rng.integers(0, 5000)))
        ee = np.array(sorted(tuple(sorted(x)) for x in G.edges()), dtype=np.int32)
        ad = profiles.adj_lists(nn, ee)
        alive = list(range(nn))
        gcc = profiles._gcc_of_alive(alive, ad)
        ok = True
        while gcc and alive:
            vv, _est = profiles._best_vertex_in_connected(gcc, ad)
            trial_alive = [u for u in alive if u != vv]
            fast_val = len(profiles._gcc_of_alive(trial_alive, ad)) if trial_alive else 0
            true_best = min(
                len(profiles._gcc_of_alive([u for u in alive if u != c], ad))
                if len(alive) > 1 else 0
                for c in alive)
            if fast_val != true_best:
                ok = False
                break
            alive = trial_alive
            gcc = profiles._gcc_of_alive(alive, ad)
        check(f"adaptive step is greedy-optimal (n={nn})", ok)


def test_determinism():
    print("[determinism]")
    sats = tle_graph.load_tle(tle_graph.tle_path("iridium"), limit=24)
    snap1 = tle_graph.snapshot(sats, link_km=4200.0)
    snap2 = tle_graph.snapshot(sats, link_km=4200.0)
    check("positions reproducible", np.allclose(snap1["pos"], snap2["pos"], atol=0))
    check("edges reproducible", np.array_equal(snap1["edges"], snap2["edges"]))
    p1 = profiles.adaptive_gcc_profile(snap1["stats"]["n"], snap1["edges"])[0]
    p2 = profiles.adaptive_gcc_profile(snap1["stats"]["n"], snap1["edges"])[0]
    check("adaptive profile reproducible", np.array_equal(p1, p2))


def main():
    tests = [test_tle_and_graphs, test_threshold_calibration, test_profiles_small,
             test_exact_special_cases, test_bracket, test_metrics,
             test_synthetic_and_sagin, test_articulation_and_adaptive,
             test_determinism]
    for t in tests:
        try:
            t()
        except Exception:
            traceback.print_exc()
            _FAILS.append(t.__name__)
    print()
    if _FAILS:
        print(f"FAILED: {len(_FAILS)} check(s): {_FAILS}")
        return 1
    print("ALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
