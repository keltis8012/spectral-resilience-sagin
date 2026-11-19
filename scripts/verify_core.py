# -*- coding: utf-8 -*-
"""verify_core.py -- independent certification of the core profile routines.

Two claims are checked here without reusing the implementation under test:

1. EXACT PROFILE (T6 / E2).  The branch-and-bound profile of
   profiles.exact_profile_gcc is compared with a full enumeration of every
   deletion set (itertools.combinations over all k, no pruning, no lower
   bound, one process per k).  Instances: the 16 T6 instances (N = 5..24).

2. MYOPIC-ADAPTIVE PROFILE (E1/E5).  At every step of the fast articulation
   based profile, the chosen deletion is compared with an exhaustive scan of
   all remaining vertices (the naive O(N^3) greedy).  The values must agree at
   every step; this is what the pure N*N*N reference does, except that ties are
   broken differently, so we compare the per-step *value*, which is what the
   profile stores.

Run: python verify_core.py [--instances all|quick]
Outputs: outputs/core/csv/verify_exact_certification.csv,
         outputs/core/csv/verify_adaptive_optimality.csv,
         outputs/core/verify_core.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import config            # noqa: E402
import metrics           # noqa: E402
import profiles          # noqa: E402
import synthetic         # noqa: E402
import tle_graph         # noqa: E402
import utils             # noqa: E402


# ---------------------------------------------------------- exhaustive exact
def _maxcomp(alive, adj_masks):
    best = 0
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
                nb |= adj_masks[b.bit_length() - 1]
                f ^= b
            new = nb & alive & ~comp
            if not new:
                break
            comp |= new
            frontier = new
        c = comp.bit_count()
        if c > best:
            best = c
        rem &= ~comp
    return best


def _exhaustive_k(args):
    n, edges, k = args
    adj_masks = profiles.adj_masks(n, edges)
    best = n + 1
    for S in itertools.combinations(range(n), k):
        alive = (1 << n) - 1
        for v in S:
            alive &= ~(1 << v)
        val = _maxcomp(alive, adj_masks) if alive else 0
        if val < best:
            best = val
            if best == 0:
                break
    return int(k), int(best)


def exhaustive_profile(n, edges, nproc=None):
    tasks = [(n, edges, k) for k in range(n + 1)]
    results = utils.run_parallel(_exhaustive_k, tasks, nproc=nproc)
    out = np.zeros(n + 1)
    for k, val in results:
        out[k] = val
    return out


# ------------------------------------------------- adaptive per-step optimality
def adaptive_step_check(n, edges):
    """Compare every fast-adaptive deletion with an exhaustive candidate scan.

    Returns (n_steps, n_mismatch, first_mismatch).
    """
    adj = profiles.adj_lists(n, edges)
    alive = list(range(n))
    gcc = profiles._gcc_of_alive(alive, adj)
    if not gcc:
        return 0, 0, None
    steps = 0
    mism = 0
    first = None
    while gcc and alive:
        # fast step: victim and its internal estimate
        v_fast, est = profiles._best_vertex_in_connected(gcc, adj)
        # exhaustive candidate scan on the current graph
        best_val = None
        best_vs = []
        for v in alive:
            trial = [u for u in alive if u != v]
            val = len(profiles._gcc_of_alive(trial, adj)) if trial else 0
            if best_val is None or val < best_val:
                best_val, best_vs = val, [v]
            elif val == best_val:
                best_vs.append(v)
        trial = [u for u in alive if u != v_fast]
        val_fast = len(profiles._gcc_of_alive(trial, adj)) if trial else 0
        if val_fast != best_val:
            mism += 1
            if first is None:
                first = dict(step=steps + 1, fast_v=v_fast, fast_val=val_fast,
                             true_min=best_val, true_min_vertices=best_vs[:8])
        alive.remove(v_fast)
        gcc = profiles._gcc_of_alive(alive, adj)
        steps += 1
    return steps, mism, first


# --------------------------------------------------- replay of stored profiles
def replay_stored_profiles():
    """Recompute every stored graph profile from its stored edge list.

    This is the auditability check: the npz files are self-contained (edge
    list + profile), so a reader can rebuild the profile with the same public
    function and must obtain the stored array exactly.
    """
    rows = []
    for fn in sorted((config.DATA_DIR / "graphs").glob("*.npz")):
        d = np.load(fn, allow_pickle=False)
        if "edges" not in d or "profile_abs" not in d:
            continue
        edges = d["edges"].astype(np.int64)
        stored = d["profile_abs"].astype(float)
        n = stored.size - 1
        recomputed, _info = profiles.adaptive_gcc_profile(n, edges)
        match = bool(np.array_equal(recomputed, stored))
        rows.append([fn.stem, n, int(len(edges)), match,
                     float(np.max(np.abs(recomputed - stored)))])
        # exact replay where the file stores the exact profile
        if "profile_exact_abs" in d and d["profile_exact_abs"].size:
            pex_stored = d["profile_exact_abs"].astype(float)
            pex, _ = profiles.exact_profile_gcc(n, edges)
            ex_match = bool(np.array_equal(pex, pex_stored))
            rows[-1].extend([ex_match, float(np.max(np.abs(pex - pex_stored)))])
        else:
            rows[-1].extend(["", ""])
    return rows


# --------------------------------------------------------------- instances
def t6_instances():
    out = []
    sats = tle_graph.load_tle(tle_graph.tle_path("iridium"), limit=24)
    snap = tle_graph.snapshot(sats, link_km=4200.0)
    out.append(("iridium24", snap["stats"]["n"], snap["edges"]))
    for inst in synthetic.exact_check_suite():
        out.append((inst["key"], inst["n"], inst["edges"]))
    return out


def adaptive_instances():
    out = []
    for key, n, edges in t6_instances():
        if n <= 24:
            out.append((key, n, edges))
    # a few real constellation graphs (calibrated regime)
    for name in ("iridium", "gps", "sbs".replace("sbs", "sbas"), "orbcomm",
                 "globalstar", "galileo"):
        fn = config.DATA_DIR / "graphs" / f"constellation_{name}_calib.npz"
        if not fn.exists():
            continue
        d = np.load(fn)
        out.append((f"constellation_{name}_calib", d["edges"].shape[0] and
                    int(d["rho"].size - 1), d["edges"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-exhaustive", action="store_true")
    ap.add_argument("--skip-adaptive", action="store_true")
    args = ap.parse_args()
    utils.ensure_dirs(config.CSV_DIR)
    report = dict(env=utils.env_info(), seconds={})

    # ---- claim 1: exact B&B vs full enumeration
    if not args.skip_exhaustive:
        utils.banner("[verify] exact B&B vs exhaustive enumeration")
        t0 = time.perf_counter()
        rows = []
        for key, n, edges in t6_instances():
            bb, info = profiles.exact_profile_gcc(n, edges)
            ex = exhaustive_profile(n, edges)
            match = np.array_equal(bb, ex)
            rows.append([key, n, len(edges), match,
                         int(np.sum(bb != ex)),
                         f"{info['seconds']:.2f}",
                         int(np.sum(np.abs(bb - ex)))])
            print(f"  {key:<16} n={n:<3} match={match} "
                  f"mismatch_k={int(np.sum(bb != ex))} [{info['seconds']:.2f}s]")
        utils.write_csv(config.CSV_DIR / "verify_exact_certification.csv",
                        ["instance", "n", "edges", "bb_equals_exhaustive",
                         "n_mismatch_k", "bb_seconds", "sum_abs_diff"], rows)
        report["exact_certification"] = dict(
            instances=len(rows),
            all_match=bool(all(r[3] for r in rows)),
            mismatches=sum(int(r[4]) for r in rows),
            seconds=round(time.perf_counter() - t0, 1))

    # ---- claim 2: adaptive per-step optimality
    if not args.skip_adaptive:
        utils.banner("[verify] myopic-adaptive vs exhaustive candidate scan")
        t0 = time.perf_counter()
        rows = []
        for key, n, edges in adaptive_instances():
            steps, mism, first = adaptive_step_check(n, edges)
            rows.append([key, n, steps, mism, json.dumps(first) if first else ""])
            print(f"  {key:<32} n={n:<4} steps={steps:<4} mismatches={mism}")
        utils.write_csv(config.CSV_DIR / "verify_adaptive_optimality.csv",
                        ["instance", "n", "steps", "n_step_mismatch",
                         "first_mismatch_json"], rows)
        report["adaptive_optimality"] = dict(
            instances=len(rows),
            total_steps=sum(int(r[2]) for r in rows),
            total_mismatches=sum(int(r[3]) for r in rows),
            seconds=round(time.perf_counter() - t0, 1))

    # ---- claim 3: stored profiles replay exactly
    utils.banner("[verify] replay of every stored profile from its edge list")
    t0 = time.perf_counter()
    replay = replay_stored_profiles()
    for r in replay:
        print(f"  {r[0]:<34} n={r[1]:<5} myopic_replay={r[3]} "
              f"maxdiff={r[4]:.1e}" + (f" exact_replay={r[5]}" if r[5] != "" else ""))
    utils.write_csv(config.CSV_DIR / "verify_replay.csv",
                    ["instance", "n", "edges", "myopic_replay_ok",
                     "myopic_max_abs_diff", "exact_replay_ok",
                     "exact_max_abs_diff"], replay)
    report["replay"] = dict(
        instances=len(replay),
        all_myopic_match=bool(all(r[3] for r in replay)),
        n_exact_checked=sum(1 for r in replay if r[5] != ""),
        all_exact_match=bool(all(r[5] for r in replay if r[5] != "")),
        seconds=round(time.perf_counter() - t0, 1))

    # ---- claim 4: the reported counterexample K1,99 m=2
    utils.banner("[verify] K1,99 budget m=2 lower-bound check")
    n_star = 100
    edges = np.array([[0, j] for j in range(1, n_star)], dtype=np.int32)
    masks = profiles.adj_masks(n_star, edges)
    f2 = profiles._min_deletions_budget_masks(masks, n_star, 2, ub=None)
    exact_star, _ = profiles.exact_profile_gcc(n_star, edges)   # tree DP path
    report["star100_m2"] = dict(
        bb_helper=1 if f2 == 1 else int(f2),
        expected=1,
        tree_dp_profile_head=exact_star[:4].astype(int).tolist())
    print(f"  B&B helper f(2) on K1,99 = {f2} (expected 1); "
          f"tree-DP profile head = {exact_star[:4]}")

    report["seconds"]["total"] = round(
        report.get("exact_certification", {}).get("seconds", 0.0)
        + report.get("adaptive_optimality", {}).get("seconds", 0.0)
        + report.get("replay", {}).get("seconds", 0.0), 1)
    utils.json_dump(report, config.OUT_DIR / "verify_core.json")
    print("\nverify_core.json ->", config.OUT_DIR / "verify_core.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
