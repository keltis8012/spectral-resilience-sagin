#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_matrix.py -- sharded full-matrix runner for the RESS-v3 PROFILE paper.

Matrix: 19 constellations x 96 orbital epochs x 2 link thresholds
        + 53-degree Starlink 1584-node shell x 96 epochs
      = 3,744 independent profile evaluations.

Each shard is one process; shards partition the task list by task index modulo
the shard count, so any number of shards can run concurrently and the merged
result is independent of the partition.  Every task is deterministic.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for cand in (os.path.join(ROOT, "scripts"),
             os.path.join(ROOT, "02_experiments", "scripts"),
             os.path.join(ROOT, "..", "02_experiments", "scripts")):
    if os.path.isdir(cand):
        sys.path.insert(0, os.path.abspath(cand))
        break
_tle = os.path.join(ROOT, "tle")
if not os.path.isdir(_tle):
    _tle = os.path.join(ROOT, "08_data", "tle")
os.environ.setdefault("PROFILE_TLE_DIR", _tle)
os.environ.setdefault("PROFILE_PROJECT_ROOT", ROOT)

import config       # noqa: E402
import metrics      # noqa: E402
import profiles     # noqa: E402
import tle_graph    # noqa: E402
import utils        # noqa: E402

EPOCHS = 96


# ------------------------------------------------------------------ helpers
def _period_and_positions(name):
    sats = tle_graph.constellation_sats(name)
    recs = tle_graph.make_satrecs(sats)
    period, _ = tle_graph.orbital_period_min(sats)
    return recs, period


def _thresholds(name, sats):
    """Nominal and CALIB thresholds, with the same strict-connectivity repair
    as the local pipeline (applied at the research epoch)."""
    recs = tle_graph.make_satrecs(sats)
    pos, ok = tle_graph.propagate_at(recs)
    pos = pos[ok]
    n = pos.shape[0]
    dvec = tle_graph.pairwise_distances(pos) if n >= 2 else np.zeros(0)
    thr_paper = float(config.LINK_KM_PAPER[name])
    thr_calib = float(config.LINK_KM_CALIB[name])
    if n > 1:
        st = tle_graph.graph_stats(n, tle_graph.edges_below(n, dvec, thr_calib))
        if st["ncomp"] > 1:
            thr_calib = max(thr_calib, tle_graph.connectivity_threshold(n, dvec))
    return {"nominal": thr_paper, "calib": thr_calib}


def _reference_indices(n, edges, dvec):
    out = {}
    if n >= 2 and dvec.size:
        inv = np.zeros_like(dvec)
        nz = dvec > 0
        inv[nz] = 1.0 / dvec[nz]
        out["global_efficiency"] = float(inv.mean())
    else:
        out["global_efficiency"] = 0.0
    deg = profiles.degrees(n, edges).astype(float)
    tot = deg.sum()
    if tot > 0:
        p = deg / tot
        p = p[p > 0]
        out["degree_entropy"] = float(-(p * np.log(p)).sum())
    else:
        out["degree_entropy"] = 0.0
    return out


def _row(setname, epoch, minute, thr_name, thr, n, edges, dvec, pos):
    st = tle_graph.graph_stats(n, edges)
    prof_abs, info = profiles.adaptive_gcc_profile(n, edges)
    phi0 = float(prof_abs[0])
    rho = prof_abs / phi0 if phi0 > 0 else np.zeros_like(prof_abs)
    eps = {s: metrics.eta(rho, s, 0.0) for s in metrics.SPECTRUM_NAMES}
    cls = {s: metrics.classify_spectrum(rho, s)[0] for s in metrics.SPECTRUM_NAMES}
    row = dict(constellation=setname, epoch=epoch, minute=round(minute, 4),
               threshold=thr_name, link_km=round(float(thr), 3),
               n=int(n), edges=int(len(edges)), ncomp=int(st["ncomp"]),
               gcc_frac=round(float(st["gcc_frac"]), 6),
               initial_gcc=phi0, profile_steps=int(info["steps"]))
    row.update({f"eps_{s}": round(float(eps[s]), 6) for s in metrics.SPECTRUM_NAMES})
    row.update({f"cls_{s}": cls[s] for s in metrics.SPECTRUM_NAMES})
    row.update(_reference_indices(n, edges, dvec))
    return row


def _shell_thresholds():
    cfg = config.STARLINK_SHELL
    return {"nominal": float(cfg["link_km"])}


def build_tasks():
    tasks = []
    for name in config.CONSTELLATIONS:
        for k in range(EPOCHS):
            for thr_name in ("nominal", "calib"):
                tasks.append(("constellation", name, k, thr_name))
    for k in range(EPOCHS):
        tasks.append(("shell", config.STARLINK_SHELL["name"], k, "nominal"))
    return tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--limit", type=int, default=0,
                    help="debug: only the first N tasks of this shard")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    t_start = time.time()
    tasks = build_tasks()
    my = [t for i, t in enumerate(tasks) if i % args.shards == args.shard]
    if args.limit:
        my = my[:args.limit]
    print(f"[shard {args.shard}/{args.shards}] {len(my)} of {len(tasks)} tasks",
          flush=True)

    # per-constellation caches: TLE records, period, thresholds
    cache = {}
    rows, done, skipped = [], 0, 0

    def get(name):
        if name not in cache:
            sats = tle_graph.constellation_sats(name)
            recs = tle_graph.make_satrecs(sats)
            period, _ = tle_graph.orbital_period_min(sats)
            cache[name] = dict(recs=recs, period=period,
                               thresholds=_thresholds(name, sats),
                               n_sats=len(sats))
        return cache[name]

    # shell cache
    shell_cfg = config.STARLINK_SHELL
    shell_sats = tle_graph.load_tle(tle_graph.tle_path("starlink"),
                                    limit=shell_cfg["n_target"],
                                    inc_range=(shell_cfg["inc_lo"], shell_cfg["inc_hi"]))
    shell_recs = tle_graph.make_satrecs(shell_sats)
    shell_period, _ = tle_graph.orbital_period_min(shell_sats)

    for kind, name, k, thr_name in my:
        try:
            if kind == "constellation":
                c = get(name)
                when = config.RESEARCH_EPOCH + dt.timedelta(
                    minutes=c["period"] * k / EPOCHS)
                pos, ok = tle_graph.propagate_at(c["recs"], when)
                pos = pos[ok]
                n = pos.shape[0]
                dvec = tle_graph.pairwise_distances(pos) if n >= 2 else np.zeros(0)
                thr = c["thresholds"][thr_name]
                edges = tle_graph.edges_below(n, dvec, thr)
                rows.append(_row(name, k, c["period"] * k / EPOCHS, thr_name, thr,
                                 n, edges, dvec, pos))
            else:
                when = config.RESEARCH_EPOCH + dt.timedelta(
                    minutes=shell_period * k / EPOCHS)
                pos, ok = tle_graph.propagate_at(shell_recs, when)
                pos = pos[ok]
                n = pos.shape[0]
                dvec = tle_graph.pairwise_distances(pos)
                thr = shell_cfg["link_km"]
                edges = tle_graph.edges_below(n, dvec, thr)
                rows.append(_row(shell_cfg["name"], k, shell_period * k / EPOCHS,
                                 "nominal", thr, n, edges, dvec, pos))
            done += 1
        except Exception as exc:                    # keep the shard alive
            skipped += 1
            print(f"[shard {args.shard}] task failed: {kind} {name} k={k} "
                  f"{thr_name}: {type(exc).__name__}: {exc}", flush=True)
        if done and done % 100 == 0:
            print(f"[shard {args.shard}] {done}/{len(my)} tasks "
                  f"({time.time() - t_start:.0f}s)", flush=True)

    # deterministic column order
    cols = ["constellation", "epoch", "minute", "threshold", "link_km", "n",
            "edges", "ncomp", "gcc_frac", "initial_gcc", "profile_steps",
            "global_efficiency", "degree_entropy"]
    cols += [f"eps_{s}" for s in metrics.SPECTRUM_NAMES]
    cols += [f"cls_{s}" for s in metrics.SPECTRUM_NAMES]
    out_csv = os.path.join(args.outdir, f"shard_{args.shard:02d}.csv")
    utils.write_csv(out_csv, cols, [[r[c] for c in cols] for r in rows])
    meta = dict(shard=args.shard, shards=args.shards, n_tasks=len(my),
                n_rows=len(rows), n_skipped=skipped,
                seconds=round(time.time() - t_start, 1),
                env=utils.env_info(),
                seed=config.SEED, epoch=config.EPOCH_STR,
                pipeline_version=config.PIPELINE_VERSION,
                csv=os.path.basename(out_csv))
    with open(os.path.join(args.outdir, f"shard_{args.shard:02d}_meta.json"),
              "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    print(f"[shard {args.shard}] wrote {len(rows)} rows in "
          f"{meta['seconds']}s -> {out_csv}", flush=True)


if __name__ == "__main__":
    main()
