#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""merge_results.py -- merge and validate the full-matrix shards."""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for cand in (os.path.join(ROOT, "scripts"),
             os.path.join(ROOT, "02_experiments", "scripts"),
             os.path.join(ROOT, "..", "02_experiments", "scripts")):
    if os.path.isdir(cand):
        sys.path.insert(0, os.path.abspath(cand))
        break

import metrics      # noqa: E402
import utils        # noqa: E402

EXPECTED_CONSTELLATIONS = 19
EXPECTED_EPOCHS = 96


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", default="results")
    ap.add_argument("--outdir", default="results_merged")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.indir, "shard_*.csv")))
    metas = sorted(glob.glob(os.path.join(args.indir, "shard_*_meta.json")))
    if not files:
        print("no shards found"); return 1
    rows, header = [], None
    for f in files:
        part = utils.read_csv(f)
        if not part:
            continue
        if header is None:
            header = list(part[0].keys())
        rows += part
    print(f"merged {len(rows)} rows from {len(files)} shards")

    # validation
    keys = [(r["constellation"], r["epoch"], r["threshold"]) for r in rows]
    dup = len(keys) - len(set(keys))
    consts = sorted({r["constellation"] for r in rows})
    epochs = sorted({int(r["epoch"]) for r in rows})
    expected = EXPECTED_CONSTELLATIONS * EXPECTED_EPOCHS * 2 + EXPECTED_EPOCHS
    report = dict(n_rows=len(rows), n_expected=expected,
                  n_constellations=len(consts), names=consts,
                  n_epochs=len(epochs), duplicate_keys=dup,
                  complete=(len(rows) == expected and dup == 0),
                  shards=len(files),
                  env=[json.load(open(m, encoding="utf-8")).get("env") for m in metas][:1],
                  pipeline_versions=[json.load(open(m, encoding="utf-8")).get("pipeline_version")
                                     for m in metas])
    utils.write_csv(os.path.join(args.outdir, "full_matrix.csv"), header,
                    [[r[c] for c in header] for r in rows])

    # per-(instance, threshold, spectrum) stability summary
    cols = ["set", "threshold", "spectrum", "n_epochs", "eps_mean", "eps_min",
            "eps_max", "eps_spread", "eps_rel_spread", "majority_class",
            "class_invariance", "n_distinct_classes"]
    stab = []
    for name in consts:
        thr_names = sorted({r["threshold"] for r in rows if r["constellation"] == name})
        for thr in thr_names:
            sel = [r for r in rows if r["constellation"] == name and r["threshold"] == thr]
            sel.sort(key=lambda r: int(r["epoch"]))
            for spec in metrics.SPECTRUM_NAMES:
                vals = np.array([float(r[f"eps_{spec}"]) for r in sel])
                classes = [r[f"cls_{spec}"] for r in sel]
                uniq, counts = np.unique(classes, return_counts=True)
                stab.append([name, thr, spec, len(vals),
                             round(float(vals.mean()), 6),
                             round(float(vals.min()), 6),
                             round(float(vals.max()), 6),
                             round(float(vals.max() - vals.min()), 6),
                             round(float((vals.max() - vals.min()) / vals.mean()), 6)
                             if vals.mean() else 0.0,
                             str(uniq[np.argmax(counts)]),
                             round(float(np.max(counts) / len(classes)), 4),
                             int(len(uniq))])
    utils.write_csv(os.path.join(args.outdir, "stability.csv"), cols, stab)
    with open(os.path.join(args.outdir, "validation.json"), "w",
              encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)
    print(json.dumps({k: report[k] for k in ("n_rows", "complete",
                                             "duplicate_keys", "n_epochs")},
                     indent=1))
    return 0 if report["complete"] else 2


if __name__ == "__main__":
    sys.exit(main())
