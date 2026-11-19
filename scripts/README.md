# Core experiment pipeline -- RESS-v3 "PROFILE"

This directory produces every number, table and figure of the empirical
sections from a single configuration file.  Nothing in the manuscript is typed
by hand: script -> CSV/JSON/npz -> table/figure.

## Quick start

```
python -m pip install -r ../requirements.txt      # numpy scipy networkx sgp4 matplotlib pandas pyarrow
set PROFILE_TLE_DIR=D:/path/to/hf_tle             # optional override of the TLE directory
python run_core.py --stages data,theory,time       # full core pipeline (~5 min)
python make_figures_core.py                        # figures F1/F2/F3/F7 into figures_core/
python verify_core.py                              # independent certification (~6 min)
python test_pipeline.py                            # unit tests (all must pass)
```

Individual stages: `--stages data`, `--stages theory`, `--stages time`,
`--stages data,protocol` (rewrites `outputs/core/PROTOCOL_FACTS.md`).

## Layout

| file | role |
|---|---|
| `config.py` | single source of truth: paths, epoch, thresholds, sampling caps, spectra, SAGIN recipe, seeds |
| `utils.py` | IO/JSON/CSV, SHA-256, environment record, process-pool mapper |
| `tle_graph.py` | TLE parsing, SGP4 propagation, pairwise distances, ISL graphs, GCC statistics, threshold calibration, MST connectivity threshold |
| `profiles.py` | failure profiles: exact B&B (N<=24; tree DP for forests; closed form for complete graphs), myopic-adaptive, static degree/betweenness/random orders, best-of-k, additive closed form, T6 bracket |
| `metrics.py` | the seven spectra, redundancy curves, T4 closed-form curvature criterion, T5 trapezoid identity, curve classification, Cantor/density measures |
| `synthetic.py` | the eight synthetic families and the N=5..24 exact-check suite |
| `sagin.py` | the three-layer SAGIN instances (topology, geometry, layer labels only) |
| `run_core.py` | orchestrator: E1 data, E2 theory verification, E5 time scan, protocol fact sheet |
| `make_figures_core.py` | F1, F2, F3, F7 (PDF + 300 dpi PNG) from the CSV/npz outputs |
| `verify_core.py` | independent certification: B&B exact profile vs full enumeration; myopic-adaptive step vs exhaustive candidate scan |
| `test_pipeline.py` | unit tests (exact vs brute force, identities, T5/T6 checks, articulation/adaptive optimality, determinism) |

## Fixed protocol (see outputs/core/PROTOCOL_FACTS.md for the generated tables)

* **Epoch**: 2026-08-10 06:00:00 UTC, SGP4 propagation of the TLE snapshot.
* **19 constellations**, deterministic prefix caps: starlink 150, oneweb /
  kuiper / hulianwang / qianfan 120, all others in full.  Two link-threshold
  regimes: **CALIB** (primary survey; per-constellation threshold of the
  original pipeline, repaired to strict connectivity where the 99% GCC
  criterion left a residual component -- oneweb, telesat) and **ORIG**
  (nominal ISL ranges, sensitivity appendix).
* **Production shell**: first 1584 TLE entries of the 53-degree Starlink
  shell, 1500 km -> N = 1584, E = 19247 (connected).
* **Three-layer SAGIN**: 80 Iridium satellites + 6/12/24 aerial relays + 12
  ground stations -> N = 98/104/116.
* **Profiles**: rho(k/N) = min_{|S|=k} GCC(G-S)/GCC(G).  The survey uses the
  myopic-adaptive protocol (worst case at every step, exact per step); the
  certification experiments use the exact branch-and-bound profile for N<=24.
* **Spectra**: four admissible (uniform, 2(1-q), 3(1-q)^2, 1.5 sqrt(1-q)) and
  three inadmissible (2q, 3q^2, 3e^{3q}/(e^3-1)), all normalised to unit mass.
* **Time scan**: 96 epochs over one orbital period (period from the TLE mean
  motion) for Iridium-24 and Iridium-80, at the nominal 4200 km threshold and
  at the calibrated threshold (max over epochs of the 99%-GCC threshold); 12
  epochs at 1500 km for the 1584-node shell.

## Outputs (outputs/core/)

```
manifest_data.json / manifest_theory.json / manifest_time.json   provenance + runtimes + input hashes
PROTOCOL_FACTS.md                                               the pipeline's own fact sheet (tables T3-A/T3-B, shell, SAGIN, time scan)
data/graphs/constellation_{name}_{regime}.npz                   positions, edge list, profile, rho, 7 scores, redundancy curves
data/graphs/starlink_1584.npz, synthetic_*.npz, sagin_*.npz
data/time_{set}_{threshold}.npz                                 per-epoch profiles of the time scan
csv/scale_table_calib.csv, scale_table_orig.csv                 dataset table (T3)
csv/t4_curvature_points.csv, t4_curvature_summary.csv           T4 verification (pointwise + per-curve)
csv/spectra_classification.csv                                  admissible/inadmissible classification per constellation
csv/t5_identity.csv                                             T5 residuals (1200 random + measured profiles)
csv/t6_bracket_points.csv, t6_bracket_summary.csv               T6 exact vs bracket vs greedy
csv/time_epochs.csv, time_stability.csv                         E5 per-epoch records and stability summary
```

## Reproducibility

* Seeds: `config.SEED = 20261117` (synthetic graphs, time scan ordering).
* Environment recorded in every manifest: Python/numpy/scipy/networkx/sgp4/
  matplotlib versions, logical CPU count.
* TLE snapshots are hashed (SHA-256) in `manifest_data.json`.
* All profile/spectrum computations are deterministic; no random tie-breaking
  is used (ties are broken by the smallest node index, documented in
  `profiles.py`).
* Expected runtimes (16 logical cores, no GPU): data ~30 s, theory ~10 s,
  time ~3-5 min, figures ~10 s.  The 1584-node profiles dominate both the
  data stage (about 14 s) and the time scan (12 epochs).

## Caveats recorded in PROTOCOL_FACTS.md

1. **CALIB escalation**: two constellations are not strictly connected at the
   published CALIB threshold because that threshold targets GCC/N >= 0.99 only.
   The pipeline uses the smallest strictly-connected threshold instead
   (oneweb 3625 -> 3977 km, telesat 60000 -> 82001 km) and records both values.
2. **telesat (N=4)** is a degenerate instance: its repaired calibrated
   threshold exceeds any physical ISL range, so the graph is a comparability
   device only and is reported separately.
3. **1584-node shell profile** uses the same myopic-adaptive protocol; the full
   exact profile is only available for N<=24 (vertex integrity is NP-hard).
4. **Time-scan protocol**: the core E5 scan uses the pure myopic-adaptive removal
   protocol.  The manuscript's temporal subsection reports the baselines
   pipeline (label-greedy) numbers; the core scan is a sensitivity variant that
   agrees on classification invariance, not on point values.
5. **Reference indices** in the time CSVs (global efficiency, degree entropy)
   are lightweight fluctuation references, not the official baseline suite,
   which lives in `../baselines/`.

## AutoDL full-matrix package

`09_autodl/` contains a one-command deployment for the full matrix
(19 constellations x 96 epochs x 2 thresholds + the 1584-node shell x 96
epochs); see `09_autodl/README.md`.  The numbers used in the manuscript are
produced by the local pipeline above.
