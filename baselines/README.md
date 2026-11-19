# Baseline suite — section 7.3 of the RESS manuscript

Unified re-implementation of the resilience/robustness scores compared in
Section 7.3, plus the ordering, determinism and time-stability experiments.
Every number in the section is produced by these scripts.

## Quick start

```
cd 02_experiments/baselines
python build_graphs.py --regime calib      # 19 constellations + 9 synthetic graphs
python run_metrics.py --regime calib       # metric matrix (28 x 11)
python run_tau.py --regime calib           # Kendall tau matrix + reversals
python run_witness.py --regime calib       # deterministic witness + monotonicity
python run_epochs.py                       # 96-epoch temporal scan (~6 min)
python run_axioms.py                       # axiom conformance table
python summarize.py                        # Markdown tables for the manuscript
python make_fig_f6.py                      # Figure F6 (ordering)
python -m unittest discover -s tests       # 13 analytic unit tests
```

Sensitivity regime (not the main survey): add `--regime orig` to the first
four commands; outputs are written with the regime suffix.

## Inputs

- TLE snapshots: `D:\Paper\Theory of Resilience Metrics for Heterogeneous Nodes\datasets\hf_tle`
  (byte-identical to the `github_release/spectral-resilience-sagin/tle` copy;
  MD5-checked on `iridium.tle`).
- Epoch: 2026-08-10 06:00:00 UTC, SGP4 propagation, fixed.
- Link thresholds: CALIB dict in `build_graphs.py` (primary) and ORIG dict
  (sensitivity), both taken from the pipeline's `criterion_protocol.py`.
- Sampling caps: starlink 150; oneweb, kuiper, hulianwang, qianfan 120; others full.
- If `../outputs/core/graphs.json` exists (pipeline materialised graphs), it is
  used instead of rebuilding, so the section stays on the pipeline's objects.

## Outputs (`../outputs/baselines/`)

| file | content |
|---|---|
| `graphs_calib.json`, `graphs_orig.json` | nodes/edges/link_km for the 28 graphs |
| `metric_matrix_{calib,orig}.csv` | 28 rows x 11 scores + T5 residual |
| `profiles_{calib,orig}.npz` | greedy worst-case profile of every graph |
| `tau_matrix_{regime}.csv` | Kendall tau-b matrix between all scores |
| `reversals_{regime}.csv` | every discordant pair vs eps |
| `rank_table_{regime}.csv` | rank of every graph under every score |
| `tau_summary_{regime}.json` | tau vs eps (28/19/9 graphs), shift-explanations |
| `witness_augmentations.csv` | four profile-preserving augmentations of the 6x6 grid |
| `augmentation_monotonicity.csv` | monotonicity scan, 1450 single-edge additions |
| `axiom_conformance.csv` | axiom audit with witnesses |
| `temporal_96epochs.csv`, `temporal_span.csv`, `temporal_classification.csv`, `temporal_summary.json` | 96-epoch Iridium scan |
| `summary_tables.md` | Tables A-D quoted in the manuscript |
| `fig_f6_ordering.pdf/.png` | Figure F6 |

## Documents

- `FORMULAS.md` — formula provenance per score (PDF page/equation), faithful vs
  proxy, every substitution.
- `BASELINES_MEMO.md` — hand-off memo for the supplement (S4): formulas,
  parameters, cite keys, statistic definitions, seeds/runtime.
- `../results/BASELINE_RESULTS.md` — full results, deviations, residual risks.

## Implementation notes

- Profile functionals read ONE shared greedy worst-case profile
  (`baseline_lib.greedy_profile`): Phi = GCC, deterministic smallest-label
  tie-breaking, an upper bound on the exact worst-case profile.
- `eps = R + 1/(2N)` (T5) is verified on every row (residual <= 2.3e-16).
- Ranges: natconn and lambda2 are unbounded in N; the rest are in [0,1].
