# Failure-profile resilience metrics for networked systems

Companion code and data for the paper

> **Failure-profile resilience metrics for networked systems: admissibility,
> certified bounds, and redundancy allocation**
> Jin Qi, Huatian Wang, Yong Wang, Yanning Zhang, Xianming Zhou — submitted to
> *Reliability Engineering & System Safety*

The repository reproduces every number, table and figure in the manuscript and
in the supplementary material. Nothing in the paper is typed by hand: each
value is read from a file under `outputs/` by the script that builds the
corresponding display.

---

## Layout

```
datasets/
  hf_tle/            two-line-element snapshot of the 19 constellations (HF catalogue)
  thresholds/        constellation-specific link thresholds, nominal and calibrated (km)
scripts/             profile construction, spectral scores, core pipeline
apps/                certification, decision and capacity experiments; table and figure scripts
baselines/           the eleven candidate indices, the axiom-conformance audit, ordering statistics
outputs/             every CSV, JSON and NumPy artefact behind the manuscript (committed)
figures_core/        vector figures for the theory and core results
figures_apps/        vector figures for the certification, decision and capacity sections
results/             per-stage result summaries written by the pipeline
deploy/              many-core deployment package for the full 19 x 96 x 2 matrix
```

Paths are resolved relative to the repository root, so a clone runs wherever it
is unpacked. Two environment variables override the defaults when the data live
elsewhere: `PROFILE_ROOT` (repository root) and `PROFILE_TLE_DIR` (directory of
the `.tle` snapshots).

## Fixed research epoch

All propagation uses **2026-08-10 06:00 UTC** (`RESEARCH_EPOCH` in
`scripts/config.py`), so every reported value is reproducible. At that epoch
the Iridium graph has 24 nodes and 45 edges (the prefix used for the epoch
scan) and the 53°-inclination Starlink Phase-1 shell has 1584 nodes and 19247
edges. The TLE files in `datasets/hf_tle/` are the frozen snapshot used
throughout; they are not re-downloaded.

## Reproduce

```bash
pip install -r requirements.txt

# core theory pipeline: profiles, spectra, curvature criterion, scale identity
python scripts/run_core.py
python scripts/verify_core.py

# certification, decision and capacity experiments (Tables 3, 6, 7; Figures 4, 7, 8)
python apps/e6_certification.py
python apps/e7_decision.py
python apps/e7_curves_fixed.py
python apps/e7_restricted_check.py
python apps/e7_saturation_finalize.py
python apps/e8_capacity_threats.py

# baseline audit and ordering statistics (Tables 4, 5; Figures 5, 6)
python baselines/build_graphs.py
python baselines/run_axioms.py
python baselines/run_metrics.py
python baselines/run_tau.py
python baselines/run_epochs.py
python baselines/run_witness.py

# figures and tables
python scripts/make_figures_core.py
python apps/figs_apps.py
python baselines/make_fig_f6.py
python apps/make_tables.py
```

`bash run_all.sh` (Linux/macOS) or `powershell -ExecutionPolicy Bypass -File run_all.ps1`
(Windows) runs the sequence above in one go. Staged logs are written to
`outputs/core/log_*.txt`.

Supplement~S3.9 maps each display in the paper to the script and output file
that produce it; S3.10 records the environment and the wall-clock times.

## Full matrix

The 19 constellations x 96 epochs x 2 link thresholds, plus the 1584-node shell
over 96 epochs, is 3744 profile evaluations. `deploy/` contains the package for
a many-core host: `requirements.txt`, `setup.sh`, `run_matrix.py` (shard
runner), `merge_results.py` (merges shards into the CSVs consumed above) and
`run_all.sh` / `run_all.ps1`. The manuscript numbers come from the workstation
run, not from this package.

## Environment

The reported run used Python 3.11.1, NumPy 1.26.4, SciPy 1.12.0, NetworkX 3.2.1,
pandas 2.2.1, Matplotlib 3.8.3 and sgp4 2.27 on a 16-logical-core, 29 GB
workstation. `requirements.txt` gives the minimum versions.

## Notes on the data

- The graphs are **geometric visibility graphs** at a constellation-specific
  range, not link-budget inter-satellite links. Ten catalogues need thresholds
  above 5800 km to stay connected at the epoch; the eight constellations whose
  longest edge is below 5000 km form the physically plausible LEO subset used
  for the inter-satellite conclusions in Section 7.2.
- `datasets/thresholds/thresholds.csv` lists both regimes: `nominal_km` is the
  published ISL range of the paper regime, `calibrated_km` is the minimal
  threshold giving a giant component covering at least 99 % of the nodes at the
  epoch.
- Three published SAGIN indices are implemented as declared proxies where their
  definitions require inputs a TLE-derived graph does not contain; the
  substitutions are stated in `baselines/FORMULAS.md` and in supplement S4.
- No stochastic element enters the topological results. Randomness appears only
  in the demand draws of the capacity experiment; the seed is recorded in
  `outputs/apps/e8_summary.json`.
