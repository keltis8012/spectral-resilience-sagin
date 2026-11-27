# Reliability decisions from failure profiles

Companion code and data for the paper

> **Reliability decisions from failure profiles: admissible scores, guaranteed
> bounds and protection ranking on transmission and space-air-ground networks**
> Jin Qi, Huatian Wang, Yong Wang, Yanning Zhang, Xianming Zhou — submitted to
> *Reliability Engineering & System Safety*

The repository reproduces the numbers, tables and figures of both case studies:
the protection budget on four standard transmission systems, and the audit of
nineteen satellite constellations. Nothing in the paper is typed by hand; each
value is read from a file produced by the scripts below.

---

## Layout

```
datasets/
  matpower/          the four transmission cases (IEEE 24, 39, 118, UK 29-bus)
  hf_tle/            two-line-element snapshot of the 19 constellations (HF catalogue)
  thresholds/        constellation-specific link thresholds, nominal and calibrated (km)
reliability/         transmission case: profiles, expected values, protection ranking, DC check
scripts/             constellation pipeline: profile construction, scores, bounds
apps/                certification, decision and capacity experiments; table and figure scripts
baselines/           the candidate indices, the axiom-conformance audit, ordering statistics
outputs/             every CSV, JSON and NumPy artefact of the constellation case (committed)
figures_core/        vector figures for the theory and core results
figures_apps/        vector figures for the certification, decision and capacity results
results/             per-stage result summaries written by the pipeline
deploy/              many-core deployment package for the full 19 x 96 x 2 matrix
```

Paths are resolved relative to the repository root, so a clone runs wherever it
is unpacked. Three environment variables override the defaults: `PROFILE_ROOT`
(repository root), `PROFILE_TLE_DIR` (directory of the `.tle` snapshots) and
`MATPOWER_ROOT` (directory of the transmission cases).

## Reproduce

```bash
pip install -r requirements.txt

# transmission case: Table 1, the published-index comparison, the DC check
cd reliability
python v1_independent.py       # exact worst-case profiles by enumeration
python v9_ress_indices.py      # top-3 bus sets under two published indices
python v2b_unified.py          # Table 1 and the Section 4.1 comparison, one seed
python p3_profile_prob.py      # expected retention, loss-of-load probability
python p8_compare.py           # DC power-flow check
python e1_correlated.py        # block-equicorrelated failure model
python test_regression.py      # asserts every number printed in the paper
cd ..

# constellation case: profile audit, bounds, budgeting rule
python scripts/run_core.py
python scripts/verify_core.py
python apps/e6_certification.py
python apps/e7_decision.py
python apps/e7_curves_fixed.py
python apps/e7_restricted_check.py
python apps/e7_saturation_finalize.py
python apps/e8_capacity_threats.py

# index audit and ordering statistics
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
(Windows) runs the constellation sequence in one go; staged logs go to
`outputs/core/log_*.txt`. `reliability/README.md` documents the transmission case
separately, including the sampling protocol (seed 424242, 6,000 draws for the
protection gains, common random numbers across the rules compared).

## Fixed research epoch

All propagation uses **2026-08-10 06:00 UTC** (`RESEARCH_EPOCH` in
`scripts/config.py`), so every reported value is reproducible. At that epoch the
Iridium graph has 24 nodes and 45 edges (the prefix used for the epoch scan) and
the 53°-inclination Starlink Phase-1 shell has 1584 nodes and 19247 edges. The TLE
files in `datasets/hf_tle/` are the frozen snapshot used throughout; they are not
re-downloaded.

## Full matrix

The 19 constellations x 96 epochs x 2 link thresholds, plus the 1584-node shell
over 96 epochs, is 3744 profile evaluations. `deploy/` contains the package for a
many-core host: `requirements.txt`, `setup.sh`, `run_matrix.py` (shard runner),
`merge_results.py` (merges shards into the CSVs consumed above) and `run_all.sh` /
`run_all.ps1`. The paper's numbers come from the workstation run, not from this
package.

## Environment

The reported run used Python 3.11.1, NumPy 1.26.4, SciPy 1.12.0, NetworkX 3.2.1,
pandas 2.2.1, Matplotlib 3.8.3 and sgp4 2.27 on a 16-logical-core, 29 GB
workstation. `requirements.txt` gives the minimum versions.

## Notes on the data

- **Transmission cases.** `datasets/matpower/` holds one MATPOWER `System.m` per
  system, taken from the PowerGraph node-level benchmark
  (<https://figshare.com/articles/dataset/PowerGraph/22820534>). The performance
  functional is structural: a bus failure removes its branches, the survivors form
  islands, and each island serves `min(demand, generation)` of its own load. It
  solves no power flow; `p8_compare.py` supplies the DC comparison and the paper
  states where the two can be expected to differ.
- **Failure model.** Buses fail independently at rate `p` in the main experiment
  and block-equicorrelatedly in `e1_correlated.py`. There is no repair and no
  restoration over time, so the object is absorptive; the paper says so in
  Section 4.4.
- **Constellation graphs** are geometric visibility graphs at a
  constellation-specific range, not link-budget inter-satellite links.
  `datasets/thresholds/thresholds.csv` lists both regimes: `nominal_km` is the
  published ISL range, `calibrated_km` is the minimal threshold giving a giant
  component covering at least 99 % of the nodes at the epoch.
- **Declared proxies.** Three published SAGIN indices are implemented as proxies
  where their definitions require inputs a TLE-derived graph does not contain; the
  substitutions are stated in `baselines/FORMULAS.md` and in the supplement.
- **Randomness.** The constellation results contain no stochastic element except
  the demand draws of the capacity experiment; the seed is recorded in
  `outputs/apps/e8_summary.json`. The transmission results are Monte Carlo
  estimates, and their seeds and sample sizes are recorded in `reliability/README.md`
  and in the docstring of each script.
