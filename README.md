# Spectral Resilience of Heterogeneous Networks (SAGIN)

Companion code and data for the paper **"An Axiomatic Framework for Spectral Resilience of Heterogeneous Networks: Construction, Admissibility, and Applications to Space–Air–Ground Integrated Networks."**

## Repository structure

- `code/` — experiment, plotting, and verification scripts (Python 3)
- `figures_data/` — CSV outputs of the numerical experiments (the "companion data" cited in the paper)
- `tle/` — TLE snapshots of the 19 constellations (HF catalog, frozen at the research epoch)

## Reproducibility

- **Fixed research epoch.** All TLE propagation uses **2026-08-10 06:00 UTC** (see `RESEARCH_EPOCH` in `code/plot_common.py`), so every reported value is time-invariant and reproducible.
- **TLE version.** The constellation TLEs in `tle/` are the HF-catalog snapshot used throughout the paper. At the research epoch the Iridium graph has **24 nodes and 45 edges** (the 24-satellite prefix of the full 80-satellite constellation, Table VII), and the full 53°-inclination Starlink Phase-1 shell has 1584 nodes and 19247 edges.
- All paths are relative to `__file__`, so the scripts run unchanged after cloning.

## Dependencies

Python 3.9+ with `numpy`, `networkx`, `sgp4`, `matplotlib`.

## Running

```bash
# re-verify every numerical claim in the paper
python code/verify_claims.py

# individual experiments
python code/p13_real_cases.py      # real-threat case studies (Table IX, Fig. 7)
python code/p17_greedy_exact.py    # greedy-approximation error (Table IV)
python code/p22_weighted_efficiency.py  # weighted-efficiency validation

# figures
python code/plot_main_figs.py      # Fig. 2/4/5/6
```

## Notes

The scripts under `code/` are the reproducible core: they regenerate the CSV outputs in `figures_data/` and the figures cited in the paper. Auxiliary manuscript-processing scripts (reference renumbering, page compression, etc.) are intentionally excluded.
