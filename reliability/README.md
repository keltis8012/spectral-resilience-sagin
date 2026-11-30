# Transmission-system case (Sections 4.1–4.3, Tables 1–2, Figure 2)

This directory reproduces the reliability decision on four standard transmission
systems. It is separate from the constellation pipeline at the repository root
because it uses a different input (MATPOWER case files) and a different
performance functional (served demand).

## Inputs

`datasets/matpower/{IEEE24,IEEE39,IEEE118,UK}/System.m` — one MATPOWER case per
system, in the format read by `mpc.bus / mpc.gen / mpc.branch`.

The four files come from the PowerGraph node-level benchmark
(<https://figshare.com/articles/dataset/PowerGraph/22820534>), which redistributes
the IEEE 24-bus reliability test system, the 39-bus New England system, the
118-bus system and a 29-bus equivalent of the British network. Only `System.m` is
needed; the hourly-demand `.mat` files in that benchmark are not used here.

Set `MATPOWER_ROOT` to read the cases from somewhere else.

## Performance model

A bus that fails is removed together with its branches. The surviving graph splits
into islands; each island serves `min(demand, generation)` of its own load, so
`Phi` is the served fraction of total demand. The functional is structural: it
counts connectivity and island-level balance, and solves no power flow.

## Scripts, in order

| Script | Produces | Used for |
|---|---|---|
| `v1_independent.py` | `V1_case_profile.json` | exact worst-case profile and worst removal sets by enumeration (Table 1) |
| `p11_exact.py` | `p11_exact_profile.json` | independent exact enumeration, used to cross-check Table 1 |
| `v5_integer_ratio.py` | `V5_integer_ratio.json` | worst/expected ratio at integer removal budgets |
| `v2_independent.py` | `V2_prob_decision.json` | protection gains of the five rules (Table 2) |
| `v9_ress_indices.py` | `V9_ress_indices.json` | the top-3 bus sets under two published indices |
| `v2b_unified.py` | `V2b_unified_decision.json` | Table 1 and the index comparison of Section 4.1, **one seed, one sample size** |
| `p3_profile_prob.py` | `p3_profile_prob.json` | expected retention, loss-of-load probability, worst/expected ratio |
| `p8_compare.py` | `p8_structural_vs_dc.json` | DC power-flow check of Section 4.1 |
| `p15_fig.py` | `figures_core/fig_power.pdf` | Figure 2 of the manuscript |
| `e1_paired.py`, `e1_correlated.py` | `E1_paired.json`, `E1_correlated.json` | block-equicorrelated failure model (supplement S4.8) |
| `test_regression.py` | — | asserts every number printed in the manuscript |

## Protocol

- Failure rate `p = 0.02` unless a script says otherwise; every script reports the
  loss-of-load probability implied by that rate, which is 0.30 to 0.84 across the
  four systems.
- `v2b_unified.py` uses seed 424242 and 6,000 draws for the protection gains, and
  the same random numbers for every rule compared. The load-ranking column it
  reports is therefore identical to Table 1 by construction, and the two published
  indices are read on those same draws.
- `p3_profile_prob.py` uses 20,000 draws for the expectation; seeds are listed in
  the docstring of each script.

## Running

```bash
cd reliability
python v1_independent.py       # exact profiles, a few minutes
python v9_ress_indices.py      # index rankings
python v2b_unified.py          # Table 1 and the Section 4.1 comparison
python test_regression.py      # asserts the manuscript numbers
```

Requires Python 3.10+, `numpy`, `scipy`, `networkx`.

## What is not modelled

Independent (and, in `e1_*`, block-equicorrelated) bus failures; no repair, no
restoration over time, no AC power flow, no cascading. Section 4.4 states these
limits in the paper, and the DC check of `p8_compare.py` is the only power-flow
comparison.
