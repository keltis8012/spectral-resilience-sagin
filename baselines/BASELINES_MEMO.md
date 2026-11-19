# BASELINES_MEMO — hand-off to manuscript-frames (S4 supplement + §7.3 integration)

Owner: baselines workstream. Date: 2026-11-17.
Artifacts: `03_manuscript/sections/07b_baselines.tex` (draft, labels
`sec:baselines`, `tab:axiom-check`, `tab:ordering`, `fig:ordering`),
`02_experiments/baselines/*.py`, `02_experiments/outputs/baselines/*.csv`,
`02_experiments/results/BASELINE_RESULTS.md`.

## (a) Candidate scores: formula, parameters, cite key

Graph protocol: `datasets/hf_tle` TLE snapshots, SGP4 to 2026-08-10 06:00 UTC,
link rule "distance < link_km", caps starlink 150 / oneweb,kuiper,hulianwang,
qianfan 120 / others full. **Primary regime = CALIB thresholds** (the calibration
that makes each constellation connected; same table as the old
criterion_protocol.py CALIB dict). ORIG thresholds are the sensitivity regime only
(most ORIG snapshots are disconnected; `metric_matrix_orig.csv`).

| score (CSV column) | formula | parameters | cite key |
|---|---|---|---|
| `eps` | trapezoid of `int_0^1 rho dq` on `q=k/N` | phi=1 | this paper |
| `R_profile` | `R=(1/N) sum_{Q=1}^N rho(Q/N)` | none | schneider2011 |
| `R_attack` | Schneider adaptive-degree attack; `s(Q)=GCC/N`, degrees recomputed | tie: smallest label | schneider2011 |
| `H_deg` | `-sum p_i ln p_i / ln N`, `p_i=d_i/sum d` | none | gao2018 (Eq. 9 Shannon form), zhou2025 (Eq. 27) |
| `E_glob` | `1/(N(N-1)) sum_{i!=j} 1/d_ij` | 1/inf=0 | latora2001 |
| `VI_norm` | `min_k{k/N + rho(k/N)}` (= I(G)/N) | greedy rho | goddard1990 (Barefoot et al. 1987 origin) |
| `natconn` | `ln((1/N) sum_i e^{lambda_i})` | adjacency spectrum | wu2010 |
| `lambda2` | 2nd smallest Laplacian eigenvalue | 0 if disconnected | fiedler1973 |
| `zhou` | Zhou et al. Eq. 27–28 entropy ratio, integrated along our removal sequence | see (b) | zhou2025 |
| `guo` | Guo et al. SATB-ranked attack, connected-pair retention | see (b) | guo2025 |
| `xiao` | Xiao et al. absorption capability; reduces to `rho(1/N)` | see (b) | xiao2025 |
| `gao` | Gao et al. structure entropy `E/ln N` | gamma=0.75, mu=0.25, n=max(4,N-1) | gao2018 |

All scores are oriented larger = more resilient. Full extraction with PDF
page/equation numbers: `02_experiments/baselines/FORMULAS.md`.

## (b) Faithful vs proxy (do not present proxies as the published numbers)

- **Faithful**: `eps`, `R_attack`, `H_deg` (form), `E_glob`,
  `natconn`, `lambda2`. `R_profile` is the same R evaluated on the profile
  (an affine image of `eps` by T5, not a separate protocol).
- **Greedy evaluation, not proxy**: `VI_norm` (exact vertex integrity is
  NP-hard; greedy profile gives an upper bound on I(G); same convention for all
  profile functionals).
- **PROXY — Zhou 2025**: published `Re_t` (Eq. 28) needs `PC_k` (computing
  power), `w_{m,k}` (SNR link weight), `f_k` (flow). We set
  `PC=1`, `w=1`, `f=0` so `Q_k=KS_k*deg_k`, and integrate `Re` along
  the shared greedy-removal sequence. This is Zhou's functional, not Zhou's
  value.
- **PROXY — Guo 2025**: the paper defines SATB, a *node-level* time series
  (Eqs. 5–7), and reports no scalar network resilience index. Our aggregate:
  nodes removed in decreasing initial betweenness order, score = mean fraction
  of original node pairs still connected. Not a published number.
- **PROXY — Xiao 2025**: overall `R0` (Eq. 19) needs attack-category,
  detection, recovery and reconfiguration records. Only absorption `R_A`
  (Eqs. 8–10) is graph-computable; with capacity `Y` := GCC order, decay rate
  := fractional decay, weights 1/2, `R_A = rho(1/N)`. Not Xiao's `R0`.
- **Auxiliary**: `gao` (structure entropy; iteration depth proxied by N-1).
- **Not used**: Ratnayake 2021 fitness efficiency collapses to Latora–Marchiori
  under unit fitness (no node capability data in TLE graphs).

## (c) Statistics — exact definitions

- **tau**: Kendall's `tau_b` against `eps`, computed on the CALIB metric
  matrix. Samples: 28 graphs (19 constellations + 9 synthetic), 19 constellations
  (171 pairs), 9 synthetic (36 pairs). Ties occur (e.g. lambda2=0 for a
  disconnected snapshot, eps=0.5 for both K20 and K40) and are handled by tau-b.
- **reversed pairs**: number of pairs (i,j) with
  sign(x_i-x_j) != sign(eps_i-eps_j); reported out of 171 for the constellations.
  For `R_profile` every one of the 16 reversals satisfies
  |eps_i-eps_j| < |1/(2N_i)-1/(2N_j)| (the T5 scale term explains all of them).
- **determinism test (four single-link augmentations)**: start from the 6x6 grid
  (N=36); add (0,2), (0,3), (0,4), (0,5) in that order. After each addition the
  greedy profile is recomputed and is identical to the base profile at all 37
  grid points (max |delta rho| = 0.0, exactly). Scores change:
  dE_glob = +0.0038, +0.0072, +0.0125, +0.0168 (cumulative from base);
  dNatConn = +0.030, +0.067, +0.108, +0.149; dH_deg = +0.0007, +0.0007,
  +0.0002, +0.0001; dlambda2 ~ 0. CSV: `witness_augmentations.csv`.
- **augmentation-monotonicity scan**: 60 non-edges per graph (rng seed 11),
  1450 single-edge additions over 28 graphs; counts of score *decreases*:
  H_deg 539, R_attack 348, E_glob 0, natconn 0, lambda2 0. CSV:
  `augmentation_monotonicity.csv`. This is a necessary condition implied by A1
  (profile is monotone under edge addition), not an axiom test by itself.
- **time-span statistic**: Iridium 24 and 80 snapshots, 96 epochs uniformly over
  one orbital period (period from TLE mean motion, 100.40 min), 4200 km link
  threshold, epoch 0 = 2026-08-10 06:00 UTC. span = (max-min)/mean x 100 across
  the 96 epochs. Classification invariance: for each epoch and each of the seven
  spectra (4 non-increasing, 3 increasing) the redundancy curve is classified
  concave / convex / linear / non-monotone on r in {0,0.1,0.2,0.3,0.4}; the
  theory's prediction holds 96/96 on both snapshots.

## (d) Seeds, versions, runtime

- Python 3.11.1; numpy 1.26.4, scipy 1.12.0, networkx 3.2.1, matplotlib 3.8.3,
  sgp4 2.27.
- Seeds: synthetic graphs take networks' seeds (BA40 seed 7, ER40 seed 7, as in
  the pipeline); augmentation-scan candidate sample seed 11; no other randomness
  (TLE propagation is deterministic at a fixed epoch).
- Runtime: `build_graphs.py` (19 real graphs, one regime) ~5 s;
  `run_metrics.py` ~3 s/regime; `run_tau.py` <1 s; `run_witness.py` ~20 s
  (calib); `run_epochs.py` ~6 min (96 epochs x 2 snapshots); `make_fig_f6.py`
  ~2 s. No GPU, single workstation.
- Reproduce: `python build_graphs.py --regime calib`; `python run_metrics.py
  --regime calib`; `python run_tau.py --regime calib`; `python run_witness.py`;
  `python run_epochs.py`; `python run_axioms.py`; `python summarize.py`;
  `python make_fig_f6.py`; unit tests: `python -m unittest discover -s tests`.

## Integration notes for S4 / main.tex

- The two tables in `07b_baselines.tex` are `tab:axiom-check` (can be moved to
  §3 or S4 if you prefer the §7.3 section to carry only `tab:ordering`) and
  `tab:ordering` (T5). Both are wrapped in `resizebox` for the draft.
- Figure: copy `02_experiments/outputs/baselines/fig_f6_ordering.pdf` to
  `03_manuscript/figures/fig_ordering.pdf`; the tex already falls back to a
  relative path if the copy is missing.
- References used in the section: schneider2011, latora2001, wu2010, fiedler1973,
  goddard1990, zhou2025, guo2025, xiao2025, gao2018 (all present in refs.bib).
- One correction to a briefing note: `schneider2011` is PNAS 108(10):3838–3841
  (doi:10.1073/pnas.1009440108), **not** PLoS ONE; refs.bib is correct.
- Suggested S4 additions: the full metric matrix (28 graphs x 11 scores) is in
  `02_experiments/outputs/baselines/summary_tables.md` (Table D) together with
  the ORIG sensitivity matrix in `metric_matrix_orig.csv`.
