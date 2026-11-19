# FORMULAS — provenance of every baseline formula

Purpose: every formula used in the section-7.3 baseline suite, its source, whether
it was extracted from a PDF in `reference/`, and every substitution we had to make.
Status legend: **VERBATIM** (formula read off the PDF at the stated page/equation),
**STANDARD** (classic formula whose primary PDF is *not* in `reference/`; the form
is the published one and is cited through `refs.bib`), **PROXY** (we could not
recover an input the formula needs, so the quoted quantity is *not* the published
number).

Extraction method: `pdftotext -layout` of the PDFs in `reference/`, text dumps kept in
`02_experiments/baselines/formula_sources/`. Page numbers below are PDF page numbers
of those dumps (page 1 = first page of the article).

PDFs present in `reference/` and used here:
`Guo2025_TCOMM.txt`, `Zhou2025_IoTJ.txt`, `Xiao2025_SST.txt`,
`Gao2018_Access.txt`, `Ratnayake2021_Math.txt`.

PDFs **not** present in `reference/` (so no page-level extraction was possible):
Schneider 2011 (PNAS), Latora–Marchiori 2001 (PRL), Wu et al. 2010 (Chin. Phys.
Lett.), Fiedler 1973 (Czech. Math. J.), Barefoot–Entringer–Swart 1987
(Congr. Numer.). Their formulas below are the standard published forms; the
corresponding `refs.bib` keys are `schneider2011`, `latora2001`, `wu2010`,
`fiedler1973`, `goddard1990`.

---

## 1. Schneider robustness index R — **STANDARD**

    R(G) = (1/N) * sum_{Q=1}^{N} s(Q),     s(Q) = GCC(G - S_Q) / N,

where `S_Q` is built by an attack rule. `schneider2011` (PNAS 108(10):3838–3841,
doi:10.1073/pnas.1009440108) studies targeted attacks and recomputes the degrees
after each removal.

Implementation (two variants, both reported):
- `R_profile` — the same formula read off the failure profile,
  `R = (1/N) sum_{k=1}^{N} rho(k/N)`. On a realised profile this equals
  `eps_{phi=1} - 1/(2N)` exactly (T5; verified to 1e-16 on all 28 graphs).
- `R_attack` — Schneider's adaptive-degree attack: at each step remove a
  currently highest-degree node (ties: smallest label), `s(Q)=GCC/N`.
  This is faithful to the published protocol.

## 2. Normalised degree entropy — **STANDARD / heuristic variant**

    H = - sum_i p_i ln p_i / ln N,      p_i = d_i / sum_j d_j .

There is no single canonical source for the *degree-distribution* variant. The
Shannon form is exactly the one the SAGIN entropy literature applies to its own
importance scores:
- `gao2018` Eq. (9) (PDF p.5): `E = - sum_{i=1}^{n} S_i ln S_i`, with `S_i` the
  normalised critical coefficient of node `i` (criticality `CS(vi)`, Eq. 7).
- `zhou2025` Eq. (27) (PDF p.9): `Ent_t = - sum_{k=1}^{N^t} V^t_k log V^t_k`,
  with `V` the normalised node importance.
Our implementation applies the same functional to the degree distribution;
normalisation by `ln N` is ours (the PDF formulas are un-normalised).

## 3. Global efficiency (Latora–Marchiori) — **STANDARD**

    E(G) = 1/(N(N-1)) * sum_{i != j} 1/d_ij,      1/inf := 0.

`latora2001` (PRL 87:198701). Used in this form by `gao2018` p.4 Eq. (5) as the
node transmission efficiency `I_i = 2/(N(N-1)) sum_j 1/d_ij`.

## 4. Normalised vertex integrity — **STANDARD**

    I(G) = min_{S subset V} { |S| + m(G - S) },    m = order of the largest component.

Introduced by Barefoot, Entringer & Swart (1987); the `refs.bib` entry is
`goddard1990` (Goddard & Swart, *Integrity in graphs: bounds and basics*,
JCMCC 7:139–151, 1990), which is the bounds paper for the parameter.
Normalisation used here: `I(G)/N`, equal to `min_k {k/N + rho(k/N)}` on a profile;
`K_N -> 1`, edgeless graph `-> 0`.
Deviation: exact `I(G)` is NP-hard for `N` up to 150, so it is evaluated on the
greedy profile (an upper bound on `I(G)`); tagged "greedy evaluation" in the
tables, not a proxy for the formula itself.

## 5. Natural connectivity — **STANDARD**

    bar(lambda) = ln( (1/N) * sum_{i=1}^{N} e^{lambda_i} ),

`lambda_i` eigenvalues of the adjacency matrix; `wu2010` (Chin. Phys. Lett.
27:078902). Range is unbounded in `N` (grows like `N - 1 - ln N` for a complete
graph), which is why it is not comparable across graph sizes without care.

## 6. Algebraic connectivity — **STANDARD**

    lambda_2 = second smallest eigenvalue of the graph Laplacian,

`fiedler1973` (Czech. Math. J. 23:298–305). `lambda_2 = 0` iff disconnected.

## 7. Zhou et al. 2025 (IEEE IoT-J) — **VERBATIM + PROXY**

Extracted from `Zhou2025_IoTJ.txt` p.9, Eqs. (21)–(28):

    U_k      = (1/|N_k|) sum_{m in N_k} min{Q_m, Q_k}                  (21)
    Q_k      = KS_k * PC_k(t) * sum_{m in N_k} w_{m,k}                 (22)
    V*_k     = psi1 f_k + psi2 U_k,   psi1/psi2 = 1                    (24)
    V_k      = V*_k / sum_n V*_n                                       (25)
    Ent_t    = - sum_k V_k log V_k                                     (27)
    Re_t     = N_O^t * Ent_t / (N^t log N^t)                           (28)

where `KS_k` is the k-shell value, `PC` the node computing power, `w` the ISL
weight (SNR + computing power, Eq. 23), `f_k` the absolute flow measure.
**Proxy substitutions** (none of `PC`, `w`, `f` is recoverable from TLE data):
`PC_k(t) = 1`, `w_{m,k} = 1`, `f_k = 0` (so `psi1/psi2` drops out),
`Q_k = KS_k * deg_k`. Evaluation protocol: `Re` is a snapshot metric, so it is
integrated along the *shared* worst-case removal sequence (the same sequence that
defines our profile): `R_Zhou = (1/N) sum_{k=0}^{N-1} Re(G - S_k)`; the
degenerate one-node snapshot is excluded because `log 1 = 0`. The published
paper reports no scalar per-graph value of this kind — our number is Zhou's
functional applied to our graphs, **not** their reported value.

## 8. Guo et al. 2025 (IEEE TCOM) — **VERBATIM + PROXY**

Extracted from `Guo2025_TCOMM.txt` p.7–8, Eqs. (5)–(7):

    B(v)     = sum_{s,d} sigma_{s,d}(v) / sigma_{s,d}                 (5)   [classic]
    B_Sv     = [beta_v^tau1, ..., beta_v^taun]                        (6)   [SATB vector]
    beta_v^tau = sum_{(Ci,Cj): Iij=1} delta_{Ci->Cj}(Sv)              (7)

with `delta = 1` if the single shortest path `Ci -> Cj` passes through `Sv`, and
`Iij = 1` for active service pairs (their simulation uses all active pairs).
**No scalar network-level resilience index is defined in the paper**: SATB is a
node-level time series used to rank critical nodes. Our network aggregate
(**proxy**) is the fraction of still-connected service pairs when nodes are
removed in decreasing SATB order:

    C_k = sum_i c_i(c_i-1) / (N(N-1))     over components of G - S_k,
    R_Guo = (1/N) sum_{k=0}^{N-1} C_k .

Substitutions: one static window (their temporal windows collapse), all node
pairs active, SATB computed as betweenness centrality (ties split instead of one
arbitrary shortest path), nodes removed in decreasing initial SATB order (their
critical-node ranking, not recomputed adaptively).

## 9. Xiao et al. 2025 (Space: Sci. & Technol.) — **VERBATIM + PROXY**

Extracted from `Xiao2025_SST.txt` p.9–12, Eqs. (1)–(19). The overall index is

    R0 = w_RD R_D + w_RA R_A + w_RC R_C + w_RT R_T                     (19)

with resistance `R_D` (Eq. 6: attack categories, covertness, disposal time,
success rate), absorption `R_A` (Eq. 10), recovery `R_C` (Eq. 14: recovery
factor, recovery rate, success rate), reconfiguration `R_T` (Eq. 18: reprogramming
time, deployment time, success rate). Capacity is `Y = C = F c_max` (Eq. 7);
absorption uses

    eta_d,xi = (Y_d - Y_min,xi)/Y_d                                    (8)
    v_d,xi   = (Y_max - Y_min)/(te,xi - tb,xi)                          (9)
    R_A      = sum_xi w_xi [ w_v e^{-v_d,xi} + w_eta (1 - eta_d,xi) ]  (10)

**Only `R_A` is computable from a topology.** `R_D`, `R_C`, `R_T` need
attack-category, detection, recovery and reconfiguration records that do not
exist in a TLE-derived graph; they are omitted, so our quantity is Xiao's
absorption capability, **not** `R0`. Proxy substitutions: `Y` := order of the
largest connected component; `v_d` := `eta_d` (no attack timeline, so the decay
rate is equated with the decay); weights `w_v = w_eta = 1/2` (the paper leaves
weights free). Under these substitutions `R_A = min_v GCC(G-v)/GCC(G)`, i.e.
`rho(1/N)` in our notation — the worst-case single-step capacity retention.

## 10. Gao et al. 2018 (IEEE Access) — **VERBATIM + PROXY (auxiliary)**

Extracted from `Gao2018_Access.txt` p.3–5, Eqs. (1)–(9):

    H_n(v_i) = sum_j H_{n-1}(v_j)/k_j * a_ij                           (1)
    I_i      = 2/(N(N-1)) sum_{j != i} 1/d_ij                          (5)
    eta_ij   = max(CV_i,CV_j)/(CV_i+CV_j)                              (4)
    CE(e_ij) = a_ij I_i eta_ij                                         (6)
    CS(v_i)  = gamma CV(v_i) + mu/|S| sum_{j in S} CE(e_ij),  gamma = 0.75, mu = 0.25   (7)
    S_i      = CS(v_i)/sum_j CS(v_j)                                   (8)
    E        = - sum_i S_i ln S_i                                      (9)

Deviation: the iteration depth `n` is the command-hierarchy depth (4) of their
453-node network; TLE-derived graphs have no hierarchy, so we use
`n = max(4, N-1)` (the full information walk of their Algorithm). Reported value
is `E/ln N`. This metric is auxiliary and not part of the required baseline set.

## 11. Ratnayake et al. 2021 (Mathematics 9:2769) — inspected, **not used as a
separate baseline**

The paper extends average efficiency with node fitness (fitness-incorporated
average efficiency, p.5). With unit fitness — the only choice a TLE-derived
graph supports, since node capability is not measured — the metric collapses to
Latora–Marchiori global efficiency, so a separate row would duplicate baseline 3.
It is cited in the related work as the closest heterogeneous-node robustness
measure instead.

---

## Numerical notes

- All scores are oriented "larger = more resilient".
- `eps` is the trapezoidal evaluation of `int_0^1 rho dq` on the `q=k/N` grid;
  the T5 identity `eps = R_profile + 1/(2N)` holds to `2.3e-16` on all 28 graphs
  (`metric_matrix_*.csv`, column `t5_residual`).
- `lambda_2 = 0` is a structural zero (disconnected snapshot): one graph in the
  CALIB set (telesat, 4 nodes, 3 edges) and 17 of 19 constellations in the ORIG
  sensitivity regime.
- ORIG-regime zeros in `H_deg`, `E_glob`, `natconn`, `guo` occur only for
  edgeless/degenerate snapshots (`telesat`, ORIG) and are reported as degenerate
  samples, not as metric values; the CALIB regime used in the paper has no such
  row (see `BASELINE_RESULTS.md`).
