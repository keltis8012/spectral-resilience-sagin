# APPS_RESULTS — E6 certification, E7 decision, E8 capacity & threats

Project: RESS-v3 "PROFILE". Written by exp-apps (task-10).
Scope: application-side experiments of §7. All numbers below are produced by
scripts in 02_experiments/apps/ and stored in 02_experiments/outputs/apps/.
No number in this memo is hand-entered.

Environment: Windows 11, Python 3.11.1, numpy 1.26.4, networkx 3.2.1,
scipy 1.11, matplotlib 3.7, sgp4 2.23; 16 logical cores; no GPU.
Fixed research epoch everywhere: 2026-08-10T06:00:00Z.

| script | purpose | runtime |
|---|---|---|
| apps/apps_common.py | shared library (TLE → graph, profiles, T6 bracket, P2 quantities) | — |
| apps/sagin.py | three-layer SAGIN instances, Phi_dem (max-min fair), demand model | — |
| apps/e6_certification.py | E6: 23-instance capture panel + exact-vs-bracket panel N=5–24 | 320.9 s |
| apps/e7_decision.py | E7: r*(κ), saturation rules, budget rules, node protection | 284.4 s |
| apps/e8_capacity_threats.py | E8: Phi_dem with demand draws, Iridium/Starlink threats, T7 | 35.2 s |
| apps/figs_apps.py | F4/F5/F8 drafts (fig_certificate / fig_decision / fig_allocation) | <10 s |
| apps/make_tables.py | regenerates table_drafts.md from the CSVs | <5 s |

---

## 1. Data protocol (must be quoted with every number)

1. **Graphs.** Built from the released TLE snapshot
   (paper/github_release/spectral-resilience-sagin/tle/), propagated with SGP4
   to the fixed epoch 2026-08-10T06:00Z. An edge exists iff the instantaneous
   distance is below the per-constellation threshold CALIB (the final protocol
   table, identical to criterion_protocol.py):
   beidou 20700, eutelsat 48000, galileo 22400, globalstar 5800, glonass 19500,
   gps 16800, hulianwang 3200, intelsat 44400, iridium 4200, kuiper 2500,
   oneweb 3625, orbcomm 6900, planet 4200, qianfan 2700, sbas 39500, ses 30500,
   spire 3900, starlink 2800, telesat 60000 km.
2. **Subsampling** (only for the very large snapshots, same as the released
   pipeline): starlink → first 150 entries; oneweb/kuiper/hulianwang/qianfan →
   first 120 entries. All other constellations use the full TLE snapshot.
3. **Connectivity audit** (outputs/apps/e6_connectivity_audit.csv): under CALIB,
   17 of 19 constellation graphs are connected. Under the raw physical link
   budget ORIG only Iridium is connected, which is why ORIG is never used for a
   Φ-B profile.
   - oneweb: 119-vertex giant component + 1 isolated vertex at 755 edges; the
     oneweb entry in every Φ-B result is the 119-vertex GCC (n_isolated = 1,
     gcc_share = 0.9917), documented in e6_panel23.csv.
   - telesat: 4 vertices, 3 edges, disconnected at 60000 km (pairwise distance
     up to 84 267 km). It is excluded from the Φ-B study; it cannot carry a T6
     bracket because the theorem assumes a connected graph.
4. **Threat instances.** Iridium-24 = first 24 TLE entries at 4200 km
   (connected, 45 edges). Starlink storm batch = the 49 lowest-altitude
   satellites among the first 300 TLE entries at 1500 km (GCC0 = 5 vertices,
   altitude range 139–322 km); the batch is a loss-correlated sub-population,
   not a complete network, and all its ε values are normalised by its own GCC.
5. **Three-layer SAGIN** (apps/sagin.py): 80 Iridium satellites (first 80 TLE
   entries, sat–sat < 4200 km) + n_u UAV relays on two theatres (20°E and 60°E,
   3-column grid, 0.9° lon and 0.533° lat spacing, 20 km altitude, sat–air
   < 2500 km) + 12 gateway stations (6 per theatre, rng seed 0, each wired to
   its 3 nearest UAVs). n_u = 6/12/24 gives N = 98/104/116 and
   E = 430/440/463. Capacities are only used by Φ_dem: cap = 1000·(1 − d/2t_c),
   t_c = 4200/2500/3000 km for the space/air/ground ranges.
   (exp-pipeline rebuilt the identical instances from the parameters in
   apps/sagin.py and confirms E = 430/440/463; the earlier 460 came from its own
   2×6 UAV grid. See §6 R2.)

---

## 2. E6 — what the closed-form certificate captures

### 2.1 Definitions
* T6 bracket: L_k = (N−k) / (N·(1 + Σ_{i≤k}(deg_(i) − 1))), the k largest
  degrees in the sum; ε_L = ∫L dq on the grid q = k/N (trapezoid).
* Feasible profile ρ_greedy = myopic-adaptive, i.e. the pointwise minimum over
  three feasible removal orders (damage greedy with degree tie-break, pure
  degree order, static betweenness order); each is an actual removal sequence,
  so ρ_greedy ≥ ρ_exact pointwise. ε_greedy = ∫ρ_greedy dq.
* **capture** follows the §5 definition: capture = ε_L/ε_exact. On the
  23-instance panel the exact profile is unavailable (N up to 150), so the CSV
  reports **capture_lb = ε_L/ε_greedy**, which is a lower bound on
  ε_L/ε_exact because ε_exact ≤ ε_greedy. The exact ratio is reported on the
  N = 5–24 panel (capture_exact) together with
  interval_position = (ε_exact − ε_L)/(ε_greedy − ε_L).
* ρ1Δ = (exact single-vertex worst retention) × (maximum degree); the
  pointwise identity ρ1/L1 = ρ1·NΔ/(N−1) held to |gap| ≤ 4.4e−16 in all rows
  (e6_panel23.csv, column identity_gap).

### 2.2 Panel A — 23 instances (outputs/apps/e6_panel23.csv)
Panel: 18 constellations + 5 synthetic families (star K1,39; cycle C40;
grid 6×6; BA40; K20). Synthetic values are identical to the released capture
ladder: star 0.6780, cycle 0.2629, grid 0.0953, BA40 0.1348, K20 0.0640.
Construction of the L bound and of the greedy profiles is in apps_common.py.

* 23 instances: Spearman(ρ1Δ, capture_lb) = **−0.8864** (p = 1.82e−08);
  capture_lb median **0.0759**, range 0.0146–0.6780; ρ1Δ median 9.4167.
* 18-constellation cohort: Spearman = **−0.9216**; capture_lb median
  **0.0596**, range **0.0146–0.4652**; ρ1Δ median 9.9006.
* Family medians (ρ1Δ): star 0.975, cycle 1.95, grid 3.889, BA40 15.6,
  K20 18.05; constellations 9.90.
* The worst-captured instances are the dense/high-degree ones (planet 0.0146,
  oneweb 0.0173, ses 0.0224, iridium 0.0246, qianfan 0.0324, spire 0.0354);
  the best-captured are the sparse/tree-like ones (star40 0.6780, sbas 0.4652,
  globalstar 0.3211, orbcomm 0.3073, glonass 0.2610).
* Bracket width W = ∫ρ_greedy − ∫L ranges 0.0119 (star40) to **0.4680 (K20)**
  over the 23 instances; on the 18-constellation cohort it ranges 0.1117
  (globalstar) to 0.3777 (ses).

### 2.3 Panel B — exact vs bracket, N = 5–24 (e6_exact_vs_bracket.csv)
115 resolved (graph, k) points from exhaustive bitmask enumeration (analytic
closed forms for path/cycle/star/complete are used as an independent check and
agree to 0.0e+00). Result: **no violation** on either side —
max(L − exact) = 0.0 and max(exact − greedy) = 0.0 over the panel.
capture_exact = ε_L/ε_exact has median **0.6029** (0.0519–0.8547); the greedy
capture_lb is systematically smaller (median **0.4046**, mean 0.4127, range
0.0519–0.7692), i.e. the panel-A numbers are conservative.
The panel is computed by **exhaustive bitmask enumeration**, not by a
branch-and-bound bound; it is the authoritative exact-profile data for T4. A
B&B lower bound of the form ⌈(s−m)/(m+1)⌉ is not a valid lower bound on the
exact profile (counterexample K1,99 with m = 2, see verify-numbers report) and
must not be used for T4.
Independent audit status: verify-numbers re-derived 111/115 rows to ≤5e−7 and
left scale-free N=22/23/24 and ER N=23 to the compute budget; these four were
then re-computed here with a *different* algorithm (union-find over edge lists
instead of the production bitmask BFS), e6_exact_crosscheck4.csv: max
|Δε_exact| = 4.8e−7 and max |Δcapture| = 4.1e−7, i.e. within the 6-decimal
rounding of the stored CSV. The exact panel is therefore fully cross-checked.

### 2.4 A correction the theory text needs (flagged to theory-core/verify-math)
The frozen statement "on a forest L_k = ρ_exact(k/N)" is not true pointwise; the
count bound is an average-component bound, so the exact profile differs by the
integer ceiling:
* P20, k = 4: L = 16/(5·20) = 0.16 while ρ_exact = ⌈16/5⌉/20 = 0.20.
* balanced binary tree N = 15, k = 1: L = 14/(3·15) = 0.3111 while the exact
  retention after deleting an internal vertex is 7/15 = 0.4667.
Safe restatement: L_k ≤ ρ_exact always, and on forests the pointwise gap is at
most one node when the maximum-denominator set can be chosen independent; on
general trees the gap can be larger (the 15-vertex binary tree above). The
115-point panel is the numerical witness.

---

## 3. E7 — decisions: purchase rules and protection allocation

### 3.1 Designs (outputs/apps/e7_designs.csv)
| design | N | E | space/air/ground | Δ | ρ1 | connected |
|---|---|---|---|---|---|---|
| SAGIN3(80,6,12) | 98 | 430 | 80/6/12 | 19 | 0.9898 | yes |
| SAGIN3(80,12,12) | 104 | 440 | 80/12/12 | 19 | 0.9904 | yes |
| SAGIN3(80,24,12) | 116 | 463 | 80/24/12 | 19 | 0.9914 | yes |

### 3.2 P2 conventions (identical to §6)
price ratio p = c/v; survival threshold κ = 1 − p. With φ≡1,
ε(r) = r + ∫_0^{1−r}ρ(s)ds and ε′(r) = 1 − ρ(1−r).
Definitions used everywhere in the CSVs:
* q1 = inf{q : ρ(q) ≤ κ}, q2 = sup{q : ρ(q) ≥ κ} (exact piecewise-linear
  crossings); optimal set [1−q2, 1−q1]; plateau width = q2 − q1 ≥ 0.
* κ = 1 → r* = 1; κ = 0 → [0, 1−q0]; κ < 0 → {0}; κ > 1 → {1}.
* saturation rule: r_sat(δ) = min{r : ε(r) ≥ ε(1) − δ}, ε(1) = 1 for φ≡1;
  implied threshold κ_imp = ρ(1 − r_sat) and implied price ratio
  p_imp = 1 − κ_imp.
The earlier negative plateau widths were a coding bug (continuous q1 mixed with a
grid q2); the crossing-based implementation makes width ≥ 0 everywhere. Only
1 of 24 (design, κ) rows has a genuine plateau (SAGIN_12, κ = 0.5, width
0.0096); all other rows are single points, i.e. the profiles cross the priced
level without a flat segment.

### 3.3 r*(κ) and saturation (e7_rstar.csv, e7_saturation.csv)
r*(κ) is strictly increasing in κ in all three designs (monotone check: True).
Quoting the right end r* = 1 − q_κ of the optimal interval, at κ = 0.5/0.8/0.95:
SAGIN_6: 0.6735/0.9055/0.9766; SAGIN_12: **0.7404**/0.9402/0.9784 (κ = 0.5 is
the genuine plateau [0.7308, 0.7404], so the quoted value is its right end);
SAGIN_24: 0.8276/0.9568/0.9810.
Final saturation table (primary protocol: the profile attacks all nodes):

| design | δ | r_sat | κ_imp | p_imp = c/v |
|---|---|---|---|---|
| SAGIN_6 | 1% | 0.9080 | 0.8249 | 0.1751 |
| SAGIN_12 | 1% | 0.9255 | 0.6947 | 0.3053 |
| SAGIN_24 | 1% | 0.9393 | 0.6289 | 0.3711 |
| SAGIN_6 | 5% | 0.7863 | 0.5924 | 0.4076 |
| SAGIN_12 | 5% | 0.8163 | 0.5759 | 0.4241 |
| SAGIN_24 | 5% | 0.8443 | 0.5167 | 0.4833 |

**Self-consistency of κ_imp and the curve quadrature.** κ_imp is defined by
κ_imp = ρ(1 − r_sat) = 1 − ε′(r_sat). The ε(r) file e7_decision_curves.csv is now
integrated on a fine grid (M = 8001, C.eps_redundancy); with that curve the
finite-difference identity 1 − ε′(r_sat) agrees with ρ(1 − r_sat) to ≤4.4e−4 on
the single row whose r_sat lies within one r-step of a profile kink (SAGIN_6,
δ = 1%) and to ≤1.6e−12 on the other five rows (e7_kappa_consistency.csv).
An earlier finite-difference check on the previous coarse-quadrature curve gave
a spurious 0.04 discrepancy at SAGIN_6; that was a quadrature artifact of the
curve file (trapezoid on the coarse N+1 profile grid, whose derivative is biased
near kinks), not an error in κ_imp. The κ_imp table below is unchanged by the
refinement.

**Removal-protocol sensitivity, and the origin of an earlier 0.75–0.80 line.**
A ground-immune variant (the 12 gateway stations are never removed; the attack
runs over the 80 satellites + n_u UAVs) was recomputed with two estimators:
* the same estimator family as the primary protocol (pointwise minimum over
  three feasible removal orders): κ_imp(1%) = 0.8249/0.6947/0.6289 and
  κ_imp(5%) = 0.5924/0.5759/0.5167 — numerically identical to the all-node
  protocol at the 1/4000 grid, i.e. the conclusion is insensitive to whether
  gateways are attackable;
* the two-variant greedy estimator (e7_saturation_protocols.csv, regenerated
  with the same fine quadrature):
  κ_imp(1%) = 0.8587/0.8588/0.7521 and κ_imp(5%) = 0.5968/0.5824/0.4924).
An intermediate run of the sensitivity (not the frozen CSV) had quoted
0.787/0.772/0.744 (1%) and 0.646/0.637/0.537 (5%); that run used a defective
protected profile in which immune nodes were wrongly deleted from the graph.
Those numbers are an artifact of that code state and must not be quoted.
Defensible statement: across the three designs and both removal protocols
κ_imp(1%) lies in **0.63–0.86** (price ratio p = c/v = 0.14–0.37), with the
all-node protocol giving 0.63–0.82. The primary protocol attacks all nodes,
consistent with §7.1/§7.6.
Canonical files: e7_restricted_curves.csv (design, protocol, r, ε on the same
4001-point grid) and e7_restricted_saturation.csv (r_sat, κ_imp, p_imp); the
frozen e7_saturation_protocols.csv remains the two-variant estimator.

### 3.4 Budget rules vs the oracle (e7_budget_strategies.csv)
Net benefit vε(r) − cr with v = 1, c = p; oracle = argmax on a 4001-point
r-grid. Regret_pct = (net_oracle − net_rule)/ε_oracle, mean over the three
designs (random = mean over 10 seeds):

| rule | κ=0.5 | κ=0.8 | κ=0.95 |
|---|---|---|---|
| ours (quantile) | 0.00% | 0.00% | 0.00% |
| saturation 1% | 1.9% | 0.1% | 0.7% |
| saturation 5% | 0.4% | 1.9% | 4.2% |
| fixed r = 0.25 | 16.1% | 33.6% | 44.1% |
| fixed r = 0.50 | 4.7% | 15.5% | 22.4% |
| fixed r = 0.75 | 0.2% | 3.8% | 7.0% |
| fixed r = 1.00 | 5.0% | 0.6% | 0.1% |
| uniform random r (10 seeds × 3 designs) | 7.60% | 17.75% | 24.39% |

Reading: the quantile rule attains the oracle by construction (regret 0 to grid
resolution); the cost-blind saturation rule is nearly as good in objective terms
but mis-states the price ratio by design (that is exactly the κ_imp table);
fixed and random rules lose up to 44%/24% of the oracle score.

### 3.5 Budget rule regret table at representative prices (make_tables / T6 draft)
See results/table_drafts.md, generated from the same CSV.

### 3.6 Node protection experiment (e7_protection.csv)
Protocol. Budget λ ∈ {0.1, 0.2, 0.3}; protected set P with |P| = ⌈λN⌉; protected
nodes are immune, not deleted:
ρ_P(q) = min_{|S| = qN} Φ(G − (S∖P)) / Φ(G), i.e. the removal set is drawn from
V∖P while P stays in the graph; for qN > |V∖P| the profile plateaus at
Φ(G[P])/Φ(G). ε_P = ε_{φ≡1}(ρ_P) is reported with two further admissible
spectra, φ = 2(1−q) and 3(1−q)². The profile estimator is the pointwise minimum
of two feasible myopic removal orders (degree-tie and label-tie), so it is an
upper bound on the exact protected profile and, being the tighter of two, less
sensitive to myopic noise.
Strategies (each is one paragraph in the manuscript):
1. ours-profile-greedy: repeatedly protect the node that the current worst-case
   attack removes first (adaptive, recomputed every 5 protections).
2. degree top-k (largest degree).
3. betweenness top-k (static betweenness centrality).
4. capability top-k (largest sum of incident link capacities; for the
   constellation graphs cap = 1, so this coincides with degree there and is
   only distinct on the SAGIN designs).
5. random top-k (10 seeds, mean reported; seed spread is the noise floor).
6. Schneider-damage top-k (baseline-derived ranking: largest first-removal loss
   of the Schneider profile, i.e. Φ(G) − Φ(G−v), the static version of the
   greedy attack).
7. efficiency-drop top-k (baseline-derived ranking: largest drop of global
   efficiency upon single removal).
8. oracle: exhaustive over all C(N,p) sets where C(N,p) ≤ 5000 (all small
   constellations, N ≤ 24); otherwise a greedy proxy over a 12-candidate
   shortlist with full ε_P re-evaluation. The reported reference is
   max(oracle, best strategy) and the oracle_type column records which case
   applies ('exhaustive', 'greedy_shortlist12', '+best_of_strategies', or
   'none' when neither is computable).

Scope: 20 networks = 17 connected constellations + the three SAGIN designs
(oneweb is excluded from E7 because its calibrated graph is disconnected and
telesat because its 4-vertex graph is disconnected; both are Φ-B instances only
after the GCC restriction used in E6). 439 strategy rows = 60 (network, λ)
combinations × strategies; mean ε_P per family and λ:

| strategy | const. λ=.1 | const. λ=.2 | const. λ=.3 | SAGIN λ=.1 | SAGIN λ=.2 | SAGIN λ=.3 | mean regret vs best (all 439 rows) |
|---|---|---|---|---|---|---|---|
| betweenness top-k | 0.312 | 0.387 | 0.481 | 0.428 | 0.461 | 0.513 | **0.0071** |
| efficiency drop | 0.315 | 0.367 | 0.440 | 0.429 | 0.463 | 0.501 | 0.0240 |
| Schneider damage | 0.288 | 0.316 | 0.364 | 0.366 | 0.403 | 0.459 | 0.0757 |
| ours (attack-target greedy) | 0.285 | 0.311 | 0.347 | 0.327 | 0.358 | 0.355 | 0.0925 |
| degree top-k | 0.280 | 0.305 | 0.348 | 0.327 | 0.347 | 0.357 | 0.0956 |
| capability top-k | 0.273 | 0.300 | 0.346 | 0.327 | 0.332 | 0.332 | 0.1015 |
| random (10 seeds) | 0.265 | 0.285 | 0.311 | 0.323 | 0.325 | 0.367 | 0.1169 |
| oracle / best computable | 0.342 | 0.358 | 0.487 | 0.433 | 0.465 | 0.513 | 0 (reference) |

Oracle coverage: 19 of 60 (network, λ) combinations — 10 exhaustive (all sets for
N ≤ 24) and 9 greedy-shortlist proxies; for the remaining 41 the reference is
max(oracle, best strategy), and regret_vs_best_strategy is reported for every row.
Win counts over the 439 rows: betweenness 39, efficiency 23, best-computable 18,
Schneider 15, ours 5, degree 2, capability 2, random 0.

**The mechanism, not just the ranking.** The estimator revealed why:
betweenness top-k on these spatial graphs tends to select a *connected* set of
vertices, so the protected set itself stays a large connected core and the
protected profile has a high plateau Φ(G[P])/Φ(G). On the Starlink sample with
λ = 0.2 (p = 30), the protected core has 27 vertices for betweenness selection
against 9 for degree and 9 for the attack-target greedy; that plateau is worth
more than the early-step damage ranking. Efficiency selection behaves the same
way in the middle of the profile. Damage-ranked strategies (Schneider, degree,
attack-target) spread their budget over dispersed cut vertices and lose.
**Honest statement for §7.5**: the theory pins the *quantity* (r*(κ), plateau,
implied κ) under uniform stand-by; the *allocation* is an empirical comparison.
On this graph family the profile-aware attack-target greedy we built is
dominated by static betweenness/efficiency selection, and we report that rather
than relabelling it as "ours is optimal". The budget itself dominates the
ranking: moving λ from 0.1 to 0.3 changes mean ε_P by 0.17–0.19 on the
constellations (betweenness 0.312→0.481), while the spread between the best and
worst ranking at fixed λ is 0.04–0.07 at λ = 0.1 and 0.17 at λ = 0.3.

---

## 4. E8 — capacity functional and real threats

### 4.1 Φ_dem (outputs/apps/e8_phi_dem.csv)
Φ_dem(H) = Σ_j min{d_j, x_j}, where x is the max-min fair rate vector computed
by progressive filling (bottleneck algorithm) on shortest-path routes over the
capacity-labelled SAGIN. A route-agnostic aggregate Σ_j min{d_j, maxflow_j} is
also computed as an upper-bound proxy; the ratio proxy/Φ_dem = 6.6/6.6/7.4
shows that independent max-flow values overstate deliverable service by a
factor ≈7, i.e. fairness matters. A **demand scenario** re-draws both the 10
OD pairs and the demand magnitudes; 10 scenarios per design; CI = percentile
cluster bootstrap over the 10 scenario means (10 000 resamples, seed 20260810).

| design | N | ε_topological | ε_dem mean | 95% CI | scenario range | Φ0 mean |
|---|---|---|---|---|---|---|
| SAGIN_6 | 98 | 0.3114 | 0.0299 | [0.0196, 0.0418] | 0.0146–0.0630 | 2594 |
| SAGIN_12 | 104 | 0.2825 | 0.0348 | [0.0201, 0.0560] | 0.0151–0.1142 | 2931 |
| SAGIN_24 | 116 | 0.2313 | 0.0184 | [0.0162, 0.0206] | 0.0130–0.0245 | 2769 |

The service-level score is an order of magnitude below the connectivity score on
the same graphs: the worst-case that destroys a few gateways/UAV corridors
collapses delivered capacity long before the graph disconnects. This is the
quantitative form of "the functional matters more than the graph" (§7.5).

### 4.2 Real threats (T7 data, e8_t7_safety_margin.csv)
Protocol: envelope = pointwise minimum over three feasible greedy protocols
(label-tie, degree-tie, betweenness-order); 'greedy_label' is the
single-variant protocol used in the earlier threat study and reproduces its
values exactly. Hub = static betweenness removal order; debris cloud = BFS of 5
spatially adjacent vertices from satellite 0 followed by a random remainder
(seed 0); random = mean of 3 seeds; Starlink storm = altitude-ascending order
(the 2022-02-08 loss mechanism: lowest satellites re-enter first). Retention at
the event point is reported at q = 5/24 (debris), 3/24 (hub/random) and
q = 40/49 = 0.8163 (storm, the actual number of lost satellites).

| network | scenario | N | ε | margin vs best envelope | margin vs single greedy | retention at event | event q |
|---|---|---|---|---|---|---|---|
| Iridium-24 | envelope (min of variants) | 24 | 0.1736 | — | −33.8% | 0.375 | — |
| Iridium-24 | greedy_label | 24 | 0.2622 | +51.0% | — | 0.458 | — |
| Iridium-24 | hub strike | 24 | 0.2361 | +36.0% | −9.9% | 0.458 | 0.125 |
| Iridium-24 | debris cloud | 24 | 0.3542 | +104.0% | +35.1% | 0.583 | 0.208 |
| Iridium-24 | random | 24 | 0.3600 | +107.3% | +37.3% | 0.708 | 0.125 |
| Starlink-49 | envelope (min of variants) | 49 | 0.2918 | — | −32.9% | 0.200 | 0.816 |
| Starlink-49 | greedy_label | 49 | 0.4347 | +48.9% | — | 0.200 | 0.816 |
| Starlink-49 | storm | 49 | 0.5327 | +82.5% | +22.5% | 0.200 | 0.816 |
| Starlink-49 | random | 49 | 0.6687 | +129.1% | +53.8% | 0.400 | 0.816 |

Cross-check with the released numbers: Iridium-24 greedy_label 0.2622, hub
0.2361, debris 0.3542, random 0.3600; Starlink greedy_label 0.4347, storm
0.5327, random 0.6687 — all reproduced. The previously quoted safety margins
22% and 54% are exactly the margins against the single-variant greedy protocol
(22.5% and 53.8%); against the tightest feasible envelope the margins are 82.5%
and 129.1%. The envelope is a feasible removal sequence, hence a valid upper
bound on the exact worst-case profile, so both are "at least" statements; §7.6
should use the tightest envelope and mention the single-variant value as a
sensitivity.

---

## 5. Figures (02_experiments/figures_apps/)
| file | manuscript label | content |
|---|---|---|
| fig_certificate.pdf (+ .png) | fig:certificate | (a) capture ladder: capture_lb vs ρ1Δ for the 23 instances, Spearman −0.89 annotated; (b) exact ε, feasible ε, certificate ∫L vs N = 5–24 with the feasible band and the zero-violation statement |
| fig_decision.pdf (+ .png) | fig:decision | (a) quantile rule r*(κ) for the three SAGIN designs with the 1%/5% saturation lines and implied-κ markers; (b) ε(r) curves with the two saturation targets. Caption note: the profile is the feasible envelope (pointwise minimum over three removal orders: damage-greedy, degree order, betweenness order); the core survey uses pure myopic removal, which differs by 0.026–0.045 in ε on the same instances — state the protocol explicitly |
| fig_allocation.pdf (+ .png) | fig:allocation | (a) mean ε_P vs protection budget λ for the constellations; (b) same for the three SAGIN designs; strategies as in §3.6, oracle where computable |

Style: Wong/Okabe-Ito colour-blind-safe palette, 8.5 pt serif, 300 dpi PNG +
vector PDF, generated by apps/figs_apps.py + apps/figstyle_apps.py.

---

## 6. Risks / caveats (do not silently drop these)
R1 oneweb and telesat: oneweb enters as a 119-vertex GCC (one isolated vertex at
   the released threshold); telesat is disconnected (4 vertices, 3 edges) and is
   excluded from all Φ-B statements. Both facts are in
   e6_connectivity_audit.csv; the paper's cohort sentence must match.
R2 SAGIN edge count: RESOLVED 2026-11-17. exp-pipeline rebuilt from the same
   parameters (3-column UAV grid, seed 0) and matches E = 430/440/463 at
   N = 98/104/116; the earlier 460 was its own 2×6 grid. Cite
   e7_designs.csv as the single source for this table.
R3 Φ_dem is not a multicommodity max-flow: rates are max-min fair on
   shortest-path routes, and the max-flow aggregate is a proxy/upper bound
   (ratio ≈ 7). The paper must call it "max-min fair rates under shortest-path
   routing", not "max-flow".
R4 The threat profiles are feasible greedy orders, not exact worst-cases
   (exact is exponential). Envelope ε values are therefore upper bounds on the
   exact-profile ε, and all safety margins are conservative in the sense that the
   true margins are at least as large.
R5 The Starlink storm batch is a 49-vertex sub-population with GCC0 = 5 (only 21
   edges at 1500 km); its ε is normalised by its own GCC. Do not compare its
   absolute ε to a full-constellation ε; the paper uses it as a within-batch
   comparison (envelope vs storm vs random).
R6 Node-protection ranking is an empirical comparison on this graph family; the
   reported ε_P is a myopic-adaptive upper bound (min of two feasible orders).
   Differences below the random-seed spread (printed by e7_decision.py) should
   not be interpreted.
R7 Sampling: the 150/120-entry prefixes for the four largest snapshots are the
   released protocol; they are not the full constellations, so absolute ε values
   for starlink/oneweb/kuiper/hulianwang/qianfan are sample-level quantities.
R8 Restricted-attack sensitivity: quote e7_restricted_saturation.csv, not the
   intermediate 0.787/0.772/0.744 values (artifact of a pre-fix code state, see
   §3.3). e7_saturation_protocols.csv is the two-variant estimator (regenerated
   with fine quadrature); the three-variant estimator coincides with the
   primary all-node protocol.
R9 Curve quadrature: e7_decision_curves.csv / e7_decision_curves.csv-restricted
   are now integrated with M = 8001 (fine); the previous coarse-grid file gave
   biased finite differences near profile kinks. Use the curve files only for
   plotting/derivatives, and take κ_imp from e7_saturation.csv /
   e7_restricted_saturation.csv, which is exact ρ(1 − r_sat).