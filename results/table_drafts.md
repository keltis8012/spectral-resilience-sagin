# Table drafts generated from CSV (do not edit by hand)

### E6 (certification) headline numbers

- 23 instances (constellations + 5 synthetic families): n=23, Spearman(rho1*Delta, capture_lb)=-0.886 (p=1.82e-08), capture_lb median 0.0759 (range 0.0146-0.6780)
- 18 constellation cohort: n=18, Spearman(rho1*Delta, capture_lb)=-0.922 (p=5.62e-08), capture_lb median 0.0596 (range 0.0146-0.4652)
- exact panel: 115 resolved (N,k) points; max(L-exact)=0.0e+00, max(exact-greedy)=0.0e+00; exact capture median 0.603 (0.052-0.855)

### T6 draft (E7): decision and allocation

**(a) stand-by quantile r*(kappa) and cost-blind saturation rules**
| design | kappa | p_price | r_lo | r_hi | plateau_width | r_oracle | eps_oracle |
|---|---|---|---|---|---|---|---|
| SAGIN_6 | 0.5000 | 0.5000 | 0.6735 | 0.6735 | 0.0000 | 0.6735 | 0.9004 |
| SAGIN_6 | 0.8000 | 0.2000 | 0.9055 | 0.9055 | 0.0000 | 0.9083 | 0.9901 |
| SAGIN_6 | 0.9000 | 0.1000 | 0.9716 | 0.9716 | 0.0000 | 0.9695 | 0.9991 |
| SAGIN_12 | 0.5000 | 0.5000 | 0.7308 | 0.7404 | 0.0096 | 0.7333 | 0.9115 |
| SAGIN_12 | 0.8000 | 0.2000 | 0.9402 | 0.9402 | 0.0000 | 0.9423 | 0.9944 |
| SAGIN_12 | 0.9000 | 0.1000 | 0.9746 | 0.9746 | 0.0000 | 0.9712 | 0.9990 |
| SAGIN_24 | 0.5000 | 0.5000 | 0.8276 | 0.8276 | 0.0000 | 0.8275 | 0.9418 |
| SAGIN_24 | 0.8000 | 0.2000 | 0.9568 | 0.9568 | 0.0000 | 0.9570 | 0.9957 |
| SAGIN_24 | 0.9000 | 0.1000 | 0.9784 | 0.9784 | 0.0000 | 0.9742 | 0.9990 |

| design | delta | r_sat | kappa_imp | p_imp |
|---|---|---|---|---|
| SAGIN_6 | 0.0100 | 0.9080 | 0.8249 | 0.1751 |
| SAGIN_6 | 0.0500 | 0.7863 | 0.5924 | 0.4076 |
| SAGIN_12 | 0.0100 | 0.9255 | 0.6947 | 0.3053 |
| SAGIN_12 | 0.0500 | 0.8163 | 0.5759 | 0.4241 |
| SAGIN_24 | 0.0100 | 0.9393 | 0.6289 | 0.3711 |
| SAGIN_24 | 0.0500 | 0.8443 | 0.5167 | 0.4833 |

**(b) purchase rules at kappa = 0.8 (mean over random seeds where applicable)**
| design | strategy | r | eps | net | regret_pct |
|---|---|---|---|---|---|
| SAGIN_12 | fixed | 0.625 | 0.801 | 0.676 | 0.130 |
| SAGIN_12 | oracle | 0.942 | 0.994 | 0.806 | 0.000 |
| SAGIN_12 | ours_quantile | 0.940 | 0.994 | 0.806 | 0.000 |
| SAGIN_12 | random | 0.514 | 0.737 | 0.634 | 0.173 |
| SAGIN_12 | saturation_1pct | 0.925 | 0.990 | 0.805 | 0.001 |
| SAGIN_12 | saturation_5pct | 0.816 | 0.950 | 0.787 | 0.019 |
| SAGIN_24 | fixed | 0.625 | 0.773 | 0.648 | 0.157 |
| SAGIN_24 | oracle | 0.957 | 0.996 | 0.804 | 0.000 |
| SAGIN_24 | ours_quantile | 0.957 | 0.996 | 0.804 | 0.000 |
| SAGIN_24 | random | 0.514 | 0.702 | 0.599 | 0.206 |
| SAGIN_24 | saturation_1pct | 0.939 | 0.990 | 0.802 | 0.002 |
| SAGIN_24 | saturation_5pct | 0.844 | 0.950 | 0.781 | 0.023 |
| SAGIN_6 | fixed | 0.625 | 0.820 | 0.695 | 0.115 |
| SAGIN_6 | oracle | 0.908 | 0.990 | 0.808 | 0.000 |
| SAGIN_6 | ours_quantile | 0.906 | 0.989 | 0.808 | 0.000 |
| SAGIN_6 | random | 0.514 | 0.759 | 0.657 | 0.153 |
| SAGIN_6 | saturation_1pct | 0.908 | 0.990 | 0.808 | 0.000 |
| SAGIN_6 | saturation_5pct | 0.786 | 0.950 | 0.793 | 0.016 |

**(c1) protected-set strategies, constellation (mean eps_P over networks)**
| strategy | eps_lambda_0.1 | eps_lambda_0.2 | eps_lambda_0.3 |
|---|---|---|---|
| betweenness | 0.3118 | 0.3873 | 0.4812 |
| capability | 0.2730 | 0.3005 | 0.3460 |
| degree | 0.2800 | 0.3053 | 0.3481 |
| efficiency | 0.3153 | 0.3666 | 0.4404 |
| oracle | 0.3418 | 0.3583 | 0.4870 |
| ours_profile_greedy | 0.2846 | 0.3109 | 0.3472 |
| random | 0.2653 | 0.2849 | 0.3106 |
| schneider | 0.2879 | 0.3164 | 0.3645 |

**(c2) protected-set strategies, SAGIN3 (mean eps_P over networks)**
| strategy | eps_lambda_0.1 | eps_lambda_0.2 | eps_lambda_0.3 |
|---|---|---|---|
| betweenness | 0.4282 | 0.4609 | 0.5132 |
| capability | 0.3273 | 0.3318 | 0.3319 |
| degree | 0.3273 | 0.3469 | 0.3568 |
| efficiency | 0.4288 | 0.4626 | 0.5006 |
| oracle | 0.4326 | 0.4653 | 0.5132 |
| ours_profile_greedy | 0.3273 | 0.3577 | 0.3546 |
| random | 0.3231 | 0.3255 | 0.3668 |
| schneider | 0.3660 | 0.4033 | 0.4595 |

Oracle coverage: {'exhaustive': 10, 'greedy_shortlist12+best_of_strategies': 9}
### T7 draft (E8): capacity and real threats

**(a) real-threat scenarios and safety margins**
| network | scenario | N | epsilon | margin_vs_best_envelope | margin_vs_single_greedy | retention_at_event | event_q |
|---|---|---|---|---|---|---|---|
| Iridium-24 | greedy_label | 24 | 0.2622 | 0.5100 | 0.0000 | 0.4583 | -- |
| Iridium-24 | greedy_degree | 24 | 0.2049 | 0.1800 | -0.2185 | 0.4583 | -- |
| Iridium-24 | greedy_betweenness | 24 | 0.1771 | 0.0200 | -0.3245 | 0.3750 | -- |
| Iridium-24 | envelope_best_of_variants | 24 | 0.1736 | 0.0000 | -0.3377 | 0.3750 | -- |
| Iridium-24 | hub | 24 | 0.2361 | 0.3600 | -0.0993 | 0.4583 | 0.1250 |
| Iridium-24 | debris | 24 | 0.3542 | 1.0400 | 0.3510 | 0.5833 | 0.2083 |
| Iridium-24 | random | 24 | 0.3600 | 1.0733 | 0.3731 | 0.7083 | 0.1250 |
| Starlink-49-batch | greedy_label | 49 | 0.4347 | 0.4895 | 0.0000 | 0.2000 | 0.8163 |
| Starlink-49-batch | greedy_degree | 49 | 0.3000 | 0.0280 | -0.3099 | 0.2000 | 0.8163 |
| Starlink-49-batch | greedy_betweenness | 49 | 0.3490 | 0.1958 | -0.1972 | 0.2000 | 0.8163 |
| Starlink-49-batch | envelope_best_of_variants | 49 | 0.2918 | 0.0000 | -0.3286 | 0.2000 | 0.8163 |
| Starlink-49-batch | storm | 49 | 0.5327 | 0.8252 | 0.2254 | 0.2000 | 0.8163 |
| Starlink-49-batch | random | 49 | 0.6687 | 1.2914 | 0.5383 | 0.4000 | 0.8163 |

**(b) service-level capacity functional Phi_dem (10 demand draws, cluster bootstrap 95% CI)**
| design | N | n_draws | eps_topological | eps_dem_mean | ci_lo | ci_hi | phi0_mean | mf_over_dem_ratio |
|---|---|---|---|---|---|---|---|---|
| SAGIN_6 | 98 | 10 | 0.3114 | 0.0299 | 0.0196 | 0.0418 | 2594.4344 | 6.6472 |
| SAGIN_12 | 104 | 10 | 0.2825 | 0.0348 | 0.0201 | 0.0560 | 2930.7738 | 6.6364 |
| SAGIN_24 | 116 | 10 | 0.2313 | 0.0184 | 0.0162 | 0.0206 | 2768.7021 | 7.4061 |