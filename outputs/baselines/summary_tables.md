### Table A. Kendall tau-b against eps_{phi=1} (CALIB protocol)

| candidate | tau (28 graphs) | tau (19 constellations) | tau (9 synthetic) | reversed pairs, 19 constellations |
|---|---|---|---|---|
| Schneider R (profile) | +0.874 | +0.813 | +0.986 | 16 / 171 |
| Schneider R (adaptive degree attack) | +0.656 | +0.622 | +0.800 | 32 / 171 |
| normalised degree entropy | +0.117 | -0.275 | +0.716 | 109 / 171 |
| global efficiency | +0.361 | +0.439 | +0.174 | 48 / 171 |
| normalised vertex integrity | +0.859 | +0.813 | +0.970 | 16 / 171 |
| natural connectivity | +0.329 | +0.415 | +0.343 | 50 / 171 |
| algebraic connectivity | +0.233 | +0.275 | +0.286 | 62 / 171 |
| Zhou 2025 (proxy) | +0.181 | +0.146 | +0.299 | 73 / 171 |
| Guo 2025 (proxy) | +0.635 | +0.591 | +0.725 | 35 / 171 |
| Xiao 2025 (proxy) | +0.305 | +0.176 | +0.554 | 70 / 171 |
| Gao 2018 structure entropy (aux) | +0.011 | -0.368 | +0.629 | 117 / 171 |

### Table B. Temporal span over the 96-epoch orbital sweep (4200 km)

| score | Iridium 80 span (% of mean) | Iridium 24 span (% of mean) |
|---|---|---|
| eps (this paper) | 10.2 | 62.8 |
| Schneider R (profile) | 10.3 | 68.9 |
| Schneider R (adaptive degree attack) | 12.2 | 88.2 |
| normalised degree entropy | 1.3 | 4.8 |
| global efficiency | 4.0 | 60.2 |
| normalised vertex integrity | 11.5 | 54.8 |
| natural connectivity | 33.5 | 102.4 |
| algebraic connectivity | 30.5 | 383.4 |
| Zhou 2025 (proxy) | 11.0 | 14.7 |
| Guo 2025 (proxy) | 15.6 | 93.8 |
| Xiao 2025 (proxy) | 0.0 | 27.1 |
| Gao 2018 structure entropy (aux) | n/a | n/a |

### Table C. Axiom-conformance audit

| score | profile function | admissible | clause broken |
|---|---|---|---|
| spectral score, phi = 1 (this paper) | yes | yes | none |
| Schneider robustness index R (read off the profile) | yes | affine image | A1(iii) sharp normalisation |
| Schneider R under adaptive degree attack | no | no | not a profile functional |
| normalised degree entropy | no | no | A1 monotone extension / not a profile functional |
| Latora-Marchiori global efficiency | no | no | not a profile functional |
| normalised vertex integrity | yes | no | A5 mixture affinity |
| natural connectivity | no | no | not a profile functional; unbounded in N |
| algebraic connectivity (Fiedler value) | no | no | not a profile functional; unbounded in N |
| Zhou 2025 time-varying resilience Re (proxy) | no | no | not a profile functional (k-shell/importance entropy) |
| Guo 2025 SATB service retention (proxy) | no | no | not a profile functional (betweenness-ranked attack) |
| Xiao 2025 absorption capability R_A (proxy) | yes | no | A4 standby concavity; A1(iii) |
| Gao 2018 structure entropy (auxiliary) | no | no | not a profile functional |

### Table D. Metric matrix (CALIB), 19 real constellations + 9 synthetic graphs

| name | N | E | eps | R_profile | R_attack | H_deg | E_glob | VI_norm | natconn | lambda2 | zhou | guo | xiao | gao |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| beidou | 55 | 151 | 0.2679 | 0.2588 | 0.2066 | 0.9776 | 0.3305 | 0.5818 | 4.0980 | 0.0510 | 0.9110 | 0.1591 | 0.8545 | 0.9825 |
| eutelsat | 28 | 239 | 0.3903 | 0.3724 | 0.4145 | 0.9678 | 0.7799 | 0.8571 | 16.9574 | 0.4841 | 0.9007 | 0.2927 | 0.9286 | 0.9686 |
| galileo | 49 | 201 | 0.2276 | 0.2174 | 0.3040 | 0.9386 | 0.3479 | 0.5102 | 11.1722 | 0.0250 | 0.8012 | 0.1402 | 0.5102 | 0.9778 |
| globalstar | 28 | 35 | 0.1722 | 0.1543 | 0.2015 | 0.9866 | 0.2892 | 0.3571 | 1.2210 | 0.0568 | 0.9174 | 0.1509 | 0.7500 | 0.9887 |
| glonass | 28 | 47 | 0.1658 | 0.1480 | 0.1480 | 0.9795 | 0.3578 | 0.3571 | 1.8508 | 0.1199 | 0.8128 | 0.1367 | 0.8214 | 0.9799 |
| gps | 40 | 65 | 0.1713 | 0.1588 | 0.2019 | 0.9847 | 0.2780 | 0.4500 | 1.7062 | 0.0370 | 0.8941 | 0.1637 | 0.5500 | 0.9862 |
| hulianwang | 120 | 311 | 0.1975 | 0.1933 | 0.2340 | 0.9748 | 0.2250 | 0.4583 | 3.7030 | 0.0296 | 0.9101 | 0.1397 | 0.9417 | 0.9751 |
| intelsat | 26 | 134 | 0.2737 | 0.2544 | 0.3506 | 0.9700 | 0.6170 | 0.6538 | 10.1078 | 0.1582 | 0.9230 | 0.1763 | 0.6923 | 0.9800 |
| iridium | 80 | 384 | 0.4383 | 0.4320 | 0.3905 | 0.9711 | 0.3935 | 0.7625 | 10.7971 | 0.3548 | 0.9159 | 0.2739 | 0.9875 | 0.9716 |
| kuiper | 120 | 248 | 0.2154 | 0.2113 | 0.2171 | 0.9826 | 0.1842 | 0.4000 | 2.6404 | 0.0214 | 0.8738 | 0.1187 | 0.9667 | 0.9828 |
| oneweb | 120 | 755 | 0.4009 | 0.3968 | 0.3878 | 0.9703 | 0.3239 | 0.7258 | 17.0169 | 0.0000 | 0.9097 | 0.2278 | 0.9664 | 0.9717 |
| orbcomm | 14 | 22 | 0.2755 | 0.2398 | 0.2551 | 0.9516 | 0.4533 | 0.5714 | 2.2557 | 0.0869 | 0.8381 | 0.1711 | 0.5000 | 0.9820 |
| planet | 121 | 1193 | 0.4157 | 0.4116 | 0.3928 | 0.9882 | 0.4105 | 0.7769 | 18.9054 | 0.2505 | 0.9413 | 0.2756 | 0.9421 | 0.9882 |
| qianfan | 120 | 351 | 0.2710 | 0.2669 | 0.2786 | 0.9607 | 0.2371 | 0.5000 | 6.9306 | 0.0673 | 0.8748 | 0.2132 | 0.9750 | 0.9609 |
| sbas | 6 | 8 | 0.3333 | 0.2500 | 0.2500 | 0.9607 | 0.7333 | 0.6667 | 1.4927 | 0.4859 | 0.8831 | 0.2556 | 0.5000 | 0.9703 |
| ses | 69 | 814 | 0.4811 | 0.4739 | 0.4255 | 0.9711 | 0.6404 | 0.9565 | 26.6305 | 0.9427 | 0.9040 | 0.2873 | 0.9710 | 0.9713 |
| spire | 85 | 411 | 0.2743 | 0.2684 | 0.3232 | 0.9684 | 0.3295 | 0.5294 | 10.9260 | 0.0638 | 0.8944 | 0.1941 | 0.9765 | 0.9701 |
| starlink | 150 | 572 | 0.2213 | 0.2180 | 0.2512 | 0.9805 | 0.2133 | 0.5067 | 6.8403 | 0.0173 | 0.8904 | 0.0969 | 0.9467 | 0.9812 |
| telesat | 4 | 3 | 0.4583 | 0.3333 | 0.2500 | 0.7925 | 0.5000 | 0.8333 | 0.8247 | 0.0000 | 0.8078 | 0.1667 | 0.6667 | 0.7925 |
| K20 | 20 | 190 | 0.5000 | 0.4750 | 0.4750 | 1.0000 | 1.0000 | 1.0000 | 16.0043 | 20.0000 | 1.0000 | 0.3500 | 0.9500 | 1.0000 |
| K40 | 40 | 780 | 0.5000 | 0.4875 | 0.4875 | 1.0000 | 1.0000 | 1.0000 | 35.3111 | 40.0000 | 1.0000 | 0.3417 | 0.9750 | 1.0000 |
| star40 | 40 | 39 | 0.0369 | 0.0244 | 0.0244 | 0.6845 | 0.5250 | 0.0500 | 2.6273 | 1.0000 | 1.0000 | 0.0250 | 0.0250 | 0.0722 |
| cycle40 | 40 | 40 | 0.2744 | 0.2619 | 0.2619 | 1.0000 | 0.1832 | 0.5250 | 0.8240 | 0.0246 | 0.9828 | 0.3417 | 0.9750 | 1.0000 |
| grid6x6 | 36 | 60 | 0.3958 | 0.3819 | 0.2901 | 0.9941 | 0.3455 | 0.6944 | 1.4185 | 0.2679 | 0.8937 | 0.3191 | 0.9722 | 0.9942 |
| BA40 | 40 | 111 | 0.2500 | 0.2375 | 0.2513 | 0.9463 | 0.5240 | 0.4750 | 4.2891 | 0.9649 | 0.8531 | 0.2033 | 0.9500 | 0.9468 |
| ER40 | 40 | 101 | 0.3350 | 0.3225 | 0.2969 | 0.9724 | 0.4849 | 0.6250 | 2.7195 | 0.8123 | 0.8883 | 0.2358 | 0.9500 | 0.9727 |
| path40 | 40 | 39 | 0.2625 | 0.2500 | 0.2500 | 0.9980 | 0.1681 | 0.5250 | 0.8076 | 0.0062 | 0.9827 | 0.1772 | 0.5000 | 0.9976 |
| dumbbell | 40 | 221 | 0.2625 | 0.2500 | 0.1994 | 0.9585 | 0.3964 | 0.5250 | 11.0091 | 0.0110 | 0.8928 | 0.1918 | 0.5000 | 0.9735 |
