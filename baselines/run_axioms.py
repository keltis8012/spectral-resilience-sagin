# -*- coding: utf-8 -*-
"""run_axioms.py -- axiom-conformance audit of the candidate scores (section 7.3).

For every candidate score the audit answers three questions:
  (1) is it a function of the failure profile rho (i.e. can it be audited at all)?
  (2) if yes, which axiom of A1-A5 does it violate, and with which witness?
  (3) if no, does it at least satisfy the monotone extension implied by A1
      (it may not decrease under single-edge augmentation)?  Counted in
      augmentation_monotonicity.csv.

The two analytic witnesses are recomputed here (closed form, no sampling):
  * vertex integrity violates A5 (mixture affinity):  I(rho)=min_q[q+rho(q)],
    rho1=(1-2q)^+, rho2=1-sqrt(q), lambda=1/2.
  * the Xiao proxy is the one-point functional rho(1/N) = eps_{delta_{1/N}} and
    violates A4 (standby concavity): with rho(q)=(1-q)^2 and c=1/N,
    f(lambda)=eps(R_lambda rho)=(1-c+lambda)^2 on [0,c] then 1, which is convex
    on [0,c].
  * Schneider R read off a profile is admissible up to an affine shift; the shift
    breaks the sharp normalisation A1(iii): sup_{P in cone} R = 1 - 1/N < 1.

Writes ../outputs/baselines/axiom_conformance.csv
Run:  python run_axioms.py
"""
import csv
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding='utf-8')
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(os.path.join(HERE, '..', 'outputs', 'baselines'))


def I_int(rho, q):
    return float(np.min(q + rho(q)))


def concavity_defect(f, lam):
    """max positive second difference of f on the grid lam (0 if concave)."""
    f = np.asarray(f, dtype=float)
    d2 = f[2:] - 2 * f[1:-1] + f[:-2]
    return float(np.max(d2))


def vi_witness():
    q = np.linspace(0.0, 1.0, 4001)
    r1 = np.clip(1.0 - 2.0 * q, 0.0, None)
    r2 = 1.0 - np.sqrt(q)
    r3 = 0.5 * r1 + 0.5 * r2
    I1, I2, I3 = I_int(lambda x: np.clip(1 - 2 * x, 0, None), q), \
        I_int(lambda x: 1 - np.sqrt(x), q), \
        I_int(lambda x: 0.5 * np.clip(1 - 2 * x, 0, None) + 0.5 * (1 - np.sqrt(x)), q)
    lhs = I3
    rhs = 0.5 * I1 + 0.5 * I2
    return dict(kind='A5', rho1='(1-2q)^+', rho2='1-sqrt(q)', alpha=0.5,
                value_mixture=lhs, value_convex_comb=rhs, violation=lhs - rhs)


def xiao_witness(N=40):
    # rho(q) = (1-q)^2 in the cone; f(lam) = eps_{delta_c}(R_lam rho).
    # For c = 1/N: f(lam) = (1-c+lam)^2 on [0,c] and 1 on (c,1].
    # f'' = +2 on (0,c), i.e. the standby curve is strictly convex there, so A4
    # (standby concavity) fails.
    c = 1.0 / N
    lam = np.linspace(0.0, 1.0, 200001)
    f = np.where(lam <= c, (1.0 - c + lam) ** 2, 1.0)
    # secant-slope check (analytic): slope on [0, c/2] vs on [c/2, c]
    f0, fh, fc = (1 - c) ** 2, (1 - c / 2) ** 2, 1.0
    slope1 = (fh - f0) / (c / 2)
    slope2 = (fc - fh) / (c / 2)
    return dict(kind='A4', N=N, c=c, f_second_derivative=2.0,
                slope_first_half=slope1, slope_second_half=slope2,
                max_second_difference=concavity_defect(f, lam))


def schneider_range(N=40):
    q = np.arange(N + 1) / N
    rho = np.ones(N + 1)
    rho[0] = 1.0
    rho[-1] = 0.0
    R = float(np.mean(rho[1:]))
    return dict(kind='A1(iii)', N=N, sup_R=R, one_minus_1_over_N=(N - 1.0) / N)


def load_counts():
    path = os.path.join(OUT, 'augmentation_monotonicity.csv')
    if not os.path.exists(path):
        return {}
    with open(path, encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))
    metrics = [k for k in rows[0] if k not in ('graph', 'kind', 'n_cand')
               and not k.startswith('maxdrop_')]
    ncand = sum(int(r['n_cand']) for r in rows)
    return {m: (sum(int(r[m]) for r in rows), ncand) for m in metrics}


def main():
    vi = vi_witness()
    xw = xiao_witness()
    sr = schneider_range()
    cnt = load_counts()
    wit = {}
    wpath = os.path.join(OUT, 'witness_augmentations.csv')
    if os.path.exists(wpath):
        with open(wpath, encoding='utf-8') as fh:
            for r in csv.DictReader(fh):
                wit[int(r['step'])] = r
    d = {}
    for k in ('H_deg', 'E_glob', 'natconn', 'lambda2', 'R_attack'):
        try:
            d[k] = float(wit.get(4, {}).get('d_' + k, 'nan'))
        except (TypeError, ValueError):
            d[k] = float('nan')

    rows = [
        dict(key='eps', label='spectral score, phi = 1 (this paper)',
             source='this paper, T1-T5', input='profile',
             profile_function='yes', admissible='yes', violated='none',
             witness='epsilon_{phi=1} = R + 1/(2N) on realised profiles (T5)',
             implementation='faithful', monotone_violations='-'),
        dict(key='R_profile', label='Schneider robustness index R (read off the profile)',
             source='schneider2011', input='profile', profile_function='yes',
             admissible='affine image', violated='A1(iii) sharp normalisation',
             witness='sup over the cone R = 1-1/N = %.3f at N=%d; identity '
                     'R = eps - 1/(2N) (T5)' % (sr['sup_R'], sr['N']),
             implementation='faithful', monotone_violations='-'),
        dict(key='R_attack', label='Schneider R under adaptive degree attack',
             source='schneider2011', input='graph', profile_function='no',
             admissible='no', violated='not a profile functional',
             witness='4 profile-preserving augmentations move R (max |dR| = %.4f)'
                     % abs(d.get('R_attack', float('nan'))),
             implementation='faithful',
             monotone_violations='%d/%d decrease' % cnt.get('R_attack', (0, 0))),
        dict(key='H_deg', label='normalised degree entropy',
             source='heuristic; Shannon form as in gao2018 Eq.(9), zhou2025 Eq.(27)',
             input='graph', profile_function='no', admissible='no',
             violated='A1 monotone extension / not a profile functional',
             witness='4 profile-preserving augmentations move H (max |dH| = %.4f)'
                     % abs(d.get('H_deg', float('nan'))),
             implementation='faithful',
             monotone_violations='%d/%d decrease' % cnt.get('H_deg', (0, 0))),
        dict(key='E_glob', label='Latora-Marchiori global efficiency',
             source='latora2001', input='graph', profile_function='no',
             admissible='no', violated='not a profile functional',
             witness='4 profile-preserving augmentations move E (max |dE| = %.4f)'
                     % abs(d.get('E_glob', float('nan'))),
             implementation='faithful',
             monotone_violations='%d/%d decrease' % cnt.get('E_glob', (0, 0))),
        dict(key='VI_norm', label='normalised vertex integrity',
             source='goddard1990', input='profile', profile_function='yes',
             admissible='no', violated='A5 mixture affinity',
             witness='I(mixture) = %.4f > 0.5 I(rho1) + 0.5 I(rho2) = %.4f'
                     % (vi['value_mixture'], vi['value_convex_comb']),
             implementation='greedy evaluation (upper bound on exact I)',
             monotone_violations='-'),
        dict(key='natconn', label='natural connectivity',
             source='wu2010', input='graph', profile_function='no',
             admissible='no', violated='not a profile functional; unbounded in N',
             witness='4 profile-preserving augmentations move it (max |d| = %.4f)'
                     % abs(d.get('natconn', float('nan'))),
             implementation='faithful',
             monotone_violations='%d/%d decrease' % cnt.get('natconn', (0, 0))),
        dict(key='lambda2', label='algebraic connectivity (Fiedler value)',
             source='fiedler1973', input='graph', profile_function='no',
             admissible='no', violated='not a profile functional; unbounded in N',
             witness='4 profile-preserving augmentations move it (max |d| = %.4f)'
                     % abs(d.get('lambda2', float('nan'))),
             implementation='faithful',
             monotone_violations='%d/%d decrease' % cnt.get('lambda2', (0, 0))),
        dict(key='zhou', label='Zhou 2025 time-varying resilience Re (proxy)',
             source='zhou2025 Eqs.(21)-(28)', input='graph + removal order',
             profile_function='no', admissible='no',
             violated='not a profile functional (k-shell/importance entropy)',
             witness='importance entropy needs the shell decomposition, not rho',
             implementation='proxy: PC=1, w=1, f=0, Q=KS*deg', monotone_violations='-'),
        dict(key='guo', label='Guo 2025 SATB service retention (proxy)',
             source='guo2025 Eqs.(5)-(7)', input='graph',
             profile_function='no', admissible='no',
             violated='not a profile functional (betweenness-ranked attack)',
             witness='ranking depends on betweenness, not on rho',
             implementation='proxy: single window, SATB=betweenness, all pairs active',
             monotone_violations='-'),
        dict(key='xiao', label='Xiao 2025 absorption capability R_A (proxy)',
             source='xiao2025 Eqs.(7)-(10)', input='profile', profile_function='yes',
             admissible='no', violated='A4 standby concavity; A1(iii)',
             witness='equals rho(1/N) = eps_{delta_{1/N}}; with rho=(1-q)^2 and '
                     'c=1/N the standby curve has f-second-derivative +%.1f on '
                     '[0,c] (secant slopes %.2f then %.2f): convex, so A4 fails'
                     % (xw['f_second_derivative'], xw['slope_first_half'],
                        xw['slope_second_half']),
             implementation='proxy: Y=GCC, v_d=eta_d, w=1/2; R_D/R_C/R_T omitted',
             monotone_violations='-'),
        dict(key='gao', label='Gao 2018 structure entropy (auxiliary)',
             source='gao2018 Eqs.(1)-(9)', input='graph',
             profile_function='no', admissible='no',
             violated='not a profile functional',
             witness='LFB/edge-criticality weighting is graph-level, not profile-level',
             implementation='proxy: LFB depth n = N-1', monotone_violations='-'),
    ]
    path = os.path.join(OUT, 'axiom_conformance.csv')
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print('VI A5 witness: I(mixture)=%.4f  vs convex combination %.4f  (violation %.4f)'
          % (vi['value_mixture'], vi['value_convex_comb'], vi['violation']))
    print('Xiao A4 witness (N=%d, c=%.3f): f2=+%.1f on [0,c]; secant slopes '
          '%.2f then %.2f (convex: A4 fails)'
          % (xw['N'], xw['c'], xw['f_second_derivative'],
             xw['slope_first_half'], xw['slope_second_half']))
    print('Schneider range witness: sup R = %.4f = 1 - 1/N  (N=%d)'
          % (sr['sup_R'], sr['N']))
    print('wrote', path)


if __name__ == '__main__':
    main()
