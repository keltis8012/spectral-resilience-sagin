# -*- coding: utf-8 -*-
"""Build the manuscript table drafts from the E6/E7/E8 CSV outputs.

Writes a single markdown snippet (results/table_drafts.md) and prints it, so
that every table cell is generated from a CSV rather than typed by hand.
"""
import os
import sys
import json
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import apps_common as C

OUT = C.OUT_DIR
RES = C.RES_DIR


def md(df, floatfmt='{:.4f}'):
    cols = list(df.columns)
    lines = ['| ' + ' | '.join(str(c) for c in cols) + ' |',
             '|' + '|'.join(['---'] * len(cols)) + '|']
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                cells.append(floatfmt.format(v) if np.isfinite(v) else '--')
            else:
                cells.append(str(v))
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def table_t6():
    out = ['### T6 draft (E7): decision and allocation', '']
    # (a) r*(kappa) and saturation
    rs = pd.read_csv(os.path.join(OUT, 'e7_rstar.csv'))
    sat = pd.read_csv(os.path.join(OUT, 'e7_saturation.csv'))
    out.append('**(a) stand-by quantile r*(kappa) and cost-blind saturation rules**')
    sub = rs[rs.kappa.isin([0.5, 0.8, 0.9])][['design', 'kappa', 'p_price', 'r_lo', 'r_hi',
                                              'plateau_width', 'r_oracle', 'eps_oracle']]
    out.append(md(sub))
    out.append('')
    sat2 = sat[['design', 'delta', 'r_sat', 'kappa_imp', 'p_imp']]
    out.append(md(sat2))
    out.append('')
    # (b) budget-rule regret at a representative price
    bud = pd.read_csv(os.path.join(OUT, 'e7_budget_strategies.csv'))
    b = bud[np.isclose(bud.kappa, 0.8)].copy()
    b['strategy'] = b.strategy.str.replace(r'_\d+$', '', regex=True)
    agg = b.groupby(['design', 'strategy']).agg(r=('r', 'mean'),
                                                eps=('eps', 'mean'),
                                                net=('net', 'mean'),
                                                regret_pct=('regret_pct', 'mean')).reset_index()
    out.append('**(b) purchase rules at kappa = 0.8 (mean over random seeds where applicable)**')
    out.append(md(agg, floatfmt='{:.3f}'))
    out.append('')
    # (c) protection strategies, aggregated
    pro = pd.read_csv(os.path.join(OUT, 'e7_protection.csv'))
    pro['eps_gain'] = pro.eps_uniform
    for fam in ['constellation', 'SAGIN3']:
        s = pro[pro.family == fam]
        agg = s.groupby(['strategy']).agg(
            eps_lambda0_1=('eps_uniform', lambda x: np.nan),
        )
        # pivot by lambda
        pv = s.pivot_table(index='strategy', columns='lambda', values='eps_uniform',
                           aggfunc='mean')
        pv.columns = ['eps_lambda_' + str(c) for c in pv.columns]
        out.append('**(c%d) protected-set strategies, %s (mean eps_P over networks)**'
                   % (1 if fam == 'constellation' else 2, fam))
        out.append(md(pv.reset_index()))
        out.append('')
    # oracle coverage
    orc = pro[pro.strategy == 'oracle'].copy()
    if len(orc):
        out.append('Oracle coverage: ' + str(orc.oracle_type.value_counts().to_dict()))
    return out


def table_t7():
    out = ['### T7 draft (E8): capacity and real threats', '']
    t7 = pd.read_csv(os.path.join(OUT, 'e8_t7_safety_margin.csv'))
    out.append('**(a) real-threat scenarios and safety margins**')
    out.append(md(t7, floatfmt='{:.4f}'))
    out.append('')
    dem = pd.read_csv(os.path.join(OUT, 'e8_phi_dem.csv'))
    dem2 = dem[['design', 'N', 'n_draws', 'eps_topological', 'eps_dem_mean', 'ci_lo', 'ci_hi',
                'phi0_mean', 'mf_over_dem_ratio']].copy()
    out.append('**(b) service-level capacity functional Phi_dem (10 demand draws, '
               'cluster bootstrap 95% CI)**')
    out.append(md(dem2))
    return out


def table_e6():
    with open(os.path.join(OUT, 'e6_summary.json'), encoding='utf-8') as fh:
        s = json.load(fh)
    out = ['### E6 (certification) headline numbers', '']
    for st in s['statistics']:
        out.append('- %s: n=%d, Spearman(rho1*Delta, capture_lb)=%.3f (p=%.2e), '
                   'capture_lb median %.4f (range %.4f-%.4f)'
                   % (st['tag'], st['n'], st['spearman_rho1Delta_capture'],
                      st['p_value'], st['capture_median'], st['capture_min'],
                      st['capture_max']))
    pb = s['panel_b']
    out.append('- exact panel: %d resolved (N,k) points; max(L-exact)=%.1e, '
               'max(exact-greedy)=%.1e; exact capture median %.3f (%.3f-%.3f)'
               % (pb['n'], pb['max_L_over_exact'], pb['max_exact_over_greedy'],
                  pb['capture_exact_median'], pb['capture_exact_min'], pb['capture_exact_max']))
    out.append('')
    return out


def main():
    lines = ['# Table drafts generated from CSV (do not edit by hand)', '']
    try:
        lines += table_e6()
    except Exception as e:
        lines += ['E6: ' + str(e), '']
    try:
        lines += table_t6()
    except Exception as e:
        lines += ['T6: ' + str(e), '']
    try:
        lines += table_t7()
    except Exception as e:
        lines += ['T7: ' + str(e), '']
    txt = '\n'.join(lines)
    p = os.path.join(RES, 'table_drafts.md')
    with open(p, 'w', encoding='utf-8') as fh:
        fh.write(txt)
    print(txt)
    print('\n->', p)


if __name__ == '__main__':
    main()
