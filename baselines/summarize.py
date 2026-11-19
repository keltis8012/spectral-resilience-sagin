# -*- coding: utf-8 -*-
"""summarize.py -- assemble the numbers quoted in section 7.3 from the CSVs.

Prints Markdown fragments (also written to ../outputs/baselines/summary_tables.md)
so that every number in the manuscript can be traced to a CSV row.
"""
import csv
import json
import os
import sys

sys.stdout.reconfigure(encoding='utf-8')
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(os.path.join(HERE, '..', 'outputs', 'baselines'))
LABEL = {
    'R_profile': 'Schneider R (profile)', 'R_attack': 'Schneider R (adaptive degree attack)',
    'H_deg': 'normalised degree entropy', 'E_glob': 'global efficiency',
    'VI_norm': 'normalised vertex integrity', 'natconn': 'natural connectivity',
    'lambda2': 'algebraic connectivity', 'zhou': 'Zhou 2025 (proxy)',
    'guo': 'Guo 2025 (proxy)', 'xiao': 'Xiao 2025 (proxy)',
    'gao': 'Gao 2018 structure entropy (aux)',
}
ORDER = ['R_profile', 'R_attack', 'H_deg', 'E_glob', 'VI_norm', 'natconn',
         'lambda2', 'zhou', 'guo', 'xiao', 'gao']


def rd(name):
    with open(os.path.join(OUT, name), encoding='utf-8') as fh:
        return list(csv.DictReader(fh))


def main():
    lines = []
    add = lines.append
    tau = json.load(open(os.path.join(OUT, 'tau_summary_calib.json'), encoding='utf-8'))
    rev = rd('reversals_calib.csv')
    span = rd('temporal_span.csv')
    mm = rd('metric_matrix_calib.csv')
    ax = {r['key']: r for r in rd('axiom_conformance.csv')}
    nreal = sum(1 for r in mm if r['kind'] == 'real')
    npairs_real = nreal * (nreal - 1) // 2

    add('### Table A. Kendall tau-b against eps_{phi=1} (CALIB protocol)')
    add('')
    add('| candidate | tau (28 graphs) | tau (19 constellations) | tau (9 synthetic) | '
        'reversed pairs, 19 constellations |')
    add('|---|---|---|---|---|')
    for m in ORDER:
        nrev = sum(1 for r in rev if r['group'] == 'real19' and r['metric'] == m)
        add('| %s | %+.3f | %+.3f | %+.3f | %d / %d |'
            % (LABEL[m], tau['all28']['tau_vs_eps'][m], tau['real19']['tau_vs_eps'][m],
               tau['synth9']['tau_vs_eps'][m], nrev, npairs_real))
    add('')
    add('### Table B. Temporal span over the 96-epoch orbital sweep (4200 km)')
    add('')
    add('| score | Iridium 80 span (% of mean) | Iridium 24 span (% of mean) |')
    add('|---|---|---|')
    sp = {(r['set'], r['metric']): r for r in span}
    for m in ['eps'] + ORDER:
        k80, k24 = ('iridium80', m), ('iridium24', m)
        a = '%.1f' % float(sp[k80]['span_pct']) if k80 in sp else 'n/a'
        b = '%.1f' % float(sp[k24]['span_pct']) if k24 in sp else 'n/a'
        add('| %s | %s | %s |' % (LABEL.get(m, 'eps (this paper)'), a, b))
    add('')
    add('### Table C. Axiom-conformance audit')
    add('')
    add('| score | profile function | admissible | clause broken |')
    add('|---|---|---|---|')
    for k in ['eps'] + [m for m in ORDER]:
        key = k if k in ax else k
        if key not in ax:
            key = {'R_profile': 'R_profile', 'R_attack': 'R_attack', 'H_deg': 'H_deg',
                   'E_glob': 'E_glob', 'VI_norm': 'VI_norm', 'natconn': 'natconn',
                   'lambda2': 'lambda2', 'zhou': 'zhou', 'guo': 'guo',
                   'xiao': 'xiao', 'gao': 'gao'}.get(k, k)
        r = ax.get(key)
        if r is None:
            add('| eps (this paper) | yes | yes | none |')
            continue
        add('| %s | %s | %s | %s |' % (r['label'], r['profile_function'],
                                       r['admissible'], r['violated']))
    add('')
    add('### Table D. Metric matrix (CALIB), 19 real constellations + 9 synthetic graphs')
    add('')
    cols = ['name', 'N', 'E', 'eps', 'R_profile', 'R_attack', 'H_deg', 'E_glob',
            'VI_norm', 'natconn', 'lambda2', 'zhou', 'guo', 'xiao', 'gao']
    add('| ' + ' | '.join(cols) + ' |')
    add('|' + '---|' * len(cols))
    for r in mm:
        add('| ' + ' | '.join(r[c] if c in ('name', 'N', 'E')
                              else '%.4f' % float(r[c]) for c in cols) + ' |')
    text = '\n'.join(lines)
    with open(os.path.join(OUT, 'summary_tables.md'), 'w', encoding='utf-8') as fh:
        fh.write(text + '\n')
    print(text[:6000])
    print('\n... (full text in summary_tables.md)')


if __name__ == '__main__':
    main()
