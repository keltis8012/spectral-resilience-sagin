
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), 'figures_core', 'fig_power.pdf')
V1 = json.load(open(os.path.join(HERE, 'V1_case_profile.json')))
V5 = json.load(open(os.path.join(HERE, 'V5_integer_ratio.json')))
V2 = json.load(open(os.path.join(HERE, 'V2_prob_decision.json')))
plt.rcParams.update({'font.size': 8, 'font.family': 'DejaVu Sans', 'axes.linewidth': 0.6})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.6))
names = ['IEEE24','IEEE39','IEEE118','UK']; labels = ['IEEE 24','IEEE 39','IEEE 118','UK 29']
worst = [100*(1-V1[n]['rho'][1]) for n in names]
exp = [100*(1-V5[n]['1']['E']) for n in names]
x = np.arange(4); w = 0.36
ax1.bar(x-w/2, worst, w, label='worst case, $k=1$', color='0.25')
ax1.bar(x+w/2, exp, w, label='expected, $p=1/N$', color='0.75', edgecolor='0.3')
ax1.set_xticks(x); ax1.set_xticklabels(labels); ax1.set_ylabel('demand unserved (%)')
ax1.legend(frameon=False, fontsize=7, loc='upper left'); ax1.set_ylim(0, max(worst)*1.45)
ax1.set_title('(a) worst case against expected loss', fontsize=8)
for i,(a,b) in enumerate(zip(worst,exp)): ax1.text(i, max(a,b)+0.45, f'{a/b:.1f}x', ha='center', fontsize=7)
d = V2['decision']['IEEE39']['rows']
rules = ['worst','load','degree','betw']; rlab = ['worst case','load','degree','betweenness']
xs = np.array([0,1]); w2 = 0.2
for j,rl in enumerate(rules):
    ax2.bar(xs + (j-1.5)*w2, [d['1'][rl], d['3'][rl]], w2, label=rlab[j])
ax2.set_xticks(xs); ax2.set_xticklabels(['$k=1$','$k=3$'])
ax2.set_ylabel('removable unserved demand removed (%)')
ax2.set_title('(b) protection gain, IEEE 39-bus', fontsize=8)
ax2.legend(frameon=False, fontsize=6, ncol=2)
plt.tight_layout(); plt.savefig(OUT, bbox_inches='tight')
print('figure rewritten from V2/V5/V1')
print('  worst:', [round(w,1) for w in worst]); print('  exp:', [round(e,1) for e in exp])
