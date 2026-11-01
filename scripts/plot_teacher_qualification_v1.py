"""Closed teacher study: distinguish pair gains from category retention failure."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path('benchmarks/results')
s = json.loads((root/'teacher-qualification-v1-summary.json').read_text())
methods = ['cosine', 'control', 'teacher']
labels = ['Cosine', 'Affine cosine', 'Joint teacher']
colors = ['#a8adb5', '#626b76', '#236a89']
fig, axes = plt.subplots(1, 3, figsize=(12, 4.8))
for ax, stratum in zip(axes[:2], ['hard', 'random']):
    values = [np.mean([f['strata'][stratum]['macro'][m]['negative_acceptance'] for f in s['folds']])*100 for m in methods]
    ax.bar(labels, values, color=colors, width=.62)
    for i,v in enumerate(values): ax.text(i,v+1.5,f'{v:.2f}',ha='center',fontsize=10)
    ax.set_title(('Look-alike' if stratum=='hard' else 'Random')+' different-root pairs accepted',fontsize=10,loc='left',pad=15)
    ax.set_ylabel('Equal-root mean (%) · lower better')
music = next(r for f in s['folds'] for r in f['strata']['hard']['per_label'] if r['label']=='IN:GET_TRACK_INFO_MUSIC')
values = [music[m]['positive_acceptance']*100 for m in methods]
axes[2].bar(labels,values,color=colors,width=.62)
for i,v in enumerate(values): axes[2].text(i,v+1.5,f'{v:.2f}',ha='center',fontsize=10)
axes[2].set_title('Music-information same-root pairs retained',fontsize=10,loc='left',pad=15)
axes[2].set_ylabel('One root / 15 positives (%) · higher better')
axes[2].axhline(90,color='#444444',linestyle='--',linewidth=1)
axes[2].text(1.18,91,'Required ≥90%',fontsize=8,ha='left')
for ax in axes:
    ax.set_ylim(0,110); ax.set_yticks([0,25,50,75,100]); ax.set_xlabel('Fixed scoring method')
    ax.tick_params(axis='x',labelsize=8); ax.spines[['top','right']].set_visible(False)
    ax.set_axisbelow(True); ax.yaxis.grid(True,alpha=.15)
fig.suptitle('Teacher qualification: stronger pair discrimination, category guard fails',x=.055,ha='left',fontsize=14)
fig.text(.055,.835,'Qualification: FAIL. Semantic endorsement also blocked. No student training.',fontsize=10)
fig.text(.055,.055,'Source: cached MTOP fitting task · 468 anchors / 1,404 pairs · 18 roots / 3 overlapping folds.\n'
         'Fixed references, positive calibration. Pair acceptance is not unsupported-request acceptance.',fontsize=9,color='#444444')
fig.subplots_adjust(left=.06,right=.985,top=.73,bottom=.24,wspace=.35)
fig.savefig(root/'teacher-qualification-v1-results.png',dpi=180)
fig.savefig(root/'teacher-qualification-v1-results.svg')
p=root/'teacher-qualification-v1-results.svg'
p.write_text('\n'.join(line.rstrip() for line in p.read_text().splitlines())+'\n')
