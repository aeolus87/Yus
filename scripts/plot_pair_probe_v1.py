"""Render the closed pair-feasibility experiment, not request-level OOD results."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path('benchmarks/results')
s = json.loads((root/'pair-probe-v1-summary.json').read_text())
methods = ['cosine', 'control', 'linear']
labels = ['Cosine', 'Affine cosine', 'Linear checker']
colors = ['#a8adb5', '#626b76', '#236a89']
fig, axes = plt.subplots(1, 3, figsize=(12, 4.8))
for ax, metric, title in zip(axes, ['auc', 'negative_acceptance', 'positive_acceptance'],
                             ['Pair ranking AUROC · higher better',
                              'Different-root pairs accepted · lower better',
                              'Same-root pairs accepted · higher better']):
    values = [np.mean([f['macro'][m][metric] for f in s['folds']])*100 for m in methods]
    bars = ax.bar(labels, values, color=colors, width=.62)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x()+bar.get_width()/2, value+1.5, f'{value:.2f}', ha='center', fontsize=10)
    ax.set_ylim(0, 110)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_title(title, fontsize=10, loc='left', pad=15)
    ax.set_ylabel('Equal-label mean (%)')
    ax.set_xlabel('Fixed scoring method')
    ax.tick_params(axis='x', labelsize=8)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, alpha=.15)
axes[0].axhline(50, color='#666666', linestyle=':', linewidth=1)
fig.suptitle('Pair probe v1: better ranking, insufficient rejection gain', x=.055, ha='left', fontsize=15)
fig.text(.055, .835, 'Frozen advance screen: FAIL. No model replacement.', fontsize=11)
fig.text(.055, .055,
         'Source: original cached MTOP fitting data · 468 held-label anchors / 936 pairs · 18 roots / 3 overlapping folds.\n'
         'Shared reference banks; positive-pair calibration. Different-root pairs are not unsupported user requests.',
         fontsize=9, color='#444444')
fig.subplots_adjust(left=.06, right=.985, top=.73, bottom=.24, wspace=.35)
fig.savefig(root/'pair-probe-v1-results.png', dpi=180)
fig.savefig(root/'pair-probe-v1-results.svg')
p = root/'pair-probe-v1-results.svg'
p.write_text('\n'.join(line.rstrip() for line in p.read_text().splitlines())+'\n')
