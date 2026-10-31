"""Plot existing-score feasibility and descriptive ranking; no new gate."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
s=json.loads((root/'benchmarks/results/support-audit-v1-numeric-summary.json').read_text())
with np.load(root/'benchmarks/runs/support-audit-v1/numeric.npz',allow_pickle=False) as v:
    useful=v['frontier_useful']*100;ood=v['frontier_ood_macro']*100
fig,axes=plt.subplots(1,2,figsize=(10,4.8))
ax=axes[0];ax.plot(useful,ood,color='#415c72',linewidth=2)
ax.scatter([s['original_point']['useful']*100],[s['original_point']['ood_macro']*100],color='#b65c45',label='Original cutoff',zorder=3)
ax.axhline(10,color='#777777',linestyle='--',linewidth=1)
ax.axvline(s['oracle']['useful_floor']*100,color='#777777',linestyle=':',linewidth=1)
ax.set(xlim=(0,100),ylim=(0,100),xlabel='Valid requests correctly answered and accepted (%)',ylabel='Mean unsupported acceptance per intent (%)',title='Current cosine: no satisfactory cutoff')
ax.legend(loc='lower right',fontsize=9)
ax.text(3,94,'Retrospective development frontier',fontsize=8)
ax.text(3,14,'10% unsupported ceiling',fontsize=8)
ax=axes[1];keys=['cosine','negative_predicted_class_distance','unfiltered_ratio']
values=[s['auc'][k]['support_macro_intent']*100 for k in keys]
ax.bar(['Global\ncloseness','Chosen-class\ncloseness','Relative\nclass support'],values,color=['#8495a3','#8495a3','#415c72'],width=.65)
for i,value in enumerate(values):ax.text(i,value+1,f'{value:.2f}%',ha='center',fontsize=10)
ax.axhline(50,color='#777777',linestyle='--',linewidth=1)
ax.set(ylim=(0,100),ylabel='Macro known-vs-unknown ranking AUROC (%)',title='Relative support contains a stronger signal')
for ax in axes:ax.spines[['top','right']].set_visible(False)
fig.suptitle('Support audit: a useful lead, no model improvement claimed',fontsize=14)
fig.text(.5,.035,'Original MiniLM block 6; 1,965 known / 848 unknown development requests, 10 unknown intents\n'
         'Ranking is not classification accuracy. No ratio cutoff fitted; model, pooling and gate unchanged.\n'
         'Dotted vertical line: original useful fraction minus 0.5 points. Final data remains untouched.',ha='center',fontsize=9)
fig.subplots_adjust(top=.81,bottom=.25,wspace=.35)
p=root/'benchmarks/results/support-audit-v1-results';fig.savefig(p.with_suffix('.png'),dpi=170);fig.savefig(p.with_suffix('.svg'))
svg=p.with_suffix('.svg');svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
