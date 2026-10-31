"""Scientific development-curve figure; no lockbox scores enter this plot."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root=Path('benchmarks/runs/adequacy-v1')
sealed=json.loads((root/'choices-sealed.json').read_text())
protocol=json.loads((root/'protocol.json').read_text())
fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
labels={'supcon':'Contrastive','ce':'Classification (CE)','hybrid':'CE + contrastive'}
for ax,task in zip(axes,protocol['tasks']):
    for kind in protocol['objectives']:
        values=[]
        for seed in protocol['seeds']:
            r=json.loads((root/task/f'{kind}-{seed}'/'trajectory.json').read_text())
            values.append([c['selection_accuracy']*100 for c in r['checkpoints']])
        y=np.asarray(values);x=protocol['checkpoints']
        line=ax.plot(x,y.mean(axis=0),marker='o',label=labels[kind])[0]
        ax.fill_between(x,y.min(axis=0),y.max(axis=0),color=line.get_color(),alpha=.12)
    frozen=json.loads((root/task/'frozen-selection.json').read_text())['selection_accuracy']*100
    ax.axhline(frozen,color='0.45',linestyle='--',linewidth=1,label='Frozen encoder + probe')
    ax.set_xscale('log',base=2);ax.set_xticks(protocol['checkpoints'],labels=[str(x) for x in protocol['checkpoints']])
    ax.set_xlabel('Optimization updates (log2 spacing)');ax.set_ylabel('Selection accuracy (%)')
    ax.set_title(task.upper());ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False)
axes[0].legend(fontsize=8)
fig.suptitle('Adequacy v1: development curves at the selected learning rates',fontsize=12)
fig.supxlabel('Mean of three paired seeds; bands show seed min–max, not confidence intervals. Final lockboxes are excluded.',fontsize=8)
out=Path('benchmarks/results/adequacy-v1-development-curves.svg')
fig.savefig(out);fig.savefig(out.with_suffix('.png'),dpi=140);plt.close(fig)
print(out)
