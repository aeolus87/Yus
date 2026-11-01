"""Authored stress audit: fixed-label confusion and matched-context counts."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root=Path('benchmarks/results');s=json.loads((root/'operation-topic-v1-summary.json').read_text())
classes=['music_duration','timer_remaining','timer_create'];labels=['Song duration\ninformation','Existing timer\nremaining time','Create a\nnew timer']
matrix=np.asarray([[s['confusion'][c][p] for p in classes] for c in classes])
fig,axes=plt.subplots(1,2,figsize=(11,5.5),gridspec_kw={'width_ratios':[1.25,1]})
ax=axes[0];ax.imshow(matrix,cmap='Blues',vmin=0,vmax=12)
for i in range(3):
    for j in range(3):ax.text(j,i,str(matrix[i,j]),ha='center',va='center',color='white' if matrix[i,j]>=7 else 'black',fontsize=14)
ax.set_xticks(range(3),labels,fontsize=8);ax.set_yticks(range(3),labels,fontsize=8)
ax.set_xlabel('Class selected by mean of two references');ax.set_ylabel('Authored intended class')
ax.set_title('Forced-choice counts · 12 queries per row',loc='left',fontsize=11,pad=15)
ax=axes[1];counts=[s['factor_counts']['distractor_context'][k]['correct'] for k in ['False','True']]
ax.bar(['Plain background','Added shared context'],counts,color=['#9da4ad','#236a89'],width=.6)
for i,v in enumerate(counts):ax.text(i,v+.3,f'{v}/18',ha='center',fontsize=11)
ax.set_ylim(0,20);ax.set_yticks([0,6,12,18]);ax.set_ylabel('Correct authored queries (count)')
ax.set_xlabel('Matched context condition');ax.set_title('Two opposite flips; same aggregate count',loc='left',fontsize=11,pad=15)
ax.spines[['top','right']].set_visible(False);ax.set_axisbelow(True);ax.yaxis.grid(True,alpha=.15)
fig.suptitle('Operation/topic audit: errors concentrate on song-duration requests',x=.055,ha='left',fontsize=14)
fig.text(.055,.055,'Source: 36 authored queries · 12 templated families · fixed unqualified teacher / six authored references.\n'
         'Old pair cutoff accepts 72/72 same-class and 144/144 different-class pairs. No natural-user accuracy claim.',fontsize=9,color='#444444')
fig.subplots_adjust(left=.14,right=.98,top=.78,bottom=.23,wspace=.4)
fig.savefig(root/'operation-topic-v1-results.png',dpi=180);fig.savefig(root/'operation-topic-v1-results.svg')
p=root/'operation-topic-v1-results.svg';p.write_text('\n'.join(line.rstrip() for line in p.read_text().splitlines())+'\n')
