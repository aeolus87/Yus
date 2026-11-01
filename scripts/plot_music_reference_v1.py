"""Fixed-bank diagnostic: accepted references, not a replacement gate."""
import json
from pathlib import Path

import matplotlib.pyplot as plt

root=Path('benchmarks/results')
s=json.loads((root/'music-reference-v1-summary.json').read_text())
rows=s['queries']; labels=[r['anchor_id'].replace('mtop-en-','') for r in rows]
colors=['#236a89' if not r['original_positive_accepted'] else '#9da4ad' for r in rows]
fig,axes=plt.subplots(1,2,figsize=(11,7),sharey=True)
for ax,key,denominator,title in zip(axes,['same_root_accepted','other_root_accepted'],[18,187],
        ['Music references accepted · out of18','Other-root references accepted · out of187']):
    values=[r[key] for r in rows]; ax.barh(range(15),values,color=colors,height=.68)
    for i,v in enumerate(values): ax.text(v+.25,i,f'{v}/{denominator}',va='center',fontsize=8)
    ax.set_title(title,loc='left',fontsize=11,pad=14)
    ax.set_xlabel('Accepted reference count at unchanged cutoff')
    ax.spines[['top','right']].set_visible(False); ax.set_axisbelow(True); ax.xaxis.grid(True,alpha=.15)
axes[0].set_xlim(0,21);axes[0].set_xticks([0,6,12,18]);axes[1].set_xlim(0,78)
axes[0].set_yticks(range(15),labels,fontsize=8);axes[0].invert_yaxis()
axes[0].set_ylabel('Original held music query · source ID')
fig.suptitle('Music failures: reference dependence and competing matches',x=.17,ha='left',fontsize=14)
fig.text(.17,.89,'Blue: four originally rejected pairs. Same teacher and cutoff; no repair or requalification.',fontsize=10)
fig.text(.17,.055,'Source: one MTOP fitting-fold diagnostic · 15 queries ×205 references · 3,075 dependent pairs.\n'
         'Selecting a passing same-root reference uses gold information. Every query also accepts a wrong-root reference.',fontsize=9,color='#444444')
fig.subplots_adjust(left=.17,right=.98,top=.82,bottom=.15,wspace=.17)
fig.savefig(root/'music-reference-v1-results.png',dpi=180);fig.savefig(root/'music-reference-v1-results.svg')
p=root/'music-reference-v1-results.svg';p.write_text('\n'.join(x.rstrip() for x in p.read_text().splitlines())+'\n')
