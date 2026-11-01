"""Complete frozen crossing; no best-reference selection."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root=Path('benchmarks/results')
s=json.loads((root/'crossed-reference-v1-summary.json').read_text())
models=['parent','replay','repair'];cells=['old_old','old_new','new_old','new_new']
counts=np.array([[s['records'][a]['cells'][c]['correct'] for c in cells] for a in models])
fig,ax=plt.subplots(figsize=(10,4.8))
ax.imshow(counts,cmap='Blues',vmin=0,vmax=36,aspect='auto')
ax.set_xticks(range(4),['Old queries\nOld references','Old queries\nNew references','New queries\nOld references','New queries\nNew references'])
ax.set_yticks(range(3),['Unchanged parent','Replay continuation','Targeted repair'])
ax.tick_params(length=0,pad=12)
for i in range(3):
    for j in range(4):
        ax.text(j,i,f'{counts[i,j]} / 36',ha='center',va='center',fontsize=17,color='white' if counts[i,j]>=25 else '#102b44')
ax.set_xticks(np.arange(-.5,4,1),minor=True);ax.set_yticks(np.arange(-.5,3,1),minor=True)
ax.grid(which='minor',color='white',linewidth=3);ax.tick_params(which='minor',length=0)
for spine in ax.spines.values():spine.set_visible(False)
fig.suptitle('Reference effects depend on the queries — no bank selected',fontsize=15,y=.98)
fig.text(.5,.095,'New queries + old references, timer creation: parent 7/12; replay 7/12; repair 6/12.',ha='center',fontsize=10)
fig.text(.5,.035,'Retrospective authored examples. Prior teacher qualification and weather-preservation failures remain unchanged.',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.16,1,.94))
for ext in ['png','svg']:fig.savefig(root/f'crossed-reference-v1-results.{ext}',dpi=170,facecolor='white')
p=root/'crossed-reference-v1-results.svg';p.write_text('\n'.join(x.rstrip() for x in p.read_text().splitlines())+'\n')
