"""Plot the closed fixed-point diagnostic, without choosing another cutoff."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
s=json.loads((root/'benchmarks/results/relative-support-v1-summary.json').read_text())
fig,axes=plt.subplots(1,2,figsize=(10,4.8))
ax=axes[0]
with np.load(root/'benchmarks/runs/support-audit-v1/numeric.npz',allow_pickle=False) as v:
    ax.plot(v['frontier_useful']*100,v['frontier_ood_macro']*100,label='Cosine',color='#8495a3')
with np.load(root/'benchmarks/runs/relative-support-v1/development.npz',allow_pickle=False) as v:
    ax.plot(v['frontier_useful']*100,v['frontier_ood_macro']*100,label='Ratio',color='#415c72')
for method,color in [('cosine','#8495a3'),('ratio','#415c72')]:
    m=s['metrics'][method];ax.scatter(m['useful']*100,m['ood_macro']*100,color=color,s=35,zorder=3)
ax.axhline(10,color='#777777',linestyle='--',linewidth=1)
ax.axvline(s['candidate_oracle']['useful_floor']*100,color='#777777',linestyle=':',linewidth=1)
ax.set(xlim=(0,100),ylim=(0,100),xlabel='Known requests correct and accepted (%)',ylabel='Mean unknown acceptance per intent (%)',title='Oracle target still infeasible')
ax.legend(loc='lower right',fontsize=9)
ax=axes[1];labels=['Correct\nand accepted','Wrong\nand accepted','Unknown\naccepted']
x=np.arange(3)
for offset,method,color in [(-.18,'cosine','#8495a3'),(.18,'ratio','#415c72')]:
    m=s['metrics'][method];y=[m['useful']*100,m['accepted_wrong']*100,m['ood_macro']*100]
    ax.bar(x+offset,y,width=.36,label=method.title(),color=color)
    for xx,yy in zip(x+offset,y):ax.text(xx,yy+.7,f'{yy:.2f}',ha='center',fontsize=8)
ax.set_xticks(x,labels);ax.set(ylim=(0,100),ylabel='Fraction (%)',title='One fixed calibration cutoff per gate')
for ax in axes:ax.spines[['top','right']].set_visible(False)
fig.suptitle('Relative support v1: partial gains, no promotion',fontsize=14)
fig.text(.5,.035,'1,965 known / 848 unknown development requests; original classifier and pooling unchanged\n'
    'Unknown metric averages 10 intents equally. Known metrics use all known requests.\n'
    'Frontiers are retrospective; dots are fixed cutoffs. Ambiguity carried; final data untouched.',ha='center',fontsize=9)
fig.subplots_adjust(top=.81,bottom=.25,wspace=.32)
p=root/'benchmarks/results/relative-support-v1-results';fig.savefig(p.with_suffix('.png'),dpi=170);fig.savefig(p.with_suffix('.svg'))
svg=p.with_suffix('.svg');svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
