"""Render final frozen projector-panel measurements, not a model-selection tool."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

out=Path('benchmarks/results');s=json.loads((out/'projector-v1-summary.json').read_text())
arms=['direct_supcon','projected_supcon','direct_hybrid','projected_hybrid'];labels=['Direct\nSupCon','Projected\nSupCon','Direct\nhybrid','Projected\nhybrid']
fig,axes=plt.subplots(1,3,figsize=(13,4.6),layout='constrained')
for ax,field,title in [(axes[0],'useful','Correct and accepted supported requests'),(axes[1],'ood','Unsupported requests wrongly accepted')]:
 vals=[s['metrics'][a][field]*100 for a in arms];bars=ax.bar(np.arange(4),vals,color=['#8c9299','#58616a','#7195bd','#2864a5'])
 ax.bar_label(bars,fmt='%.2f%%',padding=3,fontsize=8);ax.set(xticks=np.arange(4),xticklabels=labels,ylabel='Requests (%)',ylim=(0,105),title=title)
 ax.spines[['top','right']].set_visible(False)
ax=axes[2]
for i,(field,label) in enumerate([('correct','Accuracy (higher better)'),('useful','Correct + accepted (higher better)'),('ood','False acceptance (lower better)')]):
 e=s['primary_effects'][field];mean=e['mean_difference']*100;lo,hi=np.asarray(e['paired_group_bootstrap_95'])*100
 ax.errorbar(mean,i,xerr=[[mean-lo],[hi-mean]],fmt='o',capsize=4,color='#2864a5')
ax.axvline(0,color='#8c9299',linewidth=1);ax.set(yticks=[0,1,2],yticklabels=['Accuracy ↑','Useful ↑','False accept ↓'],xlabel='Projected − direct hybrid (percentage points)',title='Primary paired effects · 95% intervals');ax.invert_yaxis();ax.spines[['top','right']].set_visible(False)
fig.suptitle('Frozen four-arm projector ablation · Bitext synthetic 20-known / 7-unknown task',fontsize=13)
fig.supxlabel('Source: projector-v1 · 3 paired seeds · 3,990 supported / 1,420 unknown requests. Conditional intervals; latent template overlap unknown.',fontsize=8)
for ext in ['png','svg']:fig.savefig(out/('projector-v1-results.'+ext),dpi=160)
plt.close(fig)
t=s['timing'];fig,ax=plt.subplots(figsize=(6.3,4),layout='constrained');vals=[t['mean_session_median_ms'][a] for a in ['direct_hybrid','projected_hybrid']]
bars=ax.bar([0,1],vals,color=['#7195bd','#2864a5']);ax.bar_label(bars,fmt='%.3f ms',padding=4);ax.set(xticks=[0,1],xticklabels=['Direct hybrid','Projected hybrid'],ylabel='Mean session median handler latency (ms)',ylim=(0,max(vals)*1.2),title=f"Shared-host observed serving · ratio {t['ratio']:.3f}×")
ax.spines[['top','right']].set_visible(False);fig.supxlabel('Apple M4/MPS · batch 1 · 9 paired sessions (18 measurements)\n128 calibration requests/session · 10 warmups · projector absent\nBackground emulator/VM activity; idle condition not certified.',fontsize=8)
for ext in ['png','svg']:fig.savefig(out/('projector-v1-latency.'+ext),dpi=160)
for path in out.glob('projector-v1-*.svg'):path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')
