"""Scientific figures for the frozen retrospective two-score diagnostic."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

s=json.loads(Path('benchmarks/results/gate-diagnostic-v1-summary.json').read_text())
out=Path('benchmarks/results');colors={'cosine':'#2864a5','margin':'#c45d22'}
fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
for ax,key,title in zip(axes.flat,['banking77/id','clinc150/id','hwu64/id','hwu64/typo'],['BANKING77 supported','CLINC150 supported','HWU64 clean supported','HWU64 typo copies (dependent)']):
 v=s['cohorts'][key]
 for method in ['cosine','margin']:
  curves=[]
  for record in v['seed_metrics']:
   rows=json.loads((out/'gate-diagnostic-v1'/(record['job_id']+'-'+record['cohort']+'.json')).read_text())['predictions']
   score=np.asarray([p[method] for p in rows]);good=np.asarray([p['correct'] for p in rows]);order=np.lexsort((np.asarray([p['id'] for p in rows]),-score))
   curves.append(np.cumsum(~good[order])/np.arange(1,len(rows)+1))
  x=np.arange(1,v['n']+1)/v['n']*100;y=np.mean(curves,axis=0)*100
  ax.plot(x,y,label=method,color=colors[method],linewidth=1.7)
  ax.scatter(v['methods'][method]['coverage']*100,v['methods'][method]['selective_error']*100,color=colors[method],s=24,zorder=3)
 ax.set(title=f"{title} · n={v['n']:,}",xlabel='Supported requests accepted (%)',ylabel='Error among accepted requests (%)',xlim=(50,100),ylim=(0,None))
 ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.18);ax.legend(frameon=False)
fig.suptitle('Retrospective risk–coverage · identical hybrid classifier predictions',fontsize=13)
fig.supxlabel('Source: gate-diagnostic-v1 · means across 3 paired seeds. Dots: calibrated operating points. Inspected cohorts; no confirmation.',fontsize=8)
for ext in ['png','svg']:fig.savefig(out/('gate-diagnostic-v1-risk-coverage.'+ext),dpi=160)
plt.close(fig)
fig,ax=plt.subplots(figsize=(7.7,4.3),layout='constrained');x=np.arange(2);width=.34
for offset,method in [(-width/2,'cosine'),(width/2,'margin')]:
 y=[s['cohorts'][k]['methods'][method]['false_acceptance']*100 for k in ['clinc150/ood_original','clinc150/ood_extra']]
 bars=ax.bar(x+offset,y,width,label=method,color=colors[method]);ax.bar_label(bars,fmt='%.2f%%',padding=4)
ax.set(xticks=x,xticklabels=['Original OOS · 1,000 requests','Supplemental OOS · 200 requests'],ylabel='Unsupported requests wrongly accepted (%)',ylim=(0,31),title='Margin alone admits many more unsupported requests')
ax.spines[['top','right']].set_visible(False);ax.legend(frameon=False)
fig.supxlabel('Source: gate-diagnostic-v1 · mean of 3 paired seeds. Both public cohorts already inspected; reported separately.',fontsize=8)
for ext in ['png','svg']:fig.savefig(out/('gate-diagnostic-v1-ood.'+ext),dpi=160)

# Normalize generated XML whitespace for clean repository checks.
for path in out.glob("gate-diagnostic-v1-*.svg"):
 path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines())+"\n")
