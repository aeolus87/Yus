"""Closed development diagnostic; reads archived results, does not score models."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
s=json.loads((root/'benchmarks/results/layer-support-v1-summary.json').read_text())
m=s['jobs']['original']['metrics']
fig,axes=plt.subplots(1,2,figsize=(9,4.4))
for ax,key,title,limits in zip(axes,['ood_macro_intent','useful'],
    ['Unknown acceptance: lower is better','Correct and accepted: higher is better'],[(0,100),(85,92)]):
    values=[m[str(layer)][key]*100 for layer in [1,3,6]]
    ax.bar(['Block 1','Block 3','Block 6'],values,color=['#8495a3','#8495a3','#415c72'],width=.65)
    for i,value in enumerate(values):ax.text(i,value+.3,f'{value:.2f}%',ha='center',fontsize=10)
    ax.set_ylim(*limits);ax.set_title(title,fontsize=11)
    ax.set_ylabel('Mean over unknown intents (%)' if key=='ood_macro_intent' else 'Supported requests (%)')
    ax.spines[['top','right']].set_visible(False)
fig.suptitle('MTOP development: neither early layer qualifies',fontsize=14)
fig.text(.5,.035,'Original frozen MiniLM; one fixed block-6 classifier across all gates\n'
    '1,965 supported / 848 unknown requests, 10 unknown intents. Right axis begins at 85%.\n'
    'Development selection only; official test and final-unknown groups remain unencoded.',ha='center',fontsize=9)
fig.subplots_adjust(top=.81,bottom=.25,wspace=.35)
out=root/'benchmarks/results/layer-support-v1-results'
fig.savefig(out.with_suffix('.png'),dpi=170);fig.savefig(out.with_suffix('.svg'))
p=out.with_suffix('.svg');p.write_text('\n'.join(line.rstrip() for line in p.read_text().splitlines())+'\n')
