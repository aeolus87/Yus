"""Closed experiment figure; authored counts are not population accuracy."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root=Path('benchmarks/results')
s=json.loads((root/'operation-repair-v2-summary.json').read_text())
arms=['parent','replay','repair'];colors=['#596779','#c98b2b','#24846e']
fig,axes=plt.subplots(1,2,figsize=(10,4.8))
for i,arm in enumerate(arms):
    r=s['records'][arm]
    bars=axes[0].bar(np.arange(2)+(i-1)*.25,[r['new']['correct'],r['historical']['correct']],.23,label=arm,color=colors[i])
    axes[0].bar_label(bars,padding=3,fontsize=10)
    losses=r['new_positive_losses_by_root']
    bars=axes[1].bar(np.arange(2)+(i-1)*.25,[losses['IN:GET_WEATHER'],losses['IN:CREATE_TIMER']],.23,color=colors[i])
    axes[1].bar_label(bars,padding=3,fontsize=10)
axes[0].set_xticks([0,1],['New wording\nand references','Old diagnostic\nand references'])
axes[0].set_ylabel('Correct authored requests / 36')
axes[0].set_ylim(0,40);axes[0].set_yticks(range(0,37,6))
axes[0].set_title('Narrow authored gains')
axes[0].legend(frameon=False,ncol=3,loc='lower center')
axes[1].set_xticks([0,1],['Weather','Timer creation'])
axes[1].set_ylabel('Newly rejected parent-accepted positive pairs')
axes[1].set_ylim(0,4.3);axes[1].set_yticks(range(5))
axes[1].axhline(1,color='#9e3c3c',linestyle='--',linewidth=1)
axes[1].text(.98,1.08,'allowed per root: 1',ha='right',color='#9e3c3c',fontsize=9,transform=axes[1].get_yaxis_transform())
axes[1].set_title('Preservation failure: repair loses 3 weather pairs')
for ax in axes:
    ax.spines[['top','right']].set_visible(False);ax.set_axisbelow(True);ax.grid(axis='y',alpha=.2)
fig.suptitle('Operation repair v2 — full screen failed; no promotion',fontsize=14)
fig.text(.5,.015,'Authored, dependent queries; inspected fitting-pool preservation. No natural-user accuracy or zero-tradeoff claim.',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.05,1,.94))
for extension in ['png','svg']:
    fig.savefig(root/f'operation-repair-v2-results.{extension}',dpi=170,facecolor='white')
svg=root/'operation-repair-v2-results.svg'
svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
