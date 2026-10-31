"""Plot the closed retrospective diagnostic; no analysis/model selection."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
summary = json.loads((root/'benchmarks/results/support-geometry-v1-summary.json').read_text())
fig, axes = plt.subplots(1, 2, figsize=(9, 4.4))
for ax, key, title, limits in zip(axes, ['useful', 'ood'],
        ['Correct and accepted: higher is better', 'Unsupported accepted: lower is better'], [(94, 97), (0, 25)]):
    vals = [summary['metrics'][m][key]*100 for m in ['cosine', 'distance']]
    ax.bar(['Original cosine', 'Distance candidate'], vals, color=['#415c72', '#b65c45'], width=.58)
    for i, value in enumerate(vals): ax.text(i, value+.11, f'{value:.2f}%', ha='center', fontsize=11)
    ax.set_ylim(*limits); ax.set_ylabel('Fraction of requests (%)'); ax.set_title(title, fontsize=11)
    ax.spines[['top', 'right']].set_visible(False)
fig.suptitle('Support geometry v1: candidate rejected', fontsize=15)
fig.text(.5, .035, 'Means of 3 fixed seeds • Synthetic Bitext: 3,990 supported / 1,420 unsupported requests\n'
         'Retrospective inspected cohort; unchanged classifier. Left axis begins at 94%.', ha='center', fontsize=9)
fig.subplots_adjust(bottom=.22, top=.8, wspace=.32)
out = root/'benchmarks/results/support-geometry-v1-results'
fig.savefig(out.with_suffix('.png'), dpi=170)
fig.savefig(out.with_suffix('.svg'))
path = out.with_suffix('.svg'); path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')
