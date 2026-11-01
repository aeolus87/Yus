"""Actual local model inference, no action execution. Run from the repo root."""
import argparse
import json
from pathlib import Path
from yus import Router

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--profile',default='benchmarks/models/runtime-options-v1-profile.json')
p.add_argument('--options',default='examples/commerce-options.json')
p.add_argument('--device',default='cpu',choices=['cpu','mps','cuda'])
p.add_argument('--offline',action='store_true')
args=p.parse_args()
router=Router.from_profile(args.profile,device=args.device,local_files_only=args.offline)
print('Experimental local routing. Scores are not confidence. No actions execute.')
print('Edit the options JSON, then enter /reload to change choices without retraining.')
options=json.loads(Path(args.options).read_text())
for option in options:print(f"  {option['id']}: {option['text']}")
while True:
    try:request=input('\nRequest (/quit to exit): ').strip()
    except (EOFError,KeyboardInterrupt):break
    if request=='/quit':break
    if request=='/reload':
        try:options=json.loads(Path(args.options).read_text());router.prepare(options);print('Choices reloaded.')
        except (ValueError,OSError) as exc:print(f'Invalid choices: {exc}')
        continue
    try:print(json.dumps(router.decide(request,options).to_dict(),indent=2))
    except ValueError as exc:print(f'Invalid request or choices: {exc}')
