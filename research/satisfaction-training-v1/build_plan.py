"""Prepare one exact training plan; imports no tokenizer/model/optimizer."""
import json,hashlib,importlib.metadata
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];STUDY=Path(__file__).resolve().parent
DATA=ROOT/'research/satisfaction-data-v1/exports'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
recipe=json.loads((STUDY/'researcher-recipe.json').read_text())
# Resource-only source pool is fixed before outcomes: CAL4 then TRAIN16.
pool=[]
for split in ['calibration','train']:
 for line in (DATA/(split+'.jsonl')).read_text().splitlines():
  case=json.loads(line)
  for option in case['input']['options']:
   if option['id']not in {o['id']for o in pool}:pool.append(option)
assert len(pool)==20 and len({o['text']for o in pool})==20
with (STUDY/'cost-pool.json').open('x')as f:json.dump({'scope':'Resource-only20nativefulltools; CAL4 thenTRAIN16, noDEV/probes','options':pool},f,indent=2);f.write('\n')
initial=Path.home()/'.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
names={'config.json','model.safetensors','tokenizer.json','tokenizer_config.json','special_tokens_map.json','vocab.txt','modules.json','sentence_bert_config.json','config_sentence_transformers.json'}
assets={str(p):sha(p)for p in sorted(initial.rglob('*'))if p.is_file()and(p.name in names or p.relative_to(initial).as_posix()=='1_Pooling/config.json')}
files=[ROOT/'research/satisfaction-data-v1/qualification.json',ROOT/'research/satisfaction-data-v1/export-verification.json',DATA/'manifest.json',DATA/'train.jsonl',DATA/'calibration.jsonl',DATA/'development.jsonl']
files.extend(p for p in sorted(STUDY.iterdir())if p.is_file()and p.suffix in ('.json','.py')and p.name not in ['plan.json','token-review.json','token-audit.json','execution-review.json'])
code=['src/yus/satisfaction_training.py','src/yus/joint_pair_pilot.py','src/yus/fresh256_runtime.py','src/yus/runtime.py','src/yus/models.py','tests/test_satisfaction_training.py']
plan={'status':'frozen_pending_exact_reviews','initial_path':str(initial),'initial_model':'sentence-transformers/all-MiniLM-L6-v2','revision':'1110a243fdf4706b3f48f1d95db1a4f5529b4d41',
      'protocol_sha256':sha(STUDY/'researcher-recipe.json'),'files_sha256':{str(p.relative_to(ROOT)):sha(p)for p in files},'code_sha256':{n:sha(ROOT/n)for n in code},'model_assets_sha256':assets,
      'packages':{k:importlib.metadata.version(k)for k in ['torch','transformers','sentence-transformers','tokenizers','numpy','safetensors']},'jobs':31,'steps':128,'seed':87,
      'device':'AppleM4/MPS/FP32','training_rss_max_bytes':4000000000,'training_seconds_max':600,'phase_seconds_max':3600,
      'schedule':'baselineCAL/DEV/FIT;one128stepoptimizer;candidateCAL/DEV/FIT;eacharm3freshprocessesper2/4/8size+30warmrepetitions5conditions',
      'strict_useful_gain_required_for_advancement':True,'no_heldout':True,'no_probe_scoring':True,'no_default_promotion':True}
with (STUDY/'plan.json').open('x')as f:json.dump(plan,f,indent=2);f.write('\n')
print(sha(STUDY/'plan.json'))
