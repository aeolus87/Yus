"""Bind one existing trained reader, no model/tokenizer imports."""
from pathlib import Path
import hashlib,json,importlib.metadata
ROOT=Path(__file__).resolve().parents[2];STUDY=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
head=json.loads((ROOT/'benchmarks/models/contrastive-v1-head.json').read_text());path=ROOT/head['encoder_directory']
assets={}
for f,h in head['encoder_files_sha256'].items():
 p=path/f
 assert sha(p)==h,f
 assets[str(p.relative_to(ROOT))]=h
files=['research/joint-pair-v1/calibration.json','research/joint-pair-v1/development.json','research/joint-pair-v1/cost-pool.json','research/joint-pair-v1/execution/report.json','research/joint-pair-v1/target-review.json','research/joint-pair-v1/execution-verification.json','research/joint-pair-v1/yus-extension-research.json','benchmarks/models/contrastive-v1-head.json','benchmarks/models/contrastive-v1-protocol.json','benchmarks/CONTRASTIVE_V1.md']
files+= [str(p.relative_to(ROOT))for p in STUDY.iterdir()if p.is_file()and p.suffix in ('.json','.py')and p.name not in ('plan.json','token-review.json','token-audit.json','execution-review.json')]
code=['src/yus/trained_pair_pilot.py','src/yus/joint_pair_pilot.py','src/yus/fresh256_runtime.py','src/yus/runtime.py','src/yus/models.py','tests/test_trained_pair_pilot.py']
p={'model_path':head['encoder_directory'],'model_assets_sha256':assets,'files_sha256':{f:sha(ROOT/f)for f in files},'code_sha256':{f:sha(ROOT/f)for f in code},'protocol_sha256':sha(STUDY/'protocol.json'),'packages':{k:importlib.metadata.version(k)for k in ['torch','transformers','sentence-transformers','tokenizers','numpy','safetensors']},'jobs':14,'checkpoint_selection':'One auditable complete ST export, not best score; banking head/instruction excluded','no_training':True,'old_heldout_opened':False}
with (STUDY/'plan.json').open('x')as f:json.dump(p,f,indent=2);f.write('\n')
print(sha(STUDY/'plan.json'))
