"""Bind prepared qualification artifacts and cached assets; no model/tokenizer calls.
Run once after independently reviewed targets and cost-pool exist. The generated
plan still requires separate tokenizer review and exact execution review.
"""
import hashlib
import importlib.metadata
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
STUDY=Path(__file__).resolve().parent
CACHE=Path.home()/'.cache/huggingface/hub'
MODELS={
    'joint':CACHE/'models--cross-encoder--ms-marco-TinyBERT-L2-v2/snapshots/81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc',
    'cosine':CACHE/'models--sentence-transformers--all-MiniLM-L6-v2/snapshots/1110a243fdf4706b3f48f1d95db1a4f5529b4d41',
}

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    for f in ('protocol.json','calibration.json','development.json','cost-pool.json','target-review.json'):
        if not (STUDY/f).is_file():raise ValueError('Required independently reviewed input missing: '+f)
    # Select exactly the deployed format/config/tokenizer, not redundant exports.
    names={'config.json','model.safetensors','tokenizer.json','tokenizer_config.json','special_tokens_map.json','vocab.txt','modules.json','sentence_bert_config.json','config_sentence_transformers.json'}
    assets={};deployed={}
    for model,path in MODELS.items():
        files=sorted(p for p in path.rglob('*') if p.is_file() and (p.name in names or p.relative_to(path).as_posix()=='1_Pooling/config.json'))
        if not (path/'model.safetensors').is_file():raise ValueError('Pinned checkpoint not cached')
        deployed[model]=[str(p) for p in files]
        assets.update({str(p):sha(p) for p in files})
    files={}
    for p in sorted(STUDY.rglob('*')):
        if p.is_file() and p.suffix in ('.json','.py','.md') and p.name not in ('execution-plan.json','execution-review.json','token-review.json','token-audit.json'):
            files[str(p.relative_to(ROOT))]=sha(p)
    code=['src/yus/joint_pair_pilot.py','src/yus/fresh256_runtime.py','src/yus/runtime.py','src/yus/models.py','tests/test_joint_pair_pilot.py']
    plan={'status':'frozen_pending_exact_reviews','protocol_sha256':sha(STUDY/'protocol.json'),
          'candidate':{'model':'cross-encoder/ms-marco-TinyBERT-L2-v2','revision':'81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc'},
          'candidate_path':str(MODELS['joint']),'baseline_path':str(MODELS['cosine']),
          'files_sha256':files,'code_sha256':{p:sha(ROOT/p) for p in code},'model_assets_sha256':assets,
          'deployed_asset_paths':deployed,'checkpoint_paths':{k:str(p/'model.safetensors') for k,p in MODELS.items()},
          'packages':{p:importlib.metadata.version(p) for p in ('torch','transformers','sentence-transformers','numpy','safetensors','tokenizers')},
          'repetitions':30,'cold_trials':3,'menu_sizes':[2,4,8],
          'wall_budget_seconds':3600,'device':'mps','dtype':'float32','cache_capacity':8,
          'cost_job_count':24,'quality_job_count':4,
          'timing_limit':'launch-to-first includes exact approval hashing and imports before load; not pure production startup',
          'no_training':True,'no_heldout':True}
    with (STUDY/'execution-plan.json').open('x') as f:json.dump(plan,f,indent=2);f.write('\n')
    print(sha(STUDY/'execution-plan.json'))

if __name__=='__main__':main()
