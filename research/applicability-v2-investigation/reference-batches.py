import json,random,hashlib
from pathlib import Path
from yus import conditioning_control
from yus.experiment_worker import Encoder,parameter_bindings
import torch
run=Path('benchmarks/runs/pipeline-v2/applicability-bce-01');out=Path('benchmarks/runs/investigation-v1/conditioning-01');job=json.loads((run/'train.job.json').read_text())
random.seed(job['seed']);torch.manual_seed(job['seed'])
encoder=Encoder(job['device']);encoder.prefixed=True;encoder.model.train()
optimizer=torch.optim.AdamW([*encoder.model.parameters(),encoder.raw_scale,encoder.bias],lr=job['lr'],weight_decay=job['weight_decay'])
named=dict(encoder.model.named_parameters());unused,tracked=parameter_bindings(encoder.model);before={name:named[name].detach().clone() for name in tracked}
expected=[[c['id'] for c in random.sample(job['cases'],min(job['batch_cases'],len(job['cases'])))] for _ in range(job['steps'])]
actual=json.loads((out/'batch-trace.json').read_text());matching=sum(a==b for a,b in zip(actual,expected,strict=True))
result={'method':'Fresh process; original Encoder+AdamW initialization and seed path, no forward pass or optimizer step; then reconstruct Python random.sample sequence.','matching_steps':matching,'total_steps':len(actual),'matches':expected==actual,'original_train_job_sha256':hashlib.sha256((run/'train.job.json').read_bytes()).hexdigest(),'no_inference_or_training':True}
(out/'reference-batch-trace.json').write_text(json.dumps(expected)+'\n');(out/'reference-batch-verification.json').write_text(json.dumps(result,indent=2)+'\n');print(result)
