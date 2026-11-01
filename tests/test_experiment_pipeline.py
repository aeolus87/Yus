import json
from pathlib import Path

import pytest

from yus import experiment_pipeline as p


def dump(path,value):
    path.write_text(json.dumps(value));return str(path)


def fixture(tmp_path):
    cases=[]
    for split in p.SPLITS:
        for i in range(2):
            cases.append({'id':f'{split}-{i}','request':f'{split} request {i}',
                'options':[{'id':'a','text':'Action alpha'},{'id':'b','text':'Action beta'}],
                'valid_option_ids':['a'] if i==0 else [],'split':split,
                'provenance':{'source':'fixture','source_unit':f'{split}-{i}','lineage_group':split}})
    data={'language':'en','label_policy':'Complete compatible action sets','annotation_status':'AI-reviewed-provisional','licenses':{'fixture':'Synthetic test fixture'},'cases':cases}
    dataset=dump(tmp_path/'data.json',data)
    qual=dump(tmp_path/'qualification.json',{'status':'provisionally_qualified','dataset_sha256':p.sha(dataset),'gates':{'review':True}})
    config={'schema_version':1,'name':'fixture','dataset':dataset,'qualification':qual,'device':'cpu',
        'minimum_cases':{s:2 for s in p.SPLITS},'training':{'seed':87,'steps':1,'batch_cases':2,'lr':2e-5,'weight_decay':.01,'max_seconds':60},
        'gates':{'forced_min':.9,'useful_min':.85,'unsupported_max':.05,'wrong_supported_max':.05,'p95_ms_max':20,'weight_bytes_max':100000000,'rss_bytes_max':1000000000}}
    return config,data


def test_failed_qualification_blocks_corrected_data_before_any_worker(tmp_path,monkeypatch):
    config,data=fixture(tmp_path)
    dump(Path(config['qualification']),{'status':'source_conversion_not_qualified','dataset_sha256':p.sha(config['dataset']),'gates':{'agreement':False}})
    monkeypatch.setattr(p,'worker',lambda *a,**k:pytest.fail('Worker ran before qualification'))
    monkeypatch.setattr(p,'freeze',lambda *a,**k:pytest.fail('Freeze/model assets touched before qualification'))
    report=p.execute(dump(tmp_path/'config.json',config),tmp_path/'run')
    assert report['status']=='blocked' and not report['evaluation_scored']
    assert any(x['code']=='qualification_failed' for x in report['issues'])
    assert (tmp_path/'run/data.failed.json').exists()


def test_schema_complete_targets_and_lineage_overlap_are_audited(tmp_path):
    config,data=fixture(tmp_path)
    data['cases'][0]['valid_option_ids']=['missing']
    data['cases'][2]['provenance']['lineage_group']=data['cases'][4]['provenance']['lineage_group']
    dump(Path(config['dataset']),data)
    audit,_=p.validate_data(config)
    assert {'case_schema','split_leakage','qualification_binding'}<={x['code'] for x in audit['issues']}


def test_protected_path_is_rejected_without_opening_it(monkeypatch):
    monkeypatch.setattr(Path,'read_text',lambda *a,**k:pytest.fail('Protected contents opened'))
    with pytest.raises(p.GateFailure):p.input_path(p.PROTECTED)


def test_calibration_uses_all_supported_tops_and_full_valid_sets():
    cases=[{'id':str(i),'options':[{'id':'a','text':'Action alpha'},{'id':'b','text':'Action beta'}],'valid_option_ids':['b'] if i==0 else ['a','b']} for i in range(20)]
    rows=[{'id':str(i),'scores':{'a':float(i),'b':float(i)-1}} for i in range(20)]
    assert p.threshold(cases,rows)==1.
    m=p.metrics(cases,rows,1.)
    assert m['forced_correct']==19 and m['correct_accepted']==19 and m['supported_abstained']==1


def test_resource_gates_include_cold_options_and_worker_parameter_key():
    m={'supported':20,'none':20,'forced_correct':20,'correct_accepted':20,'wrong_supported_accepted':0,'unsupported_accepted':0}
    record={'total_parameter_bytes':90_852_872,'serialized_weights_bytes':90_900_000,'process_peak_rss_bytes':700_000_000,
        'first_pass_handler_timings':[{'seconds':.05}],'cached_handler_timings':[{'seconds':.005}],'changed_options_handler_timings':[{'seconds':.04}]}
    spec={'forced_min':.9,'useful_min':.85,'unsupported_max':.05,'wrong_supported_max':.05,'p95_ms_max':20,'weight_bytes_max':100000000,'rss_bytes_max':1000000000}
    g=p.gates(m,record,spec)
    assert g['cached_latency'] and not g['changed_options_latency'] and not g['first_pass_latency'] and g['weights']


def test_run_directory_and_stage_results_cannot_be_overwritten(tmp_path):
    run=p.Run(tmp_path/'run');run.stage('example',lambda:{'ok':True})
    with pytest.raises(FileExistsError):run.stage('example',lambda:{'ok':False})
    with pytest.raises(FileExistsError):p.Run(tmp_path/'run')
    assert p.read(tmp_path/'run/example.json')=={'ok':True}


def test_candidate_binding_detects_weights_and_manifest_rewrite(tmp_path,monkeypatch):
    run=p.Run(tmp_path/'run');art=run.path/'train-artifacts';art.mkdir()
    (art/'weights.safetensors').write_bytes(b'original');dump(art/'manifest.json',{'hash':'original'})
    dump(run.path/'train.json',{'status':'ok'})
    monkeypatch.setattr(p,'versions',lambda:{})
    dump(run.path/'freeze.json',{'packages':{},'files':{}})
    dump(run.path/'candidate-binding.json',p.bind_candidate(run));p.check_freeze(run)
    (art/'weights.safetensors').write_bytes(b'changed');dump(art/'manifest.json',{'hash':'changed'})
    with pytest.raises(ValueError,match='checkpoint changed'):p.check_freeze(run)


def test_config_cannot_silently_relax_resource_contract(tmp_path):
    config,_=fixture(tmp_path);config['gates']['p95_ms_max']=200
    with pytest.raises(ValueError,match='silently relax'):p.validate_config(config)


def fake_stage_workers(tmp_path,monkeypatch,regress_evaluation=False,fail_evaluation=False):
    config,_=fixture(tmp_path)
    monkeypatch.setattr(p,'token_audit',lambda parts:{'truncation':False})
    monkeypatch.setattr(p,'freeze',lambda run,paths:{'packages':{},'files':{}})
    calls=[]
    def worker(run,name,job,timeout):
        calls.append(name)
        if fail_evaluation and name=='evaluation-candidate':raise RuntimeError('Fixture scoring crash')
        if job['mode'] in ('smoke','train'):
            art=run.path/(name+'-artifacts');art.mkdir();(art/'weights.safetensors').write_bytes(b'weights');dump(art/'manifest.json',{'fixture':True})
            return {'status':'ok','checks':{k:True for k in ('finite_gradients','encoder_weight_changed','full_encoder_training','token_limits_no_truncation','reload_score_equivalence')}}
        candidate='candidate' in name
        rows=[]
        for c in job['cases']:
            positive=c['valid_option_ids']
            keys=[o['id'] for o in c['options']];values={key:-5. for key in keys}
            values[positive[0] if positive else keys[0]]=(4. if candidate else 3.) if positive else (-3. if candidate else 4.)
            if regress_evaluation and name=='evaluation-candidate' and positive:values={keys[0]:0.,keys[1]:5.}
            rows.append({'id':c['id'],'scores':values})
        return {'status':'ok','scores':rows,'total_parameter_bytes':90_852_872,'serialized_weights_bytes':90_900_000,'process_peak_rss_bytes':700_000_000,
            'first_pass_handler_timings':[{'seconds':.015}],'cached_handler_timings':[{'seconds':.005}],'changed_options_handler_timings':[{'seconds':.01}]}
    monkeypatch.setattr(p,'worker',worker)
    result=p.execute(dump(tmp_path/'config.json',config),tmp_path/'run')
    return result,calls


def test_full_stage_flow_with_fake_workers_seals_profiles_before_evaluation(tmp_path,monkeypatch):
    report,calls=fake_stage_workers(tmp_path,monkeypatch)
    assert report['status']=='research_gates_passed'
    assert calls.index('calibration-candidate')<calls.index('evaluation-candidate')
    cal=p.read(tmp_path/'run/calibration.json')
    assert cal['thresholds']=={'baseline':3.,'candidate':4.} and (tmp_path/'run/candidate-binding.json').exists()
    assert not report['automatic_promotion'] and not report['protected_confirmation_opened']


def test_heldout_regression_rejects_candidate(tmp_path,monkeypatch):
    report,_=fake_stage_workers(tmp_path,monkeypatch,regress_evaluation=True)
    assert report['status']=='candidate_rejected'
    assert not report['evaluation']['candidate']['gates']['no_supported_ranking_regression']


def test_evaluation_crash_preserves_that_scoring_already_started(tmp_path,monkeypatch):
    report,calls=fake_stage_workers(tmp_path,monkeypatch,fail_evaluation=True)
    assert report['status']=='failed' and report['evaluation_scored']
    assert 'evaluation-baseline' in calls and (tmp_path/'run/evaluation-candidate.failed.json').exists()


def test_worker_loss_balances_cases_and_retains_multiple_valid_targets():
    import torch
    from yus.experiment_worker import balanced_loss
    logits=torch.zeros(10,requires_grad=True);labels=torch.tensor([1.,0.,1.,1.,0.,0.,0.,0.,0.,0.])
    loss=balanced_loss(logits,labels,[2,8]);loss.backward()
    assert float(loss.detach())==pytest.approx(math_log_two())
    assert float(logits.grad[:2].abs().sum())==pytest.approx(float(logits.grad[2:].abs().sum()))
    assert logits.grad[2]<0 and logits.grad[3]<0


def math_log_two():
    import math
    return math.log(2)


def test_parameter_identity_binding_survives_wrapper_rename():
    from types import SimpleNamespace as N
    from yus.experiment_worker import parameter_bindings
    tensors=[object() for _ in range(4)]
    backbone=N(pooler=N(dense=N(weight=tensors[0],bias=tensors[1])),embeddings=N(word_embeddings=N(weight=tensors[2])),
               encoder=N(layer=[N(attention=N(self=N(query=N(weight=tensors[3]))))]))
    class Wrapper:
        def __init__(self,prefix):self.prefix=prefix
        def __getitem__(self,key):return N(auto_model=backbone)
        def named_parameters(self):return [(self.prefix+str(i),v) for i,v in enumerate(tensors)]
    for prefix in ('0.auto_model.','0.model.'):
        unused,tracked=parameter_bindings(Wrapper(prefix))
        assert unused=={prefix+'0',prefix+'1'} and tracked==(prefix+'2',prefix+'3')


def test_tokenization_metadata_is_preserved_alongside_tensors():
    import torch
    from yus.experiment_worker import Encoder
    class Model:
        def tokenize(self,texts):return {'input_ids':torch.ones((len(texts),2),dtype=torch.long),'modality':'text'}
        def __call__(self,features):
            assert features['modality']=='text' and isinstance(features['input_ids'],torch.Tensor)
            return {'sentence_embedding':torch.ones((features['input_ids'].shape[0],4))}
    encoder=Encoder.__new__(Encoder);encoder.torch=torch;encoder.model=Model();encoder.device='cpu';encoder.validate=lambda text,role:text
    values=encoder.vectors(['request'],'request')
    assert tuple(values.shape)==(1,4) and float(values.norm())==pytest.approx(1.)
