import json
from pathlib import Path
import threading
from functools import partial
from http.server import ThreadingHTTPServer
from urllib.request import urlopen,Request
from urllib.error import HTTPError

import pytest

from yus.run_history import History,safe
from yus.dashboard_server import Handler

def test_project_plan_view_omits_checkpoint_paths_and_unrelated_records(tmp_path,monkeypatch):
    import yus.dashboard_server as server
    state={key:'value'for key in ['updated','experiment_status','product_status','focus_status','working_focus','north_star','current_work']}
    state.update(milestones=[{'id':'M1','status':'active'}],model_registry=[{'id':'model','role':'candidate','status':'rejected','source':'/Users/private/weights'}],
                 latest_result={'supported':8,'evidence':'private/source.json'},protected=['private owner reviews'])
    save(tmp_path/'docs/project.json',state);monkeypatch.setattr(server,'REPO',tmp_path)
    result=server.public_project_plan();encoded=json.dumps(result)
    assert 'private'not in encoded and result['models']==[{'id':'model','role':'candidate','status':'rejected'}]
    assert result['current_work']=='value'
    state['benchmark_contract_path']='docs/benchmark-contract.json';state['contract_status']='M1_reviewed_v1_for_data_qualification'
    save(tmp_path/'docs/project.json',state)
    save(tmp_path/'docs/benchmark-contract.json',{'id':'test-v1','domains':['test'],
         'source_design':{'core_requests':600,'unknown_requests':60,'source_components':30,'private_queries':['NOT PUBLIC']},
         'quality_gates':{'supported_denominator':120,'known_none_denominator':120,'useful_correct_min':108,'wrong_supported_accepted_max':2,'known_none_accepted_max':6}})
    result=server.public_project_plan()
    assert result['benchmark']['core_requests']==600 and result['benchmark']['targets']['useful_correct_min']==108
    assert 'NOT PUBLIC'not in json.dumps(result)

def test_joint_pair_import_publishes_counts_without_private_scores(tmp_path):
    counts={k:0 for k in ['supported','forced_correct','correct_accepted','supported_refused','known_none_refused','known_none_accepted']}
    counts.update(supported=16,forced_correct=11,supported_refused=16)
    arm={'quality':{'counts':counts},'quality_gates':{'useful':False},'cost_gates':{'size':True},
         'checkpoint_bytes':17552980,'cost':{'2':{'fresh_first_ms':{'p95':90},'warm':{'summary_ms':{'repeated':{'p95':6}}}}},
         'private_scores':[{'request':'DO NOT PUBLISH THIS REQUEST','scores':{'tool':9.03}}]}
    d=tmp_path/'benchmarks/runs/joint-pair-v1/qualification-01'
    save(d/'report.json',{'status':'candidate_rejected','results':{'cosine':arm,'joint':arm},'elapsed_seconds':42,'stages':['joint-development']})
    history=History(tmp_path/'history.sqlite3',repo=tmp_path);history.sync(force=True)
    detail=history.detail(history.list()['runs'][0]['id'])
    assert detail['status']=='candidate_rejected' and '11/16' in detail['outcome']
    assert 'DO NOT PUBLISH' not in json.dumps(detail) and '9.03' not in json.dumps(detail)
    assert detail['protected_confirmation_opened'] is False

def test_trained_extension_history_identifies_encoder_transfer_and_reused_arms(tmp_path):
    counts=dict(supported=16,forced_correct=10,correct_accepted=0,supported_refused=16,known_none_refused=16,known_none_accepted=0)
    arm={'quality':{'counts':counts},'quality_gates':{'useful14of16':False},'cost_gates':{'size':True},'checkpoint_bytes':90864192,
         'cost':{'2':{'fresh_first_ms':{'p95':125},'warm':{'summary_ms':{'repeated':{'p95':7}}}}}}
    save(tmp_path/'research/joint-pair-v1/execution/report.json',{'results':{'cosine':arm,'joint':arm}})
    d=tmp_path/'benchmarks/runs/joint-pair-trained-v1/qualification-01'
    save(d/'report.json',{**arm,'status':'candidate_rejected','prior_two_arms':{},'elapsed_seconds':42,'stages':['yus-calibration','yus-development']})
    history=History(tmp_path/'history.sqlite3',repo=tmp_path);history.sync(force=True)
    detail=history.detail(history.list()['runs'][0]['id'])
    assert 'Trained Yus reader: 10/16' in detail['outcome']
    assert 'banking head/instruction excluded' in detail['scope'] and 'prior two arms reused' in detail['scope']
    assert len(detail['metrics'])==27

def test_data_qualification_history_never_claims_model_evaluation(tmp_path):
    directory=tmp_path/'benchmarks/runs/data-qualification-v1/satisfaction-seed-01'
    save(directory/'report.json',{'status':'research_gates_passed','experiment_kind':'satisfaction_data_qualification',
        'reason':'Qualified a small data seed, not model training','qualification_counts':{'training_requests':64,'uncertainty_probes':4},
        'evaluation_scored':False,'protected_confirmation_opened':False,'stages':[{'stage':'independent_labels','status':'passed'}]})
    history=History(tmp_path/'history.sqlite3',repo=tmp_path);history.sync(force=True)
    detail=history.detail(history.list()['runs'][0]['id'])
    assert detail['evaluation_scored'] is False and detail['protected_confirmation_opened'] is False
    assert detail['metrics']==[{'label':'Training requests','value':64,'unit':'count'},{'label':'Uncertainty probes','value':4,'unit':'count'}]

def test_satisfaction_training_projection_separates_fit_from_new_operations(tmp_path):
    counts=dict(supported=8,forced_correct=6,correct_accepted=3,supported_refused=5,known_none_refused=8,known_none_accepted=0)
    arm={key:{'counts':counts}for key in ['fitting','calibration','development']}
    arm.update(checkpoint_bytes=90000000,peak_process_rss_bytes=600000000,quality_gates={'useful':False},cost_gates={'fresh_first100ms':False},
               cost={'2':{'fresh_first_ms':{'p95':130},'warm':{'summary_ms':{'repeated':{'p95':8}}}}})
    training=dict(steps=128,training_seconds=17,parameters=22713216,initial_tensor_sha256='old',final_tensor_sha256='new',sample_max_abs_change=.001,reload_max_abs_score_difference=0)
    d=tmp_path/'benchmarks/runs/satisfaction-training-v1/train-01'
    save(d/'report.json',dict(status='candidate_rejected',results={'baseline':arm,'candidate':arm},training=training,
                             relative_gates={'strict_useful_gain':False},stages=['train','candidate-development'],elapsed_seconds=90,plan_sha256='a'*64,
                             private_request='DO NOT PUBLISH THIS TRAINING REQUEST'))
    history=History(tmp_path/'history.sqlite3',repo=tmp_path);history.sync(force=True);detail=history.detail(history.list()['runs'][0]['id'])
    assert '3/8 useful accepted' in detail['outcome'] and detail['checks']['weights_changed'] is True
    assert detail['checks']['development_quality_passed'] is False and 'DO NOT PUBLISH'not in json.dumps(detail)
    assert {'Original, Fitting: correct accepted','Trained Yus, New operations: correct accepted'}<={m['label']for m in detail['metrics']}

def save(path,data):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(data))

def fixture(tmp_path,status='blocked'):
    directory=tmp_path/'benchmarks/runs/pipeline-v1/test-run';directory.mkdir(parents=True)
    save(directory/'config.started.json',{'started_utc':'2026-11-01T13:00:00+00:00'})
    save(directory/'report.json',{'status':status,'wall_seconds':1.5,'stages':[{'stage':'config','status':'passed','seconds':.1}],
         'reason':'Source qualification failed','protected_confirmation_opened':False,'evaluation_scored':False})
    history=History(tmp_path/'history.sqlite3',repo=tmp_path)
    return history,directory

def test_import_is_idempotent_and_durable_after_source_removal(tmp_path):
    history,directory=fixture(tmp_path);history.sync(force=True);history.sync(force=True)
    record=history.list()['runs'][0];assert history.list()['total']==1
    assert len(history.detail(record['id'])['events'])==1
    (directory/'report.json').unlink();(directory/'config.started.json').unlink()
    restarted=History(tmp_path/'history.sqlite3',repo=tmp_path);restarted.sync(force=True)
    assert restarted.list()['total']==1 and restarted.detail(record['id'])['status']=='blocked'

def test_observed_changes_append_history_without_duplicating_run(tmp_path):
    history,directory=fixture(tmp_path);history.sync(force=True);record=history.list()['runs'][0]
    d=json.loads((directory/'report.json').read_text());d['status']='failed';d['reason']='New failure';save(directory/'report.json',d)
    history.sync(force=True);history.sync(force=True)
    assert history.list()['total']==1
    detail=history.detail(record['id']);assert detail['status']=='failed' and len(detail['events'])==2
    assert detail['events'][0]['old_status']=='blocked'

def test_removed_final_report_does_not_erase_completed_snapshot(tmp_path):
    history,directory=fixture(tmp_path);history.sync(force=True)
    (directory/'report.json').unlink()
    history.sync(force=True)
    assert history.list()['runs'][0]['status']=='blocked'

@pytest.mark.parametrize('bad',['{','{"status":"failed","stages":[null]}'])
def test_malformed_partial_write_keeps_last_good_history(tmp_path,bad):
    history,directory=fixture(tmp_path);history.sync(force=True)
    (directory/'report.json').write_text(bad)
    history.sync(force=True)
    assert history.list()['total']==1 and history.list()['runs'][0]['status']=='blocked'
    assert history.warnings

def test_filters_paging_and_sql_parameters(tmp_path):
    history,_=fixture(tmp_path);history.sync(force=True)
    assert history.list(q="' OR 1=1 --")['total']==0
    assert history.list(status='blocked',kind='experiment')['total']==1
    assert history.list(status='failed')['total']==0
    assert history.list(offset=1)['runs']==[]

def test_safe_summary_does_not_publish_local_paths_or_raw_worker_cases(tmp_path):
    history,directory=fixture(tmp_path,'failed')
    save(directory/'smoke.failed.json',{'message':'See /Users/private/person/secret.txt'})
    save(directory/'smoke.worker.json',{'error':'ValueError: Bad input at /Users/private/person/a.py','scores':[{'secret':'raw request'}]})
    report=json.loads((directory/'report.json').read_text());report['stages'].append({'stage':'smoke','status':'failed','seconds':.2});save(directory/'report.json',report)
    history.sync(force=True);detail=history.detail(history.list()['runs'][0]['id']);encoded=json.dumps(detail)
    assert '/Users/' not in encoded and 'raw request' not in encoded and '[local path]' in encoded
    assert detail['stages'][1]['reason'].startswith('ValueError: Bad input')

def test_unfinished_runs_do_not_invent_execution_timestamps(tmp_path):
    history,directory=fixture(tmp_path);(directory/'report.json').unlink()
    history.sync(force=True);r=history.list()['runs'][0]
    assert r['status']=='awaiting_report' and r['duration_seconds'] is None
    assert r['started_at']=='2026-11-01T13:00:00+00:00'

def test_real_history_has_six_pipeline_and_three_explicit_legacy_records(tmp_path):
    from yus.run_history import REPO
    history=History(tmp_path/'actual.sqlite3',repo=REPO);history.sync(force=True)
    rows=history.list(limit=200)['runs']
    expected={'engineering-smoke-01','engineering-smoke-02','engineering-smoke-03','engineering-smoke-04','source-gate-01','source-gate-final'}
    assert expected<={r['name'] for r in rows}
    assert {r['name'] for r in rows if r['origin']=='Reusable pipeline'}>=expected
    for r in rows:
        if r['kind'] in ('legacy_experiment','data_audit'):assert r['started_at'] is None
    assert sum(r['status']=='engineering_smoke_passed' for r in rows)>=2

def test_http_serves_dashboard_only_and_denies_repo_database_and_mutations(tmp_path):
    history,_=fixture(tmp_path);history.sync(force=True)
    server=ThreadingHTTPServer(('127.0.0.1',0),partial(Handler,history=history))
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start();base=f'http://127.0.0.1:{server.server_port}'
    try:
        with urlopen(base+'/runs') as response:
            assert response.status==200 and b'Visual pipeline' in response.read()
            assert 'frame-ancestors' in response.headers['Content-Security-Policy']
        with urlopen(base+'/api/runs') as response:assert json.load(response)['total']==1
        for path in ['/../pyproject.toml','/%2e%2e/pyproject.toml','/benchmarks/runs/run-history.sqlite3','/.hallmark/','/api/runs/not-a-run','/api/runs?limit=oops']:
            with pytest.raises(HTTPError):urlopen(base+path)
        with pytest.raises(HTTPError) as exc:urlopen(Request(base+'/api/runs',data=b'{}',method='POST'))
        assert exc.value.code==405
    finally:server.shutdown();server.server_close();thread.join(timeout=2)

def test_visual_details_keep_issue_counts_and_practice_summary_without_scores(tmp_path):
    history,directory=fixture(tmp_path)
    report=json.loads((directory/'report.json').read_text())
    report['issues']=[{'code':'split_count','message':f'Group {i} too small'} for i in range(6)]
    save(directory/'report.json',report)
    save(directory/'smoke.worker.json',{'artificial_batch_audit':{'case_option_counts':[2,8,3],'includes_none_valid':True,'includes_multiple_valid':True},'reload_max_abs_error':0.0,'scores':[{'private':'must not be copied'}]})
    history.sync(force=True);detail=history.detail(history.list()['runs'][0]['id'])
    assert detail['issues'][0]['count']==6 and len(detail['issues'][0]['examples'])==4
    assert detail['practice_summary']=={'menu_sizes':[2,8,3],'includes_no_match':True,'includes_multiple_correct':True,'reload_difference':0.0}
    assert 'must not be copied' not in json.dumps(detail)

def test_refusal_run_shows_failed_calibration_as_diagnostic_only(tmp_path):
    history,directory=fixture(tmp_path,'candidate_rejected')
    report=json.loads((directory/'report.json').read_text())
    report.update(experiment_kind='frozen_picker_reliability',reason='No feasible refusal cutoff',
                  calibration={'candidate':{'feasible':False,'selected':None,'best_safe_diagnostic':{'metrics':{'correct_accepted':4,'unsupported_accepted':0}}}},
                  checks={'calibration_reliability_passed':False})
    save(directory/'report.json',report);history.sync(force=True)
    detail=history.detail(history.list()['runs'][0]['id'])
    assert detail['outcome']=='No feasible refusal cutoff'
    assert detail['checks']['calibration_reliability_passed'] is False
    assert detail['metrics'][0]['label'].startswith('Calibration diagnostic only:')
    assert 'scores' not in json.dumps(detail)

def test_training_audit_counts_are_distinct_from_model_accuracy(tmp_path):
    history,directory=fixture(tmp_path,'blocked')
    report=json.loads((directory/'report.json').read_text())
    report.update(experiment_kind='training_target_audit',reason='Target contract needs clarification',
                  audit_summary={'training_cases':141,'reviewers_agree':139,'ambiguity_flagged':18},
                  checks={'new_target_qualified_for_training':False})
    save(directory/'report.json',report);history.sync(force=True)
    detail=history.detail(history.list()['runs'][0]['id'])
    assert detail['outcome']=='Target contract needs clarification'
    assert detail['metrics'][1]=={'label':'Audit: reviewers agree','value':139,'unit':'count'}
    assert detail['checks']['new_target_qualified_for_training'] is False

def test_input_trace_exposes_individual_choices_without_raw_requests_or_accuracy_rates(tmp_path):
    history,directory=fixture(tmp_path,'blocked')
    report=json.loads((directory/'report.json').read_text())
    report.update(experiment_kind='compact_input_sensitivity',reason='Trace is not a benchmark',
        diagnostic={'reference_cases':3,'supported_reference_cases':1,'results':[
            {'arm':'old','traces':[{'id':'d1','reference_kind':'supported','forced_choice_id':'a','strict_reference_choice_hit':True,'request':'private request'}]},
            {'arm':'enriched','traces':[{'id':'d1','reference_kind':'supported','forced_choice_id':'a','strict_reference_choice_hit':True}]}]})
    save(directory/'report.json',report);history.sync(force=True)
    detail=history.detail(history.list()['runs'][0]['id'])
    assert detail['outcome']=='Trace is not a benchmark'
    assert detail['trace_rows']==[{'id':'d1','reference_kind':'supported','old_choice':'a','enriched_choice':'a','old_reference_hit':True,'enriched_reference_hit':True}]
    assert 'private request' not in json.dumps(detail)
    assert all('accuracy' not in m['label'].lower() for m in detail['metrics'])

def test_representation_audit_publishes_only_input_counts_not_source_text(tmp_path):
    history,directory=fixture(tmp_path,'research_gates_passed')
    report=json.loads((directory/'report.json').read_text())
    report.update(experiment_kind='representation_comparison',reason='Source-only packaging audit',
        comparison_counts={'contracts':58,'fields':221,'prose_qualified':2,'named_facts_qualified':0,
                           'prose_full_menus':0,'named_facts_full_menus':0,'private_text':'native secret'},
        ledger={'source':'native secret'})
    save(directory/'report.json',report);history.sync(force=True)
    detail=history.detail(history.list()['runs'][0]['id'])
    assert detail['outcome']=='Source-only packaging audit'
    assert len(detail['metrics'])==6
    assert detail['metrics'][0]=={'label':'Tool definitions checked','value':58,'unit':'count'}
    assert 'native secret' not in json.dumps(detail)

def test_long_tool_input_counts_are_availability_without_private_source_or_model_results(tmp_path):
    history,directory=fixture(tmp_path,'research_gates_passed')
    report=json.loads((directory/'report.json').read_text())
    report.update(experiment_kind='long_tool_input_accounting',reason='Saved-count audit only',
        input_budget_counts={'48':{'qualified_contracts':33,'complete_menus':6},
            '128':{'qualified_contracts':42,'complete_menus':9},
            '256':{'qualified_contracts':51,'complete_menus':21,'private_source':'secret source'}},
        saved_inputs={'text':'secret source'})
    save(directory/'report.json',report);history.sync(force=True)
    detail=history.detail(history.list()['runs'][0]['id'])
    assert detail['outcome']=='Saved-count audit only'
    assert len(detail['metrics'])==6
    assert detail['metrics'][-1]=={'label':'256-token limit: Complete menus','value':21,'unit':'count'}
    assert 'secret source' not in json.dumps(detail)
    assert all('accuracy' not in m['label'].lower() for m in detail['metrics'])

def test_fresh256_actual_results_publish_quality_and_first_use_without_requests(tmp_path):
    history,directory=fixture(tmp_path,'candidate_rejected')
    report=json.loads((directory/'report.json').read_text())
    report.update(experiment_kind='fresh256_phase1',reason='Failed development',
        development={'counts':{'supported':8,'known_none':8,'forced_correct':5,'correct_accepted':0,'supported_refused':8,'known_none_refused':8},'rows':[{'request':'private target'}]},
        development_gates={'forced':False,'useful':False},short_compatibility_passed=True,
        cost_summary={'fresh_model_ready_first_request_ms':{'p95':138.6},'fresh_launch_to_first_response_ms':{'p95':2357},'timings_ms':{'cached':{'p95':6.7}},'cost_gates':{'fresh_first100ms':False}})
    save(directory/'report.json',report);history.sync(force=True)
    detail=history.detail(history.list()['runs'][0]['id'])
    assert detail['checks']['development_quality_passed'] is False
    assert detail['checks']['fresh_first_use_passed'] is False
    assert any(m['label']=='Timing: Fresh first request after model loading p95' and m['value']==138.6 for m in detail['metrics'])
    assert 'private target' not in json.dumps(detail)
