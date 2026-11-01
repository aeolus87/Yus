import numpy as np
import pytest
import json
from dataclasses import asdict
from yus import runtime_acceptance as ra
from yus.runtime import DecisionProfile,decide_from_scores
from yus.benchmark import digest
from yus.projector_data import sha
from yus.runtime_acceptance import fit_threshold,metrics


def test_single_calibration_threshold_uses_none_scores_not_supported_outcomes():
    cases=[{'id':'s','gold':'a'},{'id':'n','gold':None}]
    rows=[{'id':'s','top_score':.9},{'id':'n','top_score':.7}]
    value=fit_threshold(cases,rows)
    assert value==np.nextafter(.7,np.inf) and value>.7
    rows[0]['top_score']=-.5
    assert fit_threshold(cases,rows)==value
    with pytest.raises(ValueError):fit_threshold(cases,list(reversed(rows)))


def test_abstention_does_not_hide_forced_choice_errors_or_inflate_coverage():
    cases=[{'id':'a','gold':'yes'},{'id':'b','gold':'yes'},{'id':'c','gold':None},{'id':'d','gold':'yes'}]
    rows=[{'id':'a','forced_choice_id':'yes','choice_id':None},
          {'id':'b','forced_choice_id':'no','choice_id':'no'},
          {'id':'c','forced_choice_id':'yes','choice_id':'yes'},
          {'id':'d','error':'failure'}]
    s=metrics(cases,rows)
    assert s['supported']==3 and s['supported_forced_choice_correct']==1
    assert s['supported_correct_accepted']==0 and s['supported_wrong_accepted']==1
    assert s['supported_abstained']==1 and s['none_accepted']==1 and s['errors']==1


def test_profile_and_threshold_must_reproduce_development_rule_not_just_file_hashes(tmp_path,monkeypatch):
    cases=[{'id':str(i),'gold':'a' if i<20 else None,'options':[{'id':'a','text':'Action A'},{'id':'b','text':'Action B'}]} for i in range(40)]
    rows=[{'id':c['id'],**decide_from_scores(c['options'],[.9 if c['gold'] else .7,.2],DecisionProfile(-2.,'fixture')).to_dict()} for c in cases]
    monkeypatch.setattr(ra,'ROOT',tmp_path);monkeypatch.setattr(ra,'PROFILE',tmp_path/'profile.json')
    f={'freeze':'fixture'};threshold=ra.fit_threshold(cases,rows)
    (tmp_path/'development-scores.json').write_text(json.dumps({'lexical':rows,'minilm':rows}))
    ra.PROFILE.write_text(json.dumps(asdict(DecisionProfile(threshold,ra.PROFILE_SCOPE))))
    cal={'freeze':digest(f),'development_scores_sha256':sha(tmp_path/'development-scores.json'),
         'minilm_profile_sha256':sha(ra.PROFILE),'acceptance_unopened':True,'thresholds':{'lexical':threshold,'minilm':threshold}}
    (tmp_path/'calibration.json').write_text(json.dumps(cal))
    ra.validate_calibration(f,{'development':{'cases':cases}})
    cal['thresholds']['minilm']=.1
    ra.PROFILE.write_text(json.dumps(asdict(DecisionProfile(.1,ra.PROFILE_SCOPE))))
    cal['minilm_profile_sha256']=sha(ra.PROFILE)
    (tmp_path/'calibration.json').write_text(json.dumps(cal))
    with pytest.raises(ValueError,match='Threshold'):
        ra.validate_calibration(f,{'development':{'cases':cases}})
