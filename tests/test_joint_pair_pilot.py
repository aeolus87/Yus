import math
import pytest
from yus.joint_pair_pilot import calibrate, decide, metrics, build_fixtures, handler, quality_gates


def cases():
    return [{'id':str(i),'request':'request','options':[{'id':'a','text':'tool a'},{'id':'b','text':'tool b'}],
             'valid_option_ids':['a','b'] if i<16 else [],'family':'f','category':'direction'} for i in range(32)]


def test_calibration_uses_all_known_none_scores_and_own_scale():
    c=cases();rows=[{'id':x['id'],'scores':{'a':1.0 if i<16 else 5.0,'b':-2.}} for i,x in enumerate(c)]
    assert calibrate(c,rows)==math.nextafter(5.,math.inf)
    rows[-1]['scores']['a']=float('nan')
    with pytest.raises(ValueError):calibrate(c,rows)


def test_complete_valid_sets_ties_and_refusals_are_distinct():
    c=cases();rows=[{'id':x['id'],'scores':{'a':1.,'b':1.}} for x in c]
    m=metrics(c,rows,0.)
    assert m['counts']['ties']==32
    assert m['counts']['forced_correct']==0
    assert m['counts']['supported_refused']==16
    assert m['counts']['known_none_refused']==16
    assert not all(quality_gates(m).values())
    rows[0]['scores']={'a':2.,'b':1.}
    assert metrics(c,rows,0.)['counts']['correct_accepted']==1


def test_missing_or_extra_score_and_unknown_cases_are_not_silent_none():
    c=cases();rows=[{'id':x['id'],'scores':{'a':1.}} for x in c]
    with pytest.raises(ValueError):metrics(c,rows,0.)
    c[-1]['label_state']='unknown'
    with pytest.raises(ValueError):calibrate(c,rows)


def test_native_cost_pool_has_distinct_actual_eviction_capacity():
    pool={'options':[{'id':str(i),'text':f'unchanged native source {i}'} for i in range(16)]}
    cal=cases()
    for i,c in enumerate(cal):c['options']=pool['options'][(i%4)*2:(i%4)*2+2]
    fixtures,opts=build_fixtures(cal,pool)
    assert [len(fixtures[str(i)]['options']) for i in (2,4,8)]==[2,4,8]
    assert len({o['text'] for o in opts})==16
    with pytest.raises(ValueError):build_fixtures(cal,{'options':opts[:8]})


def test_handler_serializes_actual_decision_and_cutoff_does_not_change_rank():
    class Fake:
        def score(self,request,options):return {'a':3.,'b':2.}
    fixture={'request':'x','options':[{'id':'a','text':'A'},{'id':'b','text':'B'}]}
    assert '"choice":null' in handler(Fake(),fixture,4.)
    assert '"choice":"a"' in handler(Fake(),fixture,2.)
    assert decide({'a':3.,'b':2.},4.)['top']==decide({'a':3.,'b':2.},2.)['top']=='a'
