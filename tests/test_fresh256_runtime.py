import pytest
from yus.fresh256_runtime import FreshProfile, FreshRouter
from yus.runtime import DecisionProfile

P='a'*64;C='b'*64
class Backend:
    def __init__(self):self.calls=[]
    def validate_tokens(self,text,limit):
        if len(text.split())+2>limit:raise ValueError('No truncation')
    def encode(self,texts):
        self.calls.extend(texts)
        return [[float(t.startswith('alpha')),float(not t.startswith('alpha'))]+[0.]*382 for t in texts]
    def sync(self):pass
    def describe(self):return {}

def test_old_profile_and_wrong_protocol_are_rejected():
    with pytest.raises(ValueError):FreshRouter(P,DecisionProfile(.5,'old'),_backend=Backend())
    with pytest.raises(ValueError):FreshRouter('c'*64,FreshProfile(.5,P,C),_backend=Backend())
    with pytest.raises(ValueError):FreshProfile(.5,P,C,option_limit=48)

def test_long_whole_inputs_fit256_while48_rejects_without_encoding():
    text='alpha '+'word '*70;options=[{'id':'a','text':text},{'id':'b','text':'beta'}]
    b=Backend();r=FreshRouter(P,FreshProfile(.5,P,C),_backend=b)
    assert r.decide('alpha request',options).choice_id=='a'
    small=Backend()
    with pytest.raises(ValueError):FreshRouter(P,option_limit=48,_backend=small).score('alpha',options)
    assert small.calls==[]

def test_changed_text_same_id_is_not_a_cache_hit_and_hits_still_validate():
    b=Backend();r=FreshRouter(P,FreshProfile(.5,P,C),_backend=b)
    a=[{'id':'a','text':'alpha'},{'id':'b','text':'beta'}]
    r.prepare(a);r.prepare(a)
    assert b.calls==['alpha','beta']
    assert r.decide('alpha',[{'id':'a','text':'beta changed'},{'id':'b','text':'alpha new'}]).choice_id=='b'
    with pytest.raises(ValueError):r.score('alpha',[{'id':'a','text':'alpha '+'x '*255},{'id':'b','text':'beta'}])

def test_no_acceptance_without_fresh_calibration_and_ties_abstain():
    options=[{'id':'a','text':'beta one'},{'id':'b','text':'beta two'}]
    with pytest.raises(ValueError):FreshRouter(P,_backend=Backend()).decide('beta',options)
    d=FreshRouter(P,FreshProfile(.5,P,C),_backend=Backend()).decide('beta',options)
    assert d.choice_id is None and d.reason=='score_tie'

def test_complete_valid_set_metrics_do_not_credit_wrong_acceptance_or_tied_rank():
    from yus.fresh256_worker import metrics
    from types import SimpleNamespace
    options=[{'id':'a','text':'alpha'},{'id':'b','text':'beta'}]
    cases=[{'id':'multi','menu_id':'m','family':'f','request':'x','options':options,'valid_option_ids':['a','b']},
           {'id':'wrong','menu_id':'m','family':'f','request':'x','options':options,'valid_option_ids':['b']},
           {'id':'none','menu_id':'m','family':'f','request':'x','options':options,'valid_option_ids':[]}]
    rows=[{'id':'multi','scores':{'a':.8,'b':.8}}, {'id':'wrong','scores':{'a':.9,'b':.1}}, {'id':'none','scores':{'a':.3,'b':.2}}]
    m=metrics(cases,rows,SimpleNamespace(threshold=.5,scope='test'))['counts']
    assert m['supported']==2 and m['known_none']==1
    assert m['forced_correct']==0 and m['correct_accepted']==0
    assert m['supported_refused']==1 and m['wrong_supported_accepted']==1 and m['known_none_refused']==1
