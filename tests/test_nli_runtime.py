import pytest
from yus.nli_runtime import NLIProfile,NLIRouter,hypothesis,TEMPLATE


class Backend:
    def __init__(self):self.calls=[]
    def validate_tokens(self,text,limit):
        if len(text.split())>limit:raise ValueError('limit')
    def logits(self,request,hs):
        self.calls.append((request,hs))
        return [[4.,1.] if 'broken' in h else [0.,2.] for h in hs]
    def sync(self):pass
    def describe(self):return {}


def test_directional_template_label_difference_and_native_scores():
    b=Backend();r=NLIRouter(NLIProfile(0.,'fixture'),_backend=b)
    d=r.decide('It arrived broken',[{'id':'a','text':'Track shipment'},{'id':'b','text':'Help with broken goods'}])
    assert d.choice_id=='b' and d.scores=={'a':-2.,'b':3.}
    assert d.native_logits['b']==[4.,1.]
    assert b.calls==[('It arrived broken',[hypothesis('Track shipment'),hypothesis('Help with broken goods')])]
    assert 'cosine' not in d.score_status and 'probabilities' in d.score_status


def test_prepare_never_caches_contextual_output_and_order_ids_are_opaque():
    b=Backend();r=NLIRouter(NLIProfile(0.,'fixture'),_backend=b)
    oo=[{'id':'x','text':'Help with broken goods'},{'id':'y','text':'Track shipment'}]
    r.prepare(oo);assert b.calls==[]
    assert r.decide('Broken parcel',oo).choice_id=='x'
    assert r.decide('Broken parcel',list(reversed(oo))).choice_id=='x'
    oo[0]={'id':'x','text':'Track a different shipment'};oo[1]={'id':'new','text':'Help with broken goods'}
    assert r.decide('Broken parcel',oo).choice_id=='new'
    assert len(b.calls)==3 and all(len(hs)==2 for _,hs in b.calls)


def test_profile_template_is_bound_and_ties_still_abstain():
    with pytest.raises(ValueError):NLIProfile(0.,'fixture',template='new template')
    r=NLIRouter(NLIProfile(0.,'fixture'),_backend=Backend())
    assert r.decide('request',[{'id':'a','text':'Track shipment'},{'id':'b','text':'Cancel shipment'}]).reason=='score_tie'
    with pytest.raises(ValueError):r.decide('word '*129,[{'id':'a','text':'Track shipment'},{'id':'b','text':'Cancel shipment'}])
