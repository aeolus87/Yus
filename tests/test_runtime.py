import math
import pytest

from yus import Router, Option, DecisionProfile
from yus.runtime import decide_from_scores


class Backend:
    def __init__(self): self.encoded=[]
    def validate_tokens(self,text,limit):
        if len(text.split())>limit: raise ValueError('truncation is disabled')
    def encode(self,texts):
        self.encoded.extend(texts)
        return [[1. if text.startswith('alpha') else 0.,0. if text.startswith('alpha') else 1.]+[0.]*382 for text in texts]
    def sync(self): pass
    def describe(self): return {}


def router(capacity=8):
    backend=Backend();return Router(DecisionProfile(.5,'unit fixture'),_backend=backend,max_cached_options=capacity),backend


def test_arbitrary_ids_permutation_and_renaming_do_not_change_semantic_choice():
    r,b=router();opts=[Option('arbitrary','alpha action'),Option('other','beta action')]
    assert r.decide('alpha request',opts).choice_id=='arbitrary'
    assert r.decide('alpha request',list(reversed(opts))).choice_id=='arbitrary'
    assert r.decide('alpha request',[Option('new','alpha action'),Option('else','beta action')]).choice_id=='new'
    assert b.encoded.count('alpha action')==1 and b.encoded.count('beta action')==1


def test_same_id_with_changed_text_reencodes_instead_of_reusing_old_vector():
    r,b=router();r.prepare([Option('a','alpha old'),Option('b','beta action')])
    s=r.decide('alpha request',[Option('a','beta changed'),Option('b','alpha new')])
    assert s.choice_id=='b' and 'beta changed' in b.encoded and 'alpha new' in b.encoded


def test_lru_keeps_requested_old_hit_while_inserting_seven_missing_options():
    r,b=router();r.prepare([Option(str(i),f'alpha old{i}') for i in range(8)])
    r.prepare([Option('existing','alpha old0')]+[Option(str(i),f'beta new{i}') for i in range(7)])
    assert r.describe()['cached_option_texts']==8
    assert r.decide('alpha request',[Option('x','alpha old0'),Option('y','beta new0')]).choice_id=='x'
    assert b.encoded.count('alpha old0')==1


def test_invalid_options_and_overlength_fail_without_silent_truncation():
    r,b=router()
    for options in [[Option('x','a')],[Option('x','a'),Option('x','b')],[Option('x','A  text'),Option('y','a text')]]:
        with pytest.raises(ValueError):r.decide('request',options)
    with pytest.raises(ValueError,match='truncation'):
        r.decide('word '*129,[Option('a','alpha'),Option('b','beta')])
    with pytest.raises(ValueError,match='truncation'):
        r.decide('request',[Option('a','word '*49),Option('b','beta')])
    assert b.encoded==[]


def test_ties_abstain_and_forced_choice_ignores_ids_and_order():
    p=DecisionProfile(.5,'fixture')
    a=decide_from_scores([Option('z','Alpha'),Option('a','Beta')],[.8,.8],p)
    b=decide_from_scores([Option('newb','Beta'),Option('newa','Alpha')],[.8,.8],p)
    assert a.choice_id is None and a.reason=='score_tie' and a.forced_choice_id=='z'
    assert b.forced_choice_id=='newa'
    assert decide_from_scores([Option('a','Alpha'),Option('b','Beta')],[.49,.2],p).reason=='below_profile_threshold'
    with pytest.raises(ValueError):decide_from_scores([Option('a','Alpha'),Option('b','Beta')],[math.nan,.2],p)
