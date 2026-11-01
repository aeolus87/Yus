import numpy as np
import pytest
import json

from yus import operation_topic as ot
from yus.operation_topic import summarize,validate_data
from yus.projector_data import read
from yus.benchmark import digest


def data():
    return read('benchmarks/challenges/operation-topic-v1.json')


def test_authored_factorial_and_exact_context_pairs():
    d=data();validate_data(d)
    d['queries'][0]['text']+=' Changed.'
    with pytest.raises(ValueError,match='prefix'):
        validate_data(d)


def test_named_confusion_and_pair_cutoff_are_separate_from_class_mean_choice():
    d=data();means=np.tile(np.array([-9.,-9.,-8.,-8.,-7.,-7.]),(36,1));orders=np.stack([means,means])
    s=summarize(d,means,orders,-3.635)
    assert s['correct']==12 and s['same_class_pairs_accepted']==0 and s['different_class_pairs_accepted']==0
    assert s['named_confusions']['information_to_creation']['repeated_across_at_least_two_frames']
    assert len(s['matched_context'])==18 and s['matched_context_prediction_changes']==0


def test_class_ties_use_frozen_order():
    d=data();means=np.zeros((36,6));s=summarize(d,means,np.stack([means,means]),1.)
    assert all(r['predicted']=='music_duration' for r in s['queries'])


def test_blind_packet_duplicate_cannot_hide_omitted_item(tmp_path,monkeypatch):
    d=data();items=d['queries']+d['references'];contract=d['contract']
    packet=[{'opaque_id':str(i),'text':x['text']} for i,x in enumerate(items)]
    mapping=[{'opaque_id':str(i),'id':x['id']} for i,x in enumerate(items)]
    review={'judgments':[{'opaque_id':str(i),'label':x['target'],'confidence':'high','reason':'Synthetic schema fixture.'} for i,x in enumerate(items)]}
    packet[1]=packet[0];review['packet_sha256']=digest(packet)
    for name,value in [('blind-labels.json',packet),('label-review.json',review),('blind-mapping.json',mapping),('contract.json',contract)]:
        (tmp_path/name).write_text(json.dumps(value))
    monkeypatch.setattr(ot,'ROOT',tmp_path)
    with pytest.raises(ValueError,match='packet ID coverage'):
        ot.review_alignment(data())
