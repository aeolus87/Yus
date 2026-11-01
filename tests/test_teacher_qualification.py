import numpy as np
import pytest

from yus import teacher_qualification as tq
from yus.teacher_qualification import expand, control_weights, metrics
from yus.pair_probe import make_pairs, normalize


def test_old_positive_and_hard_pairs_preserved_and_random_stays_in_bank():
    rr = [{'id': str(i), 'category': c} for i, c in enumerate(['a','a','b','b','c'])]
    u = normalize(np.array([[1.,0.], [.9,.1], [.8,.2], [.7,.3], [0.,1.]]))
    original = make_pairs(rr,u,[0],[1,2,3,4])
    pp = expand(rr,u,original,[1,2,3,4])
    assert pp[0]['reference'] == original[0]['reference']
    assert pp[2]['reference'] == original[1]['reference']
    assert pp[1]['reference'] in [2,3,4]
    assert [p['stratum'] for p in pp] == ['positive','random','hard']


def test_control_weights_balance_roots_and_positive_negative_totals():
    pairs = [{'anchor_root': c, 'target': int(s=='positive'), 'stratum': s}
             for c,n in [('a',1),('b',3)] for _ in range(n) for s in ['positive','random','hard']]
    w = control_weights(pairs)
    for c in ['a','b']:
        pos = sum(v for p,v in zip(pairs,w) if p['anchor_root']==c and p['target'])
        neg = sum(v for p,v in zip(pairs,w) if p['anchor_root']==c and not p['target'])
        assert np.isclose(pos,neg) and np.isclose(pos,3.)
    assert np.isclose(w.mean(),1.)


def test_metrics_keep_random_and_hard_strata_separate():
    pairs = [{'anchor_root':'a','stratum':s} for _ in range(2) for s in ['positive','random','hard']]
    scores = {'teacher':np.array([1.,-1.,2.,1.,-1.,2.])}
    assert metrics(pairs,scores,{'teacher':0.},'random')[0]['teacher']['auc'] == 1.
    assert metrics(pairs,scores,{'teacher':0.},'hard')[0]['teacher']['auc'] == 0.


def test_calibration_replay_rejects_wrong_order_average(tmp_path,monkeypatch):
    monkeypatch.setattr(tq,'ROOT',tmp_path)
    pp = [{'fold':i,'pairs':{'calibration':[{'anchor':0,'reference':1}]}} for i in range(3)]
    u = np.eye(2); t={'records':[{'control':{'coefficient':2.,'intercept':1.}} for _ in range(3)]}
    arrays={}; cal={'records':[]}
    for i in range(3):
        for name,value in [('teacher',[2.]),('cosine',[0.]),('control',[1.]),('orders',[1.,3.])]:
            arrays[f'{i}_{name}']=np.array(value)
        cal['records'].append({'fold':i,'positive_n':1,'thresholds':{'teacher':2.,'cosine':0.,'control':1.},'accepted':{'teacher':1,'cosine':1,'control':1}})
    np.savez_compressed(tmp_path/'calibration-scores.npz',**arrays)
    tq.validate_calibration(cal,t,pp,u)
    arrays['0_teacher']=np.array([99.])
    np.savez_compressed(tmp_path/'calibration-scores.npz',**arrays)
    with pytest.raises(ValueError,match='source score replay'):
        tq.validate_calibration(cal,t,pp,u)
