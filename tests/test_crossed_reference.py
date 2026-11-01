import numpy as np
import pytest

from yus import crossed_reference as cr
from yus.projector_data import read


def row(id, predicted, target='music_duration', margin=0.):
    return {'id': id, 'target': target, 'predicted': predicted, 'target_margin': margin}


def test_bank_changes_distinguish_corrections_regressions_and_wrong_to_wrong():
    a = {'correct': 1, 'rows': [row('a','timer_create'),row('b','music_duration'),row('c','timer_create')]}
    b = {'correct': 1, 'rows': [row('a','music_duration',margin=2.),row('b','timer_create',margin=-1.),row('c','timer_remaining')]}
    s = cr.bank_comparison(a,b)
    assert s['correct_delta_new_minus_old'] == 0 and s['prediction_changes'] == 3
    assert s['transitions'] == {'both_correct':0,'both_wrong':1,'wrong_to_correct':1,'correct_to_wrong':1}
    assert s['mean_target_margin_delta'] == pytest.approx(1/3)


def test_bank_comparison_rejects_unmatched_query_sets():
    with pytest.raises(ValueError,match='identical queries'):
        cr.bank_comparison({'rows':[row('old','music_duration')]},{'rows':[row('new','music_duration')]})


def test_all_cells_keep_ties_and_model_contrasts_without_choosing_a_bank():
    old = read(cr.OLD); new = read(cr.NEW)
    cells = {a+'_'+b:{'class_order':old['class_order'],'queries':q['queries'],'references':r['references']}
             for a,q in [('old',old),('new',new)] for b,r in [('old',old),('new',new)]}
    arrays={}
    for arm in cr.SPEC['models']:
        for cell in cells:
            arrays[arm+'_'+cell]=np.zeros(216)
            arrays[arm+'_'+cell+'_orders']=np.zeros(432)
    s=cr.summarize(cells,arrays)
    assert all(v['correct']==12 for r in s['records'].values() for v in r['cells'].values())
    assert all(r['paired_bank_effect']['old']['prediction_changes']==0 for r in s['records'].values())
    assert s['no_bank_selection'] and len(s['per_class_count_contrasts'])==4
    arrays['repair_old_new_orders'][0]=1.
    with pytest.raises(ValueError,match='averaging'):
        cr.summarize(cells,arrays)
