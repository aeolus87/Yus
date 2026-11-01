"""Replay real frozen evidence; mutations must fail rather than relabel silently."""
import json
from pathlib import Path
import shutil

import pytest

from yus import experiment_pipeline as pipeline
from yus import seed_repair as repair


def root_copy(tmp_path):
    paths = [repair.SEED, repair.SOURCE, repair.ASSESSMENT, repair.PACKET, repair.REVIEW,
             'research/applicability-v1/source/manifest.json', 'research/applicability-v1/source/sgd-LICENSE.txt',
             'research/applicability-v1/source/when2call-README.md']
    for relative in paths:
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repair.ROOT / relative, target)
    return tmp_path


def change(root, relative, fn):
    path = root / relative
    value = json.loads(path.read_text())
    fn(value)
    path.write_text(json.dumps(value))


def test_repaired_seed_preserves_full_review_and_never_manufactures_heldout_cases():
    outputs = repair.build()
    data = json.loads(outputs[repair.DATASET]);qual = json.loads(outputs[repair.QUALIFICATION])
    proof = json.loads(outputs[repair.VERIFICATION])
    original = json.loads((repair.ROOT / repair.SEED).read_text())
    assert [(c['id'],c['request'],c['options'],c['valid_option_ids']) for c in data['cases']] == [(c['id'],c['request'],c['options'],c['valid_option_ids']) for c in original['cases']]
    assert len(data['cases']) == 33 and len(data['quarantined']) == 7
    assert {c['split'] for c in data['cases']} == {'train'}
    assert proof['empty_valid_sets'] == 5 and proof['multiple_valid_sets'] == 2
    assert len(proof['native_disagreement_ids_retained']) == 4
    assert qual['dataset_sha256'] == repair.sha_bytes(outputs[repair.DATASET])
    assert qual['status'] not in ('qualified','provisionally_qualified')
    assert not all(qual['gates'].values())
    assert repair.build() == outputs


@pytest.mark.parametrize('mutation', ['answer','request','lineage','drop','quarantine'])
def test_seed_tampering_is_rejected(tmp_path,mutation):
    root = root_copy(tmp_path)
    def mutate(data):
        if mutation == 'answer':data['cases'][0]['valid_option_ids'] = []
        if mutation == 'request':data['cases'][0]['request'] = 'A different request'
        if mutation == 'lineage':data['cases'][0]['provenance']['lineage_group'] = 'fake-family'
        if mutation == 'drop':data['cases'].pop()
        if mutation == 'quarantine':data['quarantined'].pop()
    change(root,repair.SEED,mutate)
    with pytest.raises(ValueError):repair.build(root)


def test_changed_blind_review_or_license_cannot_be_silently_replayed(tmp_path):
    root = root_copy(tmp_path)
    change(root,repair.REVIEW,lambda value:value.update(blind=False))
    with pytest.raises(ValueError,match='binding'):repair.build(root)
    root_copy(tmp_path)
    (root/'research/applicability-v1/source/sgd-LICENSE.txt').write_text('unverified license')
    with pytest.raises(ValueError,match='license'):repair.build(root)


def test_real_repaired_seed_clears_bookkeeping_but_still_blocks_all_workers(tmp_path,monkeypatch):
    outputs = repair.build()
    config = json.loads((repair.ROOT/'benchmarks/experiments/applicability-bce-v1.json').read_text())
    for relative,content in outputs.items():
        target = tmp_path/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(content)
    config['dataset'] = str(tmp_path/repair.DATASET)
    config['qualification'] = str(tmp_path/repair.QUALIFICATION)
    audit,_ = pipeline.validate_data(config)
    assert {i['code'] for i in audit['issues']} == {'qualification_failed','split_count','split_support'}
    assert audit['counts'] == {'train':33,'development':0,'calibration':0,'evaluation':0}
    config_path = tmp_path/'config.json';config_path.write_text(json.dumps(config))
    monkeypatch.setattr(pipeline,'worker',lambda *a,**kw:pytest.fail('Worker must not run'))
    monkeypatch.setattr(pipeline,'freeze',lambda *a,**kw:pytest.fail('Model assets must not be loaded'))
    result = pipeline.execute(config_path,tmp_path/'run')
    assert result['status'] == 'blocked' and not result['evaluation_scored']
    assert not result['protected_confirmation_opened']
