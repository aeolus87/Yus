"""Repair the reviewed development seed's contract without qualifying a corpus.

Only reads frozen feasibility/review evidence, never model or protected test data.
All previously inspected seed cases are reserved for training, not fresh tests.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SEED = 'benchmarks/challenges/applicability-v1-reviewed-seed.json'
SOURCE = 'benchmarks/challenges/applicability-v1-feasibility-source.json'
ASSESSMENT = 'research/applicability-v1/assessment.json'
PACKET = 'research/applicability-v1/blind-packet.json'
REVIEW = 'research/applicability-v1/blind-review.json'
DATASET = 'benchmarks/challenges/applicability-v1-training-seed.json'
QUALIFICATION = 'research/applicability-v1/seed-repair-qualification.json'
VERIFICATION = 'research/applicability-v1/seed-repair-verification.json'


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def encoded(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode()


def unique(rows, field='id'):
    result = {r[field]: r for r in rows}
    if len(result) != len(rows):
        raise ValueError(f'Duplicate {field} in frozen evidence')
    return result


def build(root=ROOT):
    root = Path(root)
    blobs = {p: (root / p).read_bytes() for p in (SEED, SOURCE, ASSESSMENT, PACKET, REVIEW)}
    seed, source, assessment, packet, review = [json.loads(blobs[p]) for p in (SEED, SOURCE, ASSESSMENT, PACKET, REVIEW)]
    hashes = {p: sha_bytes(b) for p, b in blobs.items()}
    expected = {'source_sha256': hashes[SOURCE], 'packet_sha256': hashes[PACKET], 'review_sha256': hashes[REVIEW]}
    if assessment['binding'] != expected or seed['source_assessment_sha256'] != hashes[ASSESSMENT] or review['packet_sha256'] != hashes[PACKET]:
        raise ValueError('Frozen source/review/assessment binding differs')
    if not review.get('blind') or not review.get('reviewer_AI') or review.get('reviewer_human'):
        raise ValueError('Expected preserved blind provisional AI review')
    native = unique(source['attempts']); blind = unique(review['records']); visible = unique(packet)
    assessed = unique(assessment['rows']); original = unique(seed['cases'])
    if set(native) != set(blind) or set(native) != set(visible) or set(native) != set(assessed):
        raise ValueError('Frozen evidence coverage differs')
    eligible = set()
    for key, s in native.items():
        if visible[key] != {'id': key, **s['runtime']}:
            raise ValueError('Blind packet differs from source-visible input')
        j = blind[key]
        positions = j['supported_ids']
        if any(type(i) is not int or not 0 <= i < len(s['runtime']['actions']) for i in positions) or len(set(positions)) != len(positions):
            raise ValueError('Invalid full-set positions in blind review')
        keep = j['sufficient_context'] and j['English_scope'] == 'within' and 'composite_contract' not in j['flags']
        if assessed[key]['eligible'] != keep or sorted(positions) != assessed[key]['blind_supported_ids']:
            raise ValueError('Assessment differs from the saved blind review')
        if keep:
            eligible.add(key)
    if set(original) != eligible:
        raise ValueError('Seed must include every eligible full-set example, including disagreements and multiple-valid cases')
    if {r['id'] for r in seed['quarantined']} != set(native) - eligible:
        raise ValueError('Quarantine coverage differs')
    # Verify the primary license artifacts against the pinned construction manifest.
    manifest = json.loads((root / 'research/applicability-v1/source/manifest.json').read_text())
    refs = {}
    for source_name, filename in [('SGD', 'sgd-LICENSE.txt'), ('When2Call', 'when2call-README.md')]:
        ref = next(item for item in manifest if item['path'].endswith('/' + filename))
        if sha_bytes((root / ref['path']).read_bytes()) != ref['sha256']:
            raise ValueError('Pinned license evidence differs')
        refs[source_name] = ref
    data = deepcopy(seed)
    data.update(language='en', annotation_status='AI-reviewed-provisional',
                scope='Previously inspected development seed reserved for training only; not a qualified corpus or fresh test.',
                label_policy='Every offered action that can achieve the visible requested outcome is positive; include complete valid sets, including empty and multiple. Missing arguments alone do not imply missing capability. Hidden dialogue-stage targets are not visible-outcome truth. Ambiguous context, non-English and composite cases remain quarantined.',
                licenses=deepcopy(source['licenses']), license_evidence=refs,
                split_policy='All 33 previously inspected examples are training-only reservations. No fresh calibration/development/evaluation examples are claimed. Family descendants must stay together in future additions.',
                evidence_sha256=hashes)
    for c in data['cases']:
        s, j = native[c['id']], blind[c['id']]
        if c['request'] != s['runtime']['request'] or [o['text'] for o in c['options']] != s['runtime']['actions']:
            raise ValueError('Seed input differs from reviewed visible input')
        expected_ids = [c['options'][i]['id'] for i in sorted(j['supported_ids'])]
        if sorted(c['valid_option_ids']) != sorted(expected_ids):
            raise ValueError('Seed answer differs from full-set blind review')
        for field in ('source', 'source_unit', 'lineage_group'):
            if c['provenance'][field] != s[field]:
                raise ValueError('Seed source lineage differs')
        c['split'] = 'train'
        if s.get('api_family_key'):
            c['provenance']['api_family_key'] = s['api_family_key']
        c['review_evidence'] = {'review_sha256': hashes[REVIEW], 'reason': j['reason'],
                                'supported_positions': sorted(j['supported_ids']), 'status': 'AI-reviewed-provisional'}
    dataset_bytes = encoded(data)
    # Structural replay is not a new semantic review and cannot overturn a failed source gate.
    qualification = {'status': 'seed_repaired_not_qualified', 'dataset_sha256': sha_bytes(dataset_bytes),
                     'gates': {'saved_review_replayed': True, 'original_source_conversion_qualified': all(v is True for v in assessment['gates'].values()),
                               'expanded_corpus_independently_reviewed': False, 'fresh_heldout_groups_available': False},
                     'source_assessment_sha256': hashes[ASSESSMENT], 'annotation_status': 'AI-reviewed-provisional',
                     'note': 'Replay verifies existing labels and metadata only. No new independent annotation, corpus qualification or training authorization.'}
    verification = {'status': 'seed_contract_repaired_training_still_blocked', 'inputs_sha256': hashes,
                    'dataset_sha256': sha_bytes(dataset_bytes), 'eligible_cases': len(eligible),
                    'quarantined_cases': len(data['quarantined']), 'empty_valid_sets': sum(not c['valid_option_ids'] for c in data['cases']),
                    'multiple_valid_sets': sum(len(c['valid_option_ids']) > 1 for c in data['cases']),
                    'native_disagreement_ids_retained': sorted(k for k in eligible if not assessed[k]['matches']),
                    'splits': {'train': len(eligible), 'development': 0, 'calibration': 0, 'evaluation': 0},
                    'new_independent_semantic_review': False, 'training_started': False, 'protected_confirmation_opened': False}
    return {DATASET: dataset_bytes, QUALIFICATION: encoded(qualification), VERIFICATION: encoded(verification)}


def main():
    outputs = build()
    for relative, content in outputs.items():
        (ROOT / relative).write_bytes(content)
    print(json.dumps(json.loads(outputs[VERIFICATION]), indent=2))


if __name__ == '__main__':
    main()
