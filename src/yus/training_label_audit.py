"""Validate and join sealed blind training reviews without modifying source labels."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/training-audit-v1'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def validate_review(review, packet, packet_sha):
    if review.get('packet_sha256') != packet_sha:
        raise ValueError('Review does not bind the exact packet')
    rows = review.get('reviews')
    if not isinstance(rows, list) or len(rows) != len(packet):
        raise ValueError('Every case needs one complete review')
    offered = {c['id']: {o['id'] for o in c['options']} for c in packet}
    if len(offered) != len(packet):
        raise ValueError('Duplicate packet IDs')
    result = {}
    for r in rows:
        if r['id'] not in offered or r['id'] in result:
            raise ValueError('Unknown or duplicate reviewed ID')
        valid = r.get('valid_option_ids')
        if not isinstance(valid, list) or any(not isinstance(v, str) for v in valid) or len(valid) != len(set(valid)) or not set(valid) <= offered[r['id']]:
            raise ValueError('Invalid complete action set')
        if r.get('eligibility') not in ('eligible', 'unclear', 'non_english'):
            raise ValueError('Unknown eligibility')
        if not all(isinstance(r.get(k), str) and r[k].strip() for k in ('reason', 'requested_operation', 'coverage_condition')):
            raise ValueError('Missing semantic explanation')
        if not isinstance(r.get('ambiguity_flags'), list) or any(not isinstance(v, str) or not v.strip() for v in r['ambiguity_flags']):
            raise ValueError('Invalid ambiguity flags')
        result[r['id']] = r
    return result


def audit_join(packet, mapping, train, a, b):
    by_train = {c['id']: c for c in train}
    by_packet = {c['id']: c for c in packet}
    if len(mapping) != len(packet) or len(by_train) != len(train) or set(by_train) != {m['training_id'] for m in mapping} or set(by_packet) != {m['audit_id'] for m in mapping}:
        raise ValueError('Training/packet mapping is not a bijection')
    results = []; categories = Counter()
    for m in mapping:
        case = by_train[m['training_id']]; visible = by_packet[m['audit_id']]
        option_map = m['option_id_map']; original_options = {o['id']: o['text'] for o in case['options']}
        if (set(option_map) != {o['id'] for o in visible['options']} or set(option_map.values()) != set(original_options)
                or len(set(option_map.values())) != len(option_map) or visible['request'] != case['request']
                or any(o['text'] != original_options[option_map[o['id']]] for o in visible['options'])):
            raise ValueError('Blind packet changed the request/menu or mapping')
        ra, rb = a[m['audit_id']], b[m['audit_id']]
        va = {option_map[v] for v in ra['valid_option_ids']}; vb = {option_map[v] for v in rb['valid_option_ids']}
        old = set(case['valid_option_ids'])
        category = ('both_match_existing' if va == vb == old else 'reviewers_agree_different' if va == vb
                    else 'reviewers_disagree_one_matches_existing' if old in (va, vb) else 'all_three_differ')
        categories[category] += 1
        flags = ra['ambiguity_flags'] + rb['ambiguity_flags']
        ineligible = ra['eligibility'] != 'eligible' or rb['eligibility'] != 'eligible'
        results.append({'id': case['id'], 'audit_id': m['audit_id'], 'category': category,
                        'authority': case.get('annotation_authority', 'AI-reviewed-provisional'),
                        'existing_valid_option_ids': sorted(old), 'review_a_valid_option_ids': sorted(va),
                        'review_b_valid_option_ids': sorted(vb),
                        'review_a_reason': ra['reason'], 'review_b_reason': rb['reason'],
                        'review_a_operation': ra['requested_operation'], 'review_b_operation': rb['requested_operation'],
                        'review_a_condition': ra['coverage_condition'], 'review_b_condition': rb['coverage_condition'],
                        'ambiguity_flags': flags, 'eligibility_flagged': ineligible,
                        'needs_triage': category != 'both_match_existing' or bool(flags) or ineligible})
    return {'training_cases': len(train), 'categories': dict(categories),
            'reviewers_full_set_agreement': sum(r['review_a_valid_option_ids'] == r['review_b_valid_option_ids'] for r in results),
            'both_match_existing': categories['both_match_existing'],
            'triage_cases': sum(r['needs_triage'] for r in results),
            'flagged_cases': sum(bool(r['ambiguity_flags']) for r in results),
            'eligibility_flagged': sum(r['eligibility_flagged'] for r in results),
            'rows': results,
            'interpretation': 'Provisional AI re-review agreement and differences, not model accuracy, human gold, or a label-error estimate. No original labels changed.'}


def run():
    plan = read(OUT / 'plan.json')
    for path, expected in plan['inputs'].items():
        if sha(ROOT / path) != expected:
            raise ValueError('Frozen source changed')
    packet = read(OUT / 'blind-packet.json'); mapping = read(OUT / 'private-join-map.json')
    for name, key in [('blind-packet.json', 'blind_packet_sha256'), ('private-join-map.json', 'join_map_sha256'), ('rubric.json', 'rubric_sha256')]:
        if sha(OUT / name) != plan[key]:
            raise ValueError('Frozen review material changed')
    paths = [OUT / 'blind-review-a.json', OUT / 'blind-review-b.json']
    reviews = [validate_review(read(p), packet, plan['blind_packet_sha256']) for p in paths]
    # Seal both complete independent reviews before joining old labels or each other.
    seal = {'sealed_utc': datetime.now(timezone.utc).isoformat(),
            'packet_sha256': plan['blind_packet_sha256'], 'plan_sha256': sha(OUT / 'plan.json'),
            'reviews': {p.name: sha(p) for p in paths}, 'code_sha256': sha(Path(__file__))}
    save(OUT / 'reviews-seal.json', seal)
    train = [c for c in read(ROOT / 'benchmarks/challenges/applicability-v2-reviewed-corpus.json')['cases'] if c['split'] == 'train']
    result = audit_join(packet, mapping, train, *reviews)
    result['review_seal_sha256'] = sha(OUT / 'reviews-seal.json')
    if any(sha(p) != seal['reviews'][p.name] for p in paths):
        raise ValueError('Review changed during joining')
    save(OUT / 'label-audit.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'rows'}, indent=2))
    return result


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
