"""Seal complete independent visible reviews before any comparison/native lookup."""
from collections import Counter
from datetime import datetime, timezone
import json
from yus.requirement_pilot import ROOT, OUT, read, sha, write, validate_review

plan = read(OUT / 'plan.json'); approval = read(OUT / 'plan-review.json')
if approval['plan_sha256'] != sha(OUT / 'plan.json') or approval['code_sha256'] != sha(ROOT / 'src/yus/requirement_pilot.py'):
    raise ValueError('Approved plan or code differs')
if any(sha(ROOT / p) != h for p, h in plan['bindings'].items()):
    raise ValueError('Frozen pilot material changed')
packet = read(OUT / 'blind-packet.json'); packet_sha = sha(OUT / 'blind-packet.json')
names = ['blind-review-a.json', 'blind-review-b.json']
reviews = [read(OUT / n) for n in names]
parsed = [validate_review(r, packet, packet_sha) for r in reviews]
seal = {'sealed_utc': datetime.now(timezone.utc).isoformat(), 'plan_sha256': sha(OUT / 'plan.json'),
        'reviews': {n: sha(OUT / n) for n in names}, 'packet_sha256': packet_sha,
        'each_review_validated_before_sealing': True, 'comparison_and_native_lookup_not_yet_done': True}
write(OUT / 'reviews-seal.json', seal)
# Only after the seal exists, compare visible documentary assessments.
rows = []
for case in packet:
    key = case['id']; a, b = [r[key] for r in parsed]
    rows.append({'id': key, 'a': a, 'b': b,
                 'option_states_agree': a['option_statuses'] == b['option_statuses'],
                 'case_states_agree': a['case_status'] == b['case_status'],
                 'intent_agrees': reviews[0]['reviews'][[r['id'] for r in reviews[0]['reviews']].index(key)]['intent_status'] == reviews[1]['reviews'][[r['id'] for r in reviews[1]['reviews']].index(key)]['intent_status']})
summary = {'status': 'visible_reviews_sealed_and_compared_no_gold_changes', 'cases': len(packet),
           'per_review': {name: {'case_states': dict(Counter(r['case_status'] for r in p.values())),
               'option_states': dict(Counter(s for r in p.values() for s in r['option_statuses'].values())),
               'known_supported_action_available': sum(bool(r['documented_supported_ids']) for r in p.values()),
               'complete_description_sets': sum(r['complete_description_set_determined'] for r in p.values()),
               'missing_argument_values_flagged': sum(bool(r['missing_argument_values']) for r in p.values())} for name, p in zip(names, parsed)},
           'agreement': {'all_option_states': sum(r['option_states_agree'] for r in rows),
                         'case_states': sum(r['case_states_agree'] for r in rows),
                         'intent': sum(r['intent_agrees'] for r in rows),
                         'individual_option_states': sum(r['a']['option_statuses'][k] == r['b']['option_statuses'][k] for r in rows for k in r['a']['option_statuses']),
                         'total_options': sum(len(c['options']) for c in packet)},
           'rows': rows, 'reviews_seal_sha256': sha(OUT / 'reviews-seal.json'),
           'limits': ['AI-provisional documentary judgments, not API execution or model accuracy.',
                      'Case undocumented means at least one offered option has an unresolved outcome; a known supported action may still be available.',
                      'Semantic requirement alignment and completeness require peer review; outcome IDs alone are not aligned across reviewers.',
                      'Purposive TRAIN selection is not a prevalence estimate or independent test.'],
           'existing_labels_modified': False}
if any(sha(OUT / n) != h for n, h in seal['reviews'].items()):
    raise ValueError('Review changed during comparison')
write(OUT / 'visible-results.json', summary)
print(json.dumps({k: v for k, v in summary.items() if k != 'rows'}, indent=2))
