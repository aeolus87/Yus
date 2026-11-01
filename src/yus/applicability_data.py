"""Rebuild the public-source feasibility packet; no training or model access.

Run: PYTHONPATH=src .venv/bin/python -m yus.applicability_data
Inputs are pinned, checksum-verified local source files. Labels in source_native
are evidence to audit, never presumed applicability truth.
"""
import hashlib
import json
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / 'research/applicability-v1'
SOURCE = EVIDENCE / 'source'


def read(name):
    return json.loads((SOURCE / name).read_text())


def build():
    manifest = read('manifest.json')
    for item in manifest:
        path = ROOT / item['path']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256'], path
    from transformers import AutoTokenizer
    revision = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
    snapshot = Path.home() / '.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots' / revision
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    tokenizer_evidence = {name: hashlib.sha256((snapshot / name).read_bytes()).hexdigest() for name in ['tokenizer.json', 'tokenizer_config.json', 'vocab.txt', 'special_tokens_map.json']}

    def mechanical(request, actions):
        reasons = []
        texts = [request] + actions
        if any(any(unicodedata.category(c).startswith('L') and 'LATIN' not in unicodedata.name(c, '') for c in text) for text in texts):
            reasons.append('non_latin_script_letter')
        request_tokens = len(tokenizer(request, add_special_tokens=True, truncation=False)['input_ids'])
        action_tokens = [len(tokenizer(a, add_special_tokens=True, truncation=False)['input_ids']) for a in actions]
        prefixed_request = len(tokenizer('request: ' + request, add_special_tokens=True, truncation=False)['input_ids'])
        prefixed_actions = [len(tokenizer('action: ' + a, add_special_tokens=True, truncation=False)['input_ids']) for a in actions]
        pair_tokens = [len(tokenizer('request: ' + request, 'action: ' + a, add_special_tokens=True, truncation=False)['input_ids']) for a in actions]
        if len(request) > 2048: reasons.append('request_characters_over_2048')
        if request_tokens > 128: reasons.append('request_tokens_over_128')
        if any(len(a) > 2048 for a in actions): reasons.append('action_characters_over_2048')
        if any(n > 48 for n in action_tokens): reasons.append('action_tokens_over_48')
        if max([prefixed_request] + prefixed_actions + pair_tokens) > 256: reasons.append('prefixed_model_context_over_256')
        canonical = [' '.join(unicodedata.normalize('NFKC', a).casefold().split()) for a in actions]
        if len(set(canonical)) != len(canonical): reasons.append('duplicate_canonical_actions')
        if not 2 <= len(actions) <= 8: reasons.append('offered_action_count_outside_2_to_8')
        return reasons, {'request_tokens_including_special': request_tokens, 'action_tokens_including_special': action_tokens, 'request_characters': len(request), 'action_characters': [len(a) for a in actions], 'prefixed_request_tokens_including_special': prefixed_request, 'prefixed_action_tokens_including_special': prefixed_actions, 'prefixed_pair_tokens_including_special': pair_tokens}

    schemas = {s['service_name']: s for s in read('sgd-schema.json')}
    attempts = []
    # Structural selector v3, fixed before any blind annotation: first USER,
    # one frame, INFORM_INTENT matching active intent, 2-8 native descriptions.
    structural_log = []
    families = {}
    for source_file in sorted(SOURCE.glob('sgd-dialogues_*.json')):
        for dialogue in json.loads(source_file.read_text()):
            turn_index, turn = next((n, t) for n, t in enumerate(dialogue['turns']) if t['speaker'] == 'USER')
            frames = turn['frames']
            reason = None
            if len(frames) != 1:
                reason = 'not_single_frame'
            elif not any(a.get('act') == 'INFORM_INTENT' and frames[0]['state']['active_intent'] in a.get('values', []) for a in frames[0].get('actions', [])):
                reason = 'no_explicit_native_intent_introduction'
            elif not 2 <= len(schemas[frames[0]['service']]['intents']) <= 8:
                reason = 'offered_action_count_outside_2_to_8'
            descriptions = [a['description'] for f in frames for a in schemas[f['service']]['intents']]
            mechanical_reasons, counts = mechanical(turn['utterance'], descriptions)
            reasons = ([reason] if reason else []) + mechanical_reasons
            if reasons:
                structural_log.append({'source': 'SGD', 'record': dialogue['dialogue_id'], 'reasons': list(dict.fromkeys(reasons)), 'counts': counts})
            else:
                families.setdefault(frames[0]['service'], []).append((source_file.name, dialogue, turn_index, turn))
    selected = []
    for depth in range(20):
        for family in sorted(families):
            if depth < len(families[family]) and len(selected) < 20:
                selected.append(families[family][depth])
    for source_file, dialogue, turn_index, turn in selected:
        services = list(dict.fromkeys(f['service'] for f in turn['frames']))
        menu = []
        native_menu = []
        for service in services:
            for intent in schemas[service]['intents']:
                menu.append(intent['description'])
                native_menu.append({'service': service, 'intent': intent})
        attempts.append({
            'source': 'SGD', 'source_revision': 'e852981ae34990f4358979625854259302feaa78',
            'source_file': source_file, 'source_record': dialogue['dialogue_id'], 'source_turn_index': turn_index,
            'source_unit': 'sgd:' + dialogue['dialogue_id'],
            'lineage_group': 'sgd:' + services[0],
            'runtime': {'request': turn['utterance'], 'actions': menu},
            'source_native': {'services': {s: schemas[s] for s in services},
                              'menu': native_menu, 'selected_turn': turn,
                              'prior_turns': dialogue['turns'][:turn_index]},
        })
    rows = [json.loads(line) for line in (SOURCE / 'when2call-test.jsonl').read_text().splitlines()]
    by_unit = {}
    for row in rows:
        descriptions = [(json.loads(t) if isinstance(t, str) else t)['description'] for t in row['tools']]
        reasons, counts = mechanical(row['question'], descriptions)
        if reasons:
            structural_log.append({'source': 'When2Call', 'record': row['uuid'], 'source_id': row['source_id'], 'reasons': reasons, 'counts': counts})
        else:
            by_unit.setdefault(row['source_id'], []).append(row)
    strata = ['cannot_answer', 'tool_call', 'request_for_info']
    for i, (unit, variants) in enumerate(list(by_unit.items())[:20]):
        desired = strata[i % 3]
        row = next((r for r in variants if r['correct_answer'] == desired), variants[0])
        tools = [json.loads(t) if isinstance(t, str) else t for t in row['tools']]
        attempts.append({
            'source': 'When2Call', 'source_revision': '0582f7749df63a96fdc3070932e83e72396ace53',
            'source_record': row['uuid'], 'source_unit': 'when2call:' + unit,
            'lineage_group': 'when2call:' + row['source'] + ':' + unit,
            'api_family_key': hashlib.sha256(json.dumps(sorted((json.loads(t) if isinstance(t, str) else t)['name'] for t in row.get('orig_tools', row['tools']))).encode()).hexdigest()[:16],
            'runtime': {'request': row['question'], 'actions': [t['description'] for t in tools]},
            'source_native': row,
            'selection': {'desired_native_stratum': desired, 'fallback': row['correct_answer'] != desired},
        })
    for record in attempts:
        record['id'] = hashlib.sha256(('applicability-v1:' + record['source_unit']).encode()).hexdigest()[:16]
        count = len(record['runtime']['actions'])
        record['structural_exclusions'] = [] if 2 <= count <= 8 else ['offered_action_count_outside_2_to_8']
        record['mechanical_reasons'], record['token_counts'] = mechanical(record['runtime']['request'], record['runtime']['actions'])
        assert not record['mechanical_reasons']
        record['audit_status'] = 'awaiting_provisional_AI_review'
    packet = [{'id': r['id'], **r['runtime']} for r in attempts]
    # Opaque deterministic ordering, unrelated to labels or source order.
    packet.sort(key=lambda r: r['id'])
    result = {
        'version': 1, 'selector_version': 3,
        'mechanical_contract': {'script': 'Reject any Unicode letter not named LATIN; proxy only, not perfect English language identification', 'request': 'max128 tokenizer tokens including special tokens and2048characters', 'action': 'max48 tokenizer tokens including special tokens and2048characters', 'duplicates': 'NFKC casefold whitespace-normalized action equality', 'prefixes': ['request: ', 'action: '], 'max_prefixed_context_tokens':256, 'tokenizer_revision': revision, 'tokenizer_files_sha256':tokenizer_evidence}, 'purpose': 'development-only source-label feasibility; not training or gold',
        'annotation_status': 'AI-only provisional; no human annotation',
        'input_contract': 'Exact source user utterance/question plus exact native intent/tool descriptions; no service context or parameters visible',
        'sampling': {
            'SGD': 'Selector v3: files 001,020,040,060,080; first USER turn only; single frame with native INFORM_INTENT matching active_intent, plus all mechanical contract filters. Group by service, sort service names, round-robin first eligible dialogues in file order until20. All native intent descriptions, native order.',
            'When2Call': 'Apply all mechanical contract filters to every source row, log every rejected source row. First20 distinct remaining source_id in test MCQ file order; rotate cannot_answer/tool_call/request_for_info by unit ordinal; take first matching native variant, else first variant. Native transformations stay grouped.',
            'exclusions': 'All40 semantically audited attempts retained, including underdetermined turns; structurally rejected source rows logged separately; no padding, request rewrites, description expansion or result-based selection.',
        },
        'licenses': {'SGD': 'CC-BY-SA-4.0; source/sgd-LICENSE.txt', 'When2Call': 'CC-BY-4.0 declared by pinned source/when2call-README.md; upstream BFCL lineage retained, not independently relicensed'},
        'limitations': ['Convenience feasibility sample, not representative independent deployment trials.', 'SGD service families come from five preselected source files, not representative corpus sampling.', 'W2C descendants share APIs and source lineage; source_id is a grouping key, not proof of statistical independence.', 'Parameter restrictions and service context are retained only in source_native; applicability conflicts must be flagged, never repaired with invented text.', 'No blind agreement or gate result is claimed by this construction.'],
        'sources': manifest, 'structural_filter_log': structural_log, 'attempts': attempts,
    }
    out = ROOT / 'benchmarks/challenges/applicability-v1-feasibility-source.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    (EVIDENCE / 'blind-packet.json').write_text(json.dumps(packet, indent=2, ensure_ascii=False) + '\n')
    assert len(attempts) == len({r['source_unit'] for r in attempts}) == 40
    print(json.dumps({'attempts': len(attempts), 'structural_exclusions': sum(bool(r['structural_exclusions']) for r in attempts), 'source': str(out), 'blind_packet_sha256': hashlib.sha256((EVIDENCE / 'blind-packet.json').read_bytes()).hexdigest()}))


if __name__ == '__main__':
    build()
