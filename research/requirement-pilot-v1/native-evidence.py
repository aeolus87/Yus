"""After review sealing, extract selected TRAIN tool contracts, never labels/scores."""
from collections import defaultdict
import json
from pathlib import Path
from yus.requirement_pilot import ROOT, OUT, read, sha, write


def canonical(text):
    return ' '.join(text.casefold().split())


def tool(value):
    return json.loads(value) if isinstance(value, str) else value


def run():
    seal = read(OUT / 'reviews-seal.json')
    for path, expected in seal['reviews'].items():
        if sha(OUT / path) != expected:
            raise ValueError('Sealed visible review changed')
    plan = read(OUT / 'plan.json')
    if any(sha(ROOT / p) != h for p, h in plan['bindings'].items()):
        raise ValueError('Frozen pilot input changed')
    mapping = read(OUT / 'join-map.json')
    selected = {m['training_id'] for m in mapping}
    training = {c['id']: c for c in read(ROOT / 'benchmarks/challenges/applicability-v2-reviewed-corpus.json')['cases'] if c['split'] == 'train' and c['id'] in selected}
    if set(training) != selected:
        raise ValueError('Every selected native case must remain TRAIN')
    traces = {r['case_id']: r for r in read(ROOT / 'research/training-audit-v1/training-source-trace.json') if r['case_id'] in selected}
    manifests = read(ROOT / 'research/applicability-v1/source/manifest.json') + read(ROOT / 'research/applicability-v2/source/manifest.json')
    pinned = {r['path']: r['sha256'] for r in manifests}
    source_bindings = {}
    paths = {r['source_file'] for t in traces.values() for r in t['native_records']}
    schema_path = 'research/applicability-v1/source/sgd-schema.json'
    for path in paths | {schema_path}:
        if path not in pinned or sha(ROOT / path) != pinned[path]:
            raise ValueError('Pinned native source differs')
        source_bindings[path] = pinned[path]
    schemas = {r['service_name']: r for r in read(ROOT / schema_path)}
    contracts = defaultdict(list)
    for path in sorted(paths):
        records = [(key, r) for key, t in traces.items() for r in t['native_records'] if r['source_file'] == path]
        if path.endswith('.jsonl'):
            by_sft = defaultdict(list); by_id = defaultdict(list)
            for key, record in records:
                unit = training[key]['provenance']['source_unit']
                if unit.startswith('when2call-sft:'):
                    by_sft[int(unit.split(':', 1)[1])].append((key, record))
                else:
                    by_id[unit.removeprefix('when2call:')].append((key, record))
            with (ROOT / path).open() as stream:
                for index, line in enumerate(stream):
                    if not by_id and index not in by_sft:
                        continue
                    native = json.loads(line)
                    matched = by_sft.get(index, []) + by_id.get(native.get('source_id'), [])
                    if not matched:
                        continue
                    # Never expose native answer, target tool, or assistant messages.
                    tools = [tool(t) for t in native.get('tools', []) + native.get('orig_tools', [])]
                    for key, record in matched:
                        seen = set()
                        for t in tools:
                            fingerprint = json.dumps(t, sort_keys=True)
                            if fingerprint not in seen:
                                contracts[key].append({'source_file': path, 'source_record': record['source_record'],
                                    'tool_name': t.get('name'), 'description': t.get('description', ''),
                                    'parameters': t.get('parameters', {}), 'native_contract_only': True})
                                seen.add(fingerprint)
        else:
            dialogues = {r['dialogue_id']: r for r in read(ROOT / path)}
            for key, record in records:
                dialogue = dialogues[record['source_record']]
                turn = dialogue['turns'][record['source_turn_index']]
                for frame in turn['frames']:
                    schema = schemas[frame['service']]
                    for intent in schema['intents']:
                        contracts[key].append({'source_file': path, 'source_record': record['source_record'],
                            'schema_source_file': schema_path, 'service': schema['service_name'],
                            'tool_name': schema['service_name'] + '_' + intent['name'],
                            'description': intent['description'], 'intent_schema': intent,
                            'service_slots': schema.get('slots', []), 'native_contract_only': True})
    rows = []
    for m in mapping:
        c = training[m['training_id']]
        runtime = {o['id']: o['text'] for o in c['options']}
        options = []
        for pilot_option, original_option in m['option_id_map'].items():
            matches = [t for t in contracts[c['id']] if canonical(t['description']) == canonical(runtime[original_option])]
            options.append({'option_id': pilot_option, 'runtime_description': runtime[original_option],
                'matching_native_contracts': matches,
                'native_match_found': bool(matches),
                'limit': 'Exact description match in selected unit, not proof of execution or unique real API identity. No match means unknown provenance here, not no capability.'})
        rows.append({'id': m['pilot_id'], 'training_id': c['id'], 'source_unit': c['provenance']['source_unit'], 'options': options})
    result = {'scope': 'Selected TRAIN native contracts only, extracted after both visible reviews were sealed. Native evidence is NOT supplied to the runtime model or used as gold labels.',
              'reviews_seal_sha256': sha(OUT / 'reviews-seal.json'), 'source_bindings': source_bindings,
              'extractor_sha256': sha(Path(__file__)), 'cases': rows,
              'case_count': len(rows), 'matched_options': sum(o['native_match_found'] for r in rows for o in r['options']),
              'total_options': sum(len(r['options']) for r in rows),
              'no_model_or_api_execution': True, 'existing_labels_modified': False}
    write(OUT / 'native-evidence.json', result)
    print({k: result[k] for k in ('case_count', 'matched_options', 'total_options')})


if __name__ == '__main__':
    run()
