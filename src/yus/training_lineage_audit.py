"""Structural replay of corpus_v2's pre-tokenizer graph; no model imports.

Global native records supply identifiers/alias edges only. Semantic texts and
annotations from held partitions are never emitted or used as audit outcomes.
Blind training reviews/packets are deliberately not inputs.
"""
from collections import Counter, defaultdict, deque
import hashlib
import json
from pathlib import Path
import re
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/training-audit-v1'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canon(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def hashed(text):
    return hashlib.sha256(text.encode()).hexdigest()


def encoded(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode()


def save(path, value):
    raw = encoded(value)
    if path.exists() and path.read_bytes() != raw:
        raise ValueError('Refuse overwrite of differing audit output: ' + str(path))
    path.write_bytes(raw)
    return sha(path)


def public_node(node):
    for prefix in ('description:', 'request:'):
        if node.startswith(prefix):
            return prefix + 'sha256:' + hashed(node[len(prefix):])
    return node


class Graph:
    def __init__(self):
        self.parent = {}
        self.adj = defaultdict(set)
        self.edges = []
        self.alias_names = defaultdict(set)

    def find(self, key):
        self.parent.setdefault(key, key)
        if self.parent[key] != key:
            self.parent[key] = self.find(self.parent[key])
        return self.parent[key]

    def add(self, unit, alias, kind, origin):
        a, b = self.find(unit), self.find(alias)
        if a != b:
            self.parent[max(a, b)] = min(a, b)
        self.adj[unit].add(alias)
        self.adj[alias].add(unit)
        self.edges.append({'a': public_node(unit), 'b': public_node(alias),
                           'kind': kind, **origin})


def api_key(name):
    return 'api:' + re.sub(r'[^a-z0-9]', '', name.casefold())


def service_group(service):
    return 'sgd-domain:' + service.rsplit('_', 1)[0].casefold()


def tool(value):
    return json.loads(value) if isinstance(value, str) else value


def replay():
    plan = read(OUT / 'plan.json')
    for path, expected in plan['inputs'].items():
        if sha(ROOT / path) != expected:
            raise ValueError('Frozen audit input changed: ' + path)
    corpus = read(ROOT / 'benchmarks/challenges/applicability-v2-reviewed-corpus.json')
    training = [c for c in corpus['cases'] if c['split'] == 'train']
    if len(training) != 141:
        raise ValueError('Training cohort differs')
    # Nontraining corpus metadata is used only to tag native connector IDs.
    retained_units = {c['provenance']['source_unit'] for c in corpus['cases']}
    del corpus
    construction = read(ROOT / 'research/applicability-v2/construction-final.json')
    selected_train = {c['id']: c for c in construction['selected'] if c['split'] == 'train'}
    packet_units = {r['source_unit'] for r in construction['selected']}
    owner = read(ROOT / 'benchmarks/challenges/applicability-v2-owner-seed.json')
    owner_by_id = {c['id']: c for c in owner['cases']}
    packet_units |= {c['provenance']['source_unit'] for c in owner['cases']}
    manifests = read(ROOT / 'research/applicability-v1/source/manifest.json') + read(ROOT / 'research/applicability-v2/source/manifest.json')
    for item in manifests:
        if sha(ROOT / item['path']) != item['sha256']:
            raise ValueError('Pinned native source changed')
    schemas = {s['service_name']: s for s in read(ROOT / 'research/applicability-v1/source/sgd-schema.json')}
    old_paths = ['benchmarks/challenges/applicability-v1-feasibility-source.json',
                 'research/applicability-v1/selector-v2-archive/applicability-v1-feasibility-source.json']
    old = [r for p in old_paths for r in read(ROOT / p)['attempts']]
    g = Graph()
    units = defaultdict(list)
    requests = []

    def links(unit, tools, origin):
        for t in tools:
            name = t['name']
            key = api_key(name)
            g.alias_names[key].add(name)
            g.add(unit, key, 'normalized_api_name', origin)
            g.add(unit, 'description:' + canon(t['description']), 'exact_normalized_description', origin)
            match = re.match(r'^([A-Za-z]+)_\d+[_\.]', name)
            if match:
                g.add(unit, 'sgd-domain:' + match[1].casefold(), 'api_name_service_prefix', origin)

    path = 'research/applicability-v1/source/when2call-test.jsonl'
    for index, line in enumerate((ROOT / path).read_text().splitlines()):
        r = json.loads(line)
        unit = 'when2call:' + r['source_id']
        original = [tool(t) for t in r.get('orig_tools', r['tools'])]
        offered = [tool(t) for t in r['tools']]
        origin = {'source_file': path, 'record_index': index, 'source_record': r['uuid']}
        links(unit, original, origin)
        requests.append((unit, r['question'], origin))
        units[unit].append({'source': 'When2Call', 'source_revision': '0582f7749df63a96fdc3070932e83e72396ace53',
                            **origin, 'native_request_hash': hashed(canon(r['question'])),
                            'original_menu_names': [t['name'] for t in original],
                            'offered_menu_names': [t['name'] for t in offered],
                            'original_description_hashes': [hashed(canon(t['description'])) for t in original],
                            'offered_description_hashes': [hashed(canon(t['description'])) for t in offered]})
    path = 'research/applicability-v2/source/when2call-train-sft.jsonl'
    for index, line in enumerate((ROOT / path).read_text().splitlines()):
        r = json.loads(line)
        tools = [tool(t) for t in r['tools']]
        unit = 'when2call-sft:' + str(index)
        origin = {'source_file': path, 'record_index': index, 'source_record': str(index)}
        links(unit, tools, origin)
        users = [m for m in r['messages'] if m['role'] == 'user']
        request = users[0]['content'] if len(users) == 1 and isinstance(users[0]['content'], str) else None
        if request is not None:
            requests.append((unit, request, origin))
        units[unit].append({'source': 'When2Call', 'source_revision': '0582f7749df63a96fdc3070932e83e72396ace53',
                            **origin, 'native_request_hash': None if request is None else hashed(canon(request)),
                            'original_menu_names': [t['name'] for t in tools], 'offered_menu_names': [t['name'] for t in tools],
                            'original_description_hashes': [hashed(canon(t['description'])) for t in tools],
                            'offered_description_hashes': [hashed(canon(t['description'])) for t in tools]})
    paths = sorted([*(ROOT / 'research/applicability-v1/source').glob('sgd-dialogues_*.json'),
                    *(ROOT / 'research/applicability-v2/source').glob('sgd-dialogues_*.json')])
    for path in paths:
        rel = str(path.relative_to(ROOT))
        for d in read(path):
            index, turn = next((i, t) for i, t in enumerate(d['turns']) if t['speaker'] == 'USER')
            unit = 'sgd:' + d['dialogue_id']
            frames = turn['frames']
            origin = {'source_file': rel, 'source_record': d['dialogue_id'], 'source_turn_index': index}
            all_tools = []
            services = []
            for frame in frames:
                service = frame['service']
                services.append(service)
                g.add(unit, service_group(service), 'native_first_user_service_domain', origin)
                ts = [{'name': service + '_' + i['name'], 'description': i['description']} for i in schemas[service]['intents']]
                links(unit, ts, origin)
                all_tools.extend(ts)
            # Native annotation equality is used ONLY to replay original graph
            # eligibility for normalized request links. No label is exported.
            eligible = len(frames) == 1 and any(a.get('act') == 'INFORM_INTENT' and frames[0]['state']['active_intent'] in a.get('values', []) for a in frames[0].get('actions', []))
            if eligible:
                requests.append((unit, turn['utterance'], origin))
            units[unit].append({'source': 'SGD', 'source_revision': 'e852981ae34990f4358979625854259302feaa78',
                                **origin, 'native_services': services,
                                'native_request_hash': hashed(canon(turn['utterance'])),
                                'original_menu_names': [t['name'] for t in all_tools], 'offered_menu_names': [t['name'] for t in all_tools],
                                'original_description_hashes': [hashed(canon(t['description'])) for t in all_tools],
                                'offered_description_hashes': [hashed(canon(t['description'])) for t in all_tools]})
    for unit, text, origin in requests:
        g.add(unit, 'request:' + canon(text), 'exact_normalized_request', origin)
    for r in old:
        if r['source'] == 'SGD':
            service = r['source_native']['selected_turn']['frames'][0]['service']
            g.add(r['source_unit'], service_group(service), 'historical_exposure_service_domain', {'source_file': 'historical_feasibility_attempts', 'source_record': r['source_unit']})
    for c in owner['cases']:
        g.add(c['provenance']['source_unit'], 'request:' + canon(c['request']), 'owner_seed_request', {'source_file': 'benchmarks/challenges/applicability-v2-owner-seed.json', 'case_id': c['id']})
    return g, units, training, selected_train, construction, owner_by_id, retained_units, packet_units, manifests, old_paths


def run():
    g, units, training, selected, construction, owner, retained, packet, manifests, old_paths = replay()
    training_units = {c['provenance']['source_unit'] for c in training}
    by_group = defaultdict(list)
    trace = []
    all_match = True
    for c in training:
        p = c['provenance']; unit = p['source_unit']; component = g.find(unit)
        meta = selected.get(c['id'])
        expected = construction['owner_components'][c['id']] if c['id'] in owner else meta['component']
        all_match &= component == expected
        if c['id'] in owner:
            expected_group = 'train:' + hashed(component)[:20]
        else:
            expected_group = meta['lineage_group']
        all_match &= expected_group == p['lineage_group']
        by_group[p['lineage_group']].append(c)
        runtime_descriptions = [hashed(canon(o['text'])) for o in c['options']]
        native = units.get(unit, [])
        native_hashes = {h for r in native for h in r['offered_description_hashes']}
        req_hash = hashed(canon(c['request']))
        trace.append({'case_id': c['id'], 'source': p.get('source'), 'source_unit': unit,
                      'source_revision_reported': p.get('source_revision', 'UNKNOWN'),
                      'lineage_group': p['lineage_group'], 'replayed_component': public_node(component),
                      'expected_component_matches': component == expected,
                      'owner_seed': c['id'] in owner, 'native_records': native,
                      'request_hash': req_hash,
                      'request_exactly_matches_some_native_record': any(r['native_request_hash'] == req_hash for r in native),
                      'request_transform': 'exact normalized native text' if any(r['native_request_hash'] == req_hash for r in native) else 'not an exact normalized native request; transformation semantics UNKNOWN in this structural audit',
                      'runtime_action_hashes': runtime_descriptions,
                      'actions_not_in_own_native_offered_menu': [h for h in runtime_descriptions if h not in native_hashes],
                      'declared_original_actions_match_runtime': None if meta is None else [canon(x) for x in meta['original_actions']] == [canon(o['text']) for o in c['options']],
                      'construction_source_file': None if meta is None else meta['source_file'],
                      'native_provenance_found': bool(native)})
    if not all_match:
        raise ValueError('Mechanical reconstruction disagrees with frozen component/group assignments')

    def tag(node):
        if node in training_units: return 'training_unit'
        if node in retained: return 'retained_nontraining_native_identifier_only'
        if node in packet: return 'attempted_packet_native_identifier_only'
        if node in units: return 'off_packet_native_connector'
        return node.split(':', 1)[0] + '_alias'

    group_records = []
    paths_manifest = []
    for group, cases in sorted(by_group.items(), key=lambda x: (-len(x[1]), x[0])):
        tus = {c['provenance']['source_unit'] for c in cases}
        components = sorted({g.find(u) for u in tus})
        # Connectedness using ONLY this group's training units and their aliases.
        seen = set(); local = []
        for start in sorted(tus):
            if start in seen: continue
            q = [start]; found = set()
            while q:
                n = q.pop()
                if n in seen: continue
                seen.add(n)
                if n in tus: found.add(n)
                for v in g.adj[n]:
                    if (v in tus or v not in units) and v not in seen: q.append(v)
            local.append(sorted(found))
        shared_aliases = []
        for alias in {a for u in tus for a in g.adj[u] if a not in units}:
            neighbors = g.adj[alias]
            ntrain = len(neighbors & tus)
            if ntrain > 1:
                shared_aliases.append({'alias': public_node(alias), 'kind': alias.split(':', 1)[0],
                                       'training_units': ntrain, 'all_native_units': len(neighbors & units.keys()),
                                       'api_original_spellings': sorted(g.alias_names.get(alias, set()))})
        shared_aliases.sort(key=lambda x: (-x['training_units'], x['alias']))
        for comp in components:
            members = sorted(u for u in tus if g.find(u) == comp)
            start = members[0]; parents = {start: None}; q = deque([start])
            while q and not set(members) <= parents.keys():
                n = q.popleft()
                for v in sorted(g.adj[n]):
                    if v not in parents: parents[v] = n; q.append(v)
            for target in members:
                path = []; at = target
                while at is not None: path.append(at); at = parents[at]
                path.reverse()
                paths_manifest.append({'group': group, 'root_training_unit': start, 'target_training_unit': target,
                                       'path': [{'node': public_node(n), 'role': tag(n)} for n in path],
                                       'contains_nontraining_native_connector': any(n in units and n not in training_units for n in path),
                                       'contains_off_packet_native_connector': any(n in units and n not in packet for n in path)})
        source_counts = Counter(c['provenance']['source'] for c in cases)
        services = Counter(s for u in tus for r in units.get(u, []) for s in r.get('native_services', []))
        menu_keys = [hashed(json.dumps(sorted(canon(o['text']) for o in c['options']))) for c in cases]
        group_records.append({'group': group, 'training_cases': len(cases), 'unique_training_source_units': len(tus),
                              'native_component_roots': [public_node(x) for x in components], 'native_components': len(components),
                              'is_bundle': group.startswith('bundle:'), 'direct_training_only_components': local,
                              'requires_nontraining_connectors_to_unify_training_units': len(local) > len(components),
                              'source_counts': dict(source_counts), 'native_sgd_services': dict(services),
                              'unique_runtime_description_hashes': len({hashed(canon(o['text'])) for c in cases for o in c['options']}),
                              'unique_orderless_runtime_menus': len(set(menu_keys)),
                              'runtime_menu_occurrences': dict(Counter(menu_keys)), 'shared_training_aliases': shared_aliases})

    # Full global structural graph, with request/description text hashed.
    edge_path = OUT / 'lineage-edges.jsonl'
    edge_bytes = ''.join(json.dumps(e, sort_keys=True, ensure_ascii=False) + '\n' for e in g.edges).encode()
    if edge_path.exists() and edge_path.read_bytes() != edge_bytes:
        raise ValueError('Refuse overwrite of differing edge manifest')
    edge_path.write_bytes(edge_bytes)
    path_sha = save(OUT / 'lineage-paths.json', paths_manifest)
    trace_sha = save(OUT / 'training-source-trace.json', trace)
    group_sizes = sorted([len(x) for x in by_group.values()], reverse=True)
    report = {'status': 'Exact pre-tokenizer grouping reconstruction passed', 'no_model_or_tokenizer': True,
              'no_blind_review_access': True, 'no_heldout_label_or_error_analysis': True,
              'scope': 'Global native identifiers/alias links only; semantic/text provenance counts restricted to141TRAIN rows. Original grouping and splits unchanged.',
              'training_cases': len(training), 'training_groups': len(by_group), 'group_sizes': group_sizes,
              'all_original_components_and_training_group_ids_match': all_match,
              'source_counts': dict(Counter(c['provenance']['source'] for c in training)),
              'annotation_authority_counts': dict(Counter(c.get('annotation_authority', 'UNSPECIFIED') for c in training)),
              'unique_training_source_units': len(training_units),
              'native_traceability_cases': sum(t['native_provenance_found'] for t in trace),
              'normalized_native_request_match_cases': sum(t['request_exactly_matches_some_native_record'] for t in trace),
              'training_actions_augmented_or_transformed_cases': sum(bool(t['actions_not_in_own_native_offered_menu']) for t in trace),
              'unique_training_descriptions': len({canon(o['text']) for c in training for o in c['options']}),
              'unique_training_orderless_menus': len({tuple(sorted(canon(o['text']) for o in c['options'])) for c in training}),
              'global_graph': {'native_units': len(units), 'nodes': len(g.parent), 'edge_records': len(g.edges),
                               'edge_kind_counts': dict(Counter(e['kind'] for e in g.edges))},
              'groups': group_records,
              'mechanics': ['When2Call test links orig_tools, including removed/unoffered native tools, before row filters.',
                            'When2Call SFT links all tools before single-user eligibility.',
                            'SGD links every first-user frame service and every schema intent before single-frame/INFORM_INTENT request-link eligibility.',
                            'Exact normalized eligible native requests and owner-seed requests add shared alias links.',
                            'Historical SGD exposure adds source-unit/service-domain links.',
                            'All these precede token/shape filtering and split allocation; nonretained native units can remain connectors.',
                            'Bundles can join up to four otherwise distinct preexisting components for menu construction; bundle is allocation, not a new native alias edge.'],
              'interpretation': '68and48are connected-component/allocation bookkeeping sizes, not counts of capabilities, independent sources, semantic scenarios or human authors. Shared generic API identifiers, exact descriptions, domain aliases and transitive/native paths must be inspected separately. Provenance concentration is real but does not alone establish semantic coverage or causally explain model failure.',
              'unknowns': ['Native public-data authorship and independence beyond pinned source metadata are not certified.',
                           'A request differing from native text has UNKNOWN transformation semantics here, not an inferred paraphrase/repair label.',
                           'Native API aliases may be generic; identity normalization does not prove equivalent executable capabilities.',
                           'No label-validity, policy-ambiguity or coverage verdict is made by this structural audit.'],
              'bindings': {'plan_sha256': sha(OUT / 'plan.json'), 'code_sha256': sha(Path(__file__)),
                           'corpus_v2_code_sha256': sha(ROOT / 'src/yus/corpus_v2.py'),
                           'source_manifests': manifests,
                           'historical_attempt_files': {p: sha(ROOT / p) for p in old_paths},
                           'edge_manifest_sha256': sha(edge_path), 'paths_sha256': path_sha, 'training_trace_sha256': trace_sha}}
    save(OUT / 'lineage-audit.json', report)
    print(json.dumps({'status': report['status'], 'group_sizes': group_sizes,
                      'groups': [{'id': r['group'], 'native_roots': r['native_component_roots'],
                                  'training_only_components': len(r['direct_training_only_components']),
                                  'sources': r['source_counts'], 'shared_aliases': r['shared_training_aliases'][:4]} for r in group_records]}))


if __name__ == '__main__':
    run()
