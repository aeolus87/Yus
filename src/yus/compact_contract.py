"""Source-only offline contract manifests; fixed rendering and explicit overflow.

This validates structural accounting. Semantic field disposition and entailment
require an independent review; no model execution or runtime activation here.
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/compact-contract-v1'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'))


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def normalize_contract(native):
    if 'parameters' in native:
        schema = native['parameters']
        fields = [{'field_id': 'parameter:' + name, 'name': name, 'schema': value}
                  for name, value in sorted(schema.get('properties', {}).items())]
        meta = {k: v for k, v in schema.items() if k != 'properties'}
        return {'tool_name': native['tool_name'], 'description': native['description'],
                'schema_kind': 'function_parameters', 'scope_metadata': meta, 'fields': fields}
    intent = native['intent_schema']
    required = set(intent['required_slots']); optional = intent['optional_slots']; result = set(intent['result_slots'])
    names = required | set(optional) | result
    slots = {s['name']: s for s in native['service_slots']}
    fields = []
    for name in sorted(names):
        if name not in slots:
            raise ValueError('Selected intent refers to an absent slot')
        roles = [kind for kind, yes in [('required_input', name in required), ('optional_input', name in optional), ('result', name in result)] if yes]
        fields.append({'field_id': 'slot:' + name, 'name': name, 'roles': roles,
                       'schema': slots[name], **({'optional_default': optional[name]} if name in optional else {})})
    return {'tool_name': native['tool_name'], 'description': native['description'], 'schema_kind': 'sgd_intent',
            'scope_metadata': {'intent': intent, 'service': native['service']}, 'fields': fields}


def prepare():
    evidence_path = ROOT / 'research/requirement-pilot-v1/native-evidence.json'
    evidence = read(evidence_path)
    unique = {}; occurrences = []; unmatched = []
    for case in evidence['cases']:
        for option in case['options']:
            matches = option['matching_native_contracts']
            variants = {canonical(normalize_contract(n)): normalize_contract(n) for n in matches}
            if len(variants) != 1:
                unmatched.append({'case_id': case['id'], 'option_id': option['option_id'],
                                  'reason': 'native_contract_missing' if not matches else 'ambiguous_native_contracts', 'matches': len(matches)})
                continue
            native = matches[0]; normalized = next(iter(variants.values()))
            key = hashlib.sha256(canonical(normalized).encode()).hexdigest()
            unique[key] = normalized
            occurrences.append({'case_id': case['id'], 'option_id': option['option_id'], 'fingerprint': key,
                                'native_contract': native, 'all_native_matches': matches})
    packet = []
    names = {}
    for number, key in enumerate(sorted(unique), 1):
        identifier = f'contract-{number:03d}'; names[key] = identifier
        item = unique[key]
        evidence_items = {'operation': item['description'], 'scope': canonical(item['scope_metadata'])}
        evidence_items.update({f['field_id']: canonical(f) for f in item['fields']})
        packet.append({'id': identifier, 'fingerprint': key, 'contract': item, 'evidence': evidence_items})
    for row in occurrences:
        row['contract_id'] = names[row['fingerprint']]
    write(OUT / 'source-packet.json', packet)
    write(OUT / 'occurrences.json', {'native_evidence_sha256': sha(evidence_path), 'occurrences': occurrences,
          'unmatched': unmatched, 'unique_contracts': len(packet),
          'matched_occurrences': len(occurrences), 'total_options': len(occurrences) + len(unmatched),
          'deduplication': 'Exact normalized selected-intent/parameter contract content; equality is not proof of a globally identical API or source independence.'})
    return packet


def index(rows, key):
    if not isinstance(rows, list):
        raise ValueError('Complete list required')
    out = {}
    for row in rows:
        value = row.get(key)
        if not isinstance(value, str) or not value or value in out:
            raise ValueError('Unique string IDs required')
        out[value] = row
    return out


def anchored_claim(claim, evidence):
    if not isinstance(claim.get('text'), str) or not claim['text'].strip():
        raise ValueError('Claim text required')
    refs = claim.get('evidence_refs')
    if not isinstance(refs, list) or not refs or len(set(refs)) != len(refs) or not set(refs) <= set(evidence):
        raise ValueError('Every claim needs known evidence references')
    quotes = claim.get('quotes')
    if not isinstance(quotes, list) or not quotes:
        raise ValueError('Literal evidence quotes required')
    for quote in quotes:
        if not isinstance(quote, str) or not quote.strip() or not any(quote in evidence[ref] for ref in refs):
            raise ValueError('Evidence quote absent from referenced source')


def render(record):
    atoms = sorted(record['routing_atoms'], key=lambda a: a['atom_id'])
    parts = [record['operation']['text']] + [a['text'] for a in atoms]
    return '; '.join(p.strip().rstrip('.;') for p in parts) + '.'


def validate_manifest(manifest, packet, packet_sha256, token_count):
    if manifest.get('packet_sha256') != packet_sha256:
        raise ValueError('Manifest/source binding differs')
    records = index(manifest.get('contracts'), 'id'); source = index(packet, 'id')
    if set(records) != set(source):
        raise ValueError('Every source contract must be accounted for')
    results = []
    for key, item in source.items():
        row = records[key]
        if row.get('source_fingerprint') != item['fingerprint']:
            raise ValueError('Contract source fingerprint differs')
        if row.get('scope_status') not in {'clear', 'unresolved'} or not isinstance(row.get('scope_reason'), str) or not row['scope_reason'].strip():
            raise ValueError('Explicit scope disposition required')
        anchored_claim(row['operation'], item['evidence'])
        atoms = index(row.get('routing_atoms'), 'atom_id')
        for atom in atoms.values():
            anchored_claim(atom, item['evidence'])
        dispositions = index(row.get('field_dispositions'), 'field_id')
        if set(dispositions) != {f['field_id'] for f in item['contract']['fields']}:
            raise ValueError('Every scoped native field needs one disposition')
        unresolved = row['scope_status'] == 'unresolved'
        for field, disp in dispositions.items():
            if disp.get('treatment') not in {'routing', 'readiness_only', 'unresolved'} or not isinstance(disp.get('reason'), str) or not disp['reason'].strip():
                raise ValueError('Field treatment and reason required')
            refs = disp.get('routing_atom_ids')
            if not isinstance(refs, list) or len(set(refs)) != len(refs) or not set(refs) <= set(atoms):
                raise ValueError('Disposition references unknown routing atoms')
            if disp['treatment'] == 'routing' and not refs:
                raise ValueError('Routing field omitted from rendered atoms')
            if disp['treatment'] == 'routing' and not all(field in atoms[ref]['evidence_refs'] for ref in refs):
                raise ValueError('Routing atoms must cite the scoped field')
            unresolved |= disp['treatment'] == 'unresolved'
        text = render(row); count = token_count(text)
        status = 'unresolved' if unresolved else 'overflow' if count > 48 else 'review_pending'
        results.append({'id': key, 'text': text, 'tokens_with_special': count, 'status': status,
                        'truncation': False, 'native_sidecar_preserved': True})
    return results


if __name__ == '__main__':
    prepare()
