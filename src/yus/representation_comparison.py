"""Source-only, packaging-only comparison. Never loads encoder weights or queries."""
import hashlib
import json

from .compact_contract import anchored_claim, index

ROLES = {'operation', 'input', 'output', 'restriction', 'condition', 'scope'}
ARMS = ('prose', 'named_facts')


def digest(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def render(facts, arm):
    """Reuse exact values; no arm-specific paraphrase, trimming or shortening."""
    if arm == 'prose':
        return '; '.join(f['value'] for f in facts) + '.'
    if arm == 'named_facts':
        return json.dumps([{k: f[k] for k in ('name', 'role', 'value')} for f in facts],
                          ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    raise ValueError('Unknown representation arm')


def leaves(value, prefix=''):
    """All normalized source leaves, including empty containers, as JSON pointers."""
    if isinstance(value, dict) and value:
        return {p: v for k, child in value.items() for p, v in
                leaves(child, prefix + '/' + str(k).replace('~', '~0').replace('/', '~1')).items()}
    if isinstance(value, list) and value:
        return {p: v for i, child in enumerate(value) for p, v in leaves(child, prefix + '/' + str(i)).items()}
    return {prefix: value}


def validate_ledger(ledger, packet, packet_sha256):
    """Mechanical completeness only. Independent semantic audit is still required."""
    if ledger.get('packet_sha256') != packet_sha256:
        raise ValueError('Source packet binding differs')
    rows = index(ledger.get('contracts'), 'id'); sources = index(packet, 'id')
    if set(rows) != set(sources):
        raise ValueError('All source contracts required')
    for identifier, source in sources.items():
        row = rows[identifier]
        if row.get('source_fingerprint') != source['fingerprint']:
            raise ValueError('Source fingerprint differs')
        if row.get('scope_status') not in {'clear', 'unresolved'} or not row.get('scope_reason'):
            raise ValueError('Explicit scope status required')
        facts = row.get('facts'); by_fact = index(facts, 'fact_id')
        if not facts or [f['fact_id'] for f in facts] != [f'f{i:03d}' for i in range(1, len(facts) + 1)]:
            raise ValueError('Fixed sequential fact ordering required')
        if facts[0]['role'] != 'operation':
            raise ValueError('Operation must be first')
        for fact in facts:
            if fact.get('role') not in ROLES or not isinstance(fact.get('name'), str) or not fact['name'].strip():
                raise ValueError('Readable name and fixed role required')
            value = fact.get('value')
            if not isinstance(value, str) or not value.strip() or value != value.strip():
                raise ValueError('Self-contained exact value required')
            anchored_claim({'text': value, 'evidence_refs': fact.get('source_refs'),
                            'quotes': fact.get('quotes')}, source['evidence'])
        fields = index(row.get('field_audit'), 'field_id')
        if set(fields) != {f['field_id'] for f in source['contract']['fields']}:
            raise ValueError('Every field requires audit')
        entries = list(row.get('scope_audit', []))
        for field in fields.values():
            entries.extend(field['subclaims'])
        by_pointer = index(entries, 'pointer')
        native_leaves = leaves(source['contract'])
        if set(by_pointer) != set(native_leaves):
            raise ValueError('Every source leaf requires exactly one disposition')
        for pointer, entry in by_pointer.items():
            if entry.get('source_value') != native_leaves[pointer] or type(entry.get('source_value')) is not type(native_leaves[pointer]):
                raise ValueError('Source leaf value differs')
            if entry.get('disposition') not in {'fact', 'readiness_only', 'unresolved'} or not entry.get('reason'):
                raise ValueError('Specific source disposition required')
            refs = entry.get('fact_ids')
            if not isinstance(refs, list) or len(set(refs)) != len(refs) or not set(refs) <= set(by_fact):
                raise ValueError('Unknown or duplicate fact reference')
            if entry['disposition'] in {'fact', 'unresolved'} and not refs:
                raise ValueError('Material/unknown meaning must be visible')
        for n, source_field in enumerate(source['contract']['fields']):
            audit = fields[source_field['field_id']]
            prefix = f'/fields/{n}'
            if audit.get('source_pointer') != prefix or any(not e['pointer'].startswith(prefix + '/') for e in audit['subclaims']):
                raise ValueError('Field audit pointer scope differs')
    return rows


def tokenize_text(text, tokenizer):
    first = tokenizer(text, add_special_tokens=True, truncation=False)['input_ids']
    second = tokenizer(text, add_special_tokens=True, truncation=False)['input_ids']
    if first != second:
        raise ValueError('Tokenization is not reproducible')
    return {'text': text, 'serialized_sha256': digest(text),
            'tokens_with_special': len(first), 'token_ids_sha256': digest(json.dumps(first, separators=(',', ':'))),
            'overflow': len(first) > 48, 'truncation': False}


def qualification(rows, review):
    """Join exact per-arm reviews; missing/unresolved semantics never qualify."""
    reviewed = index(review['contracts'], 'id')
    if set(reviewed) != {r['id'] for r in rows}:
        raise ValueError('Review coverage differs')
    result = []
    for row in rows:
        arms = {}
        for arm in ARMS:
            semantic = reviewed[row['id']]['arms'][arm]['status']
            if semantic not in {'pass', 'fail', 'unresolved'}:
                raise ValueError('Explicit arm semantic review required')
            arms[arm] = {**row['arms'][arm], 'semantic': semantic,
                         'qualified': semantic == 'pass' and not row['arms'][arm]['overflow']}
        result.append({'id': row['id'], 'arms': arms})
    return result


def menu_coverage(qualified_ids, membership):
    """Only full original menus qualify; missing native matches remain members."""
    matched = membership['occurrences']; unmatched = membership['unmatched']
    pairs = [(r['case_id'], r['option_id']) for r in matched + unmatched]
    if len(set(pairs)) != len(pairs):
        raise ValueError('Duplicate menu member')
    if len(matched) != membership['matched_occurrences'] or len(pairs) != membership['total_options']:
        raise ValueError('Membership denominators differ')
    menus = {}
    for r in matched:
        menus.setdefault(r['case_id'], []).append(r['contract_id'] in qualified_ids)
    for r in unmatched:
        menus.setdefault(r['case_id'], []).append(False)
    return {'matched_occurrences': len(matched), 'all_options': len(pairs), 'all_menus': len(menus),
            'qualified_occurrences': sum(r['contract_id'] in qualified_ids for r in matched),
            'unmatched_options': len(unmatched),
            'fully_qualified_menus': sorted(k for k, v in menus.items() if all(v))}
