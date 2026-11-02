"""Token accounting only, after independent semantic seal. No encoder forward."""
from importlib.metadata import version
from pathlib import Path
import json

from transformers import AutoTokenizer
from yus.compact_contract import read, sha, write, ROOT
from yus.representation_comparison import ARMS, render, validate_ledger, tokenize_text, qualification, menu_coverage, leaves

OUT = ROOT / 'research/representation-comparison-v1'

def main():
    seal = read(OUT / 'semantic-seal.json')
    for relative, expected in seal['files_sha256'].items():
        if sha(ROOT / relative) != expected:
            raise ValueError('Semantic seal changed: ' + relative)
    ledger_path = ROOT / seal['ledger_path']
    ledger = read(ledger_path)
    packet_path = ROOT / 'research/compact-contract-v1/source-packet.json'
    packet = read(packet_path)
    validate_ledger(ledger, packet, sha(packet_path))
    review = read(ROOT / seal['review_path'])
    if review['ledger_sha256'] != sha(ledger_path):
        raise ValueError('Independent review does not bind ledger')
    revision = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
    snapshot = Path.home() / '.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots' / revision
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    files = {name: sha(snapshot / name) for name in ('tokenizer.json', 'tokenizer_config.json', 'vocab.txt', 'special_tokens_map.json', 'config.json')}
    metadata = {'model': 'sentence-transformers/all-MiniLM-L6-v2', 'revision': revision,
                'tokenizer_class': type(tokenizer).__name__, 'normalizer': json.loads(tokenizer.backend_tokenizer.normalizer.__getstate__()),
                'special_tokens': tokenizer.special_tokens_map, 'tokenizer_files_sha256': files,
                'packages': {k: version(k) for k in ('transformers', 'tokenizers')},
                'add_special_tokens': True, 'truncation': False, 'wrapper': '', 'token_limit': 48,
                'renderer_sha256': sha(ROOT / 'src/yus/representation_comparison.py'),
                'measurement_code_sha256': sha(Path(__file__)), 'encoder_weights_loaded': False,
                'text_decode_roundtrip_required': False,
                'tokenizer_limitation': 'Uncasing/normalization may erase literal distinctions. Text-level semantic review is not proof of encoder comprehension.',
                'unk_token_id': tokenizer.unk_token_id}
    rows = []
    for row in ledger['contracts']:
        rows.append({'id': row['id'], 'source_fingerprint': row['source_fingerprint'],
                     'arms': {arm: tokenize_text(render(row['facts'], arm), tokenizer) for arm in ARMS}})
    for row in rows:
        for arm in ARMS:
            ids = tokenizer(row['arms'][arm]['text'], add_special_tokens=True, truncation=False)['input_ids']
            row['arms'][arm]['unknown_token_count'] = ids.count(tokenizer.unk_token_id)
    qualified = qualification(rows, review)
    # Only after exact ledger and semantic review are sealed: project frozen membership
    # to IDs and reasons. No request, label or trace values are accessed.
    membership_path = ROOT / 'research/compact-contract-v1/occurrences.json'
    raw = read(membership_path)
    membership = {'occurrences': [{k: row[k] for k in ('case_id', 'option_id', 'contract_id')} for row in raw['occurrences']],
                  'unmatched': [{k: row[k] for k in ('case_id', 'option_id', 'reason')} for row in raw['unmatched']],
                  'matched_occurrences': raw['matched_occurrences'], 'total_options': raw['total_options']}
    coverage = {arm: menu_coverage({r['id'] for r in qualified if r['arms'][arm]['qualified']}, membership) for arm in ARMS}
    paired = {'both_qualify': [], 'prose_only': [], 'named_facts_only': [], 'neither_qualifies': []}
    for row in qualified:
        p, n = (row['arms'][arm]['qualified'] for arm in ARMS)
        paired['both_qualify' if p and n else 'prose_only' if p else 'named_facts_only' if n else 'neither_qualifies'].append(row['id'])
    sidecars = []
    for row in ledger['contracts']:
        entries = row['scope_audit'] + [a for f in row['field_audit'] for a in f['subclaims']]
        side = [{k: a[k] for k in ('pointer', 'source_value', 'reason')} for a in entries if a['disposition'] == 'readiness_only']
        text = json.dumps(side, ensure_ascii=False, separators=(',', ':'))
        sidecars.append({'id': row['id'], 'readiness_leaf_count': len(side), 'readiness_account_utf8_bytes': len(text.encode()),
                         'readiness_account_tokens_with_special': len(tokenizer(text, add_special_tokens=True, truncation=False)['input_ids']),
                         'selector_visible_sidecar': False, 'entries': side})
    result = {'status': 'source_only_representation_comparison_not_model_qualification',
              'scope': 'This exact shared-value prose serializer versus minified name/role/value JSON; not all possible structured formats.',
              'denominators': {'contracts': len(packet), 'fields': sum(len(p['contract']['fields']) for p in packet),
                               'source_leaves': sum(len(leaves(p['contract'])) for p in packet),
                               'facts': sum(len(r['facts']) for r in ledger['contracts']),
                               'matched_occurrences': len(membership['occurrences']), 'all_options': membership['total_options'],
                               'all_menus': coverage['prose']['all_menus']},
              'arms': {arm: {'semantic_pass': sum(r['arms'][arm]['semantic'] == 'pass' for r in qualified),
                             'semantic_fail': sum(r['arms'][arm]['semantic'] == 'fail' for r in qualified),
                             'semantic_unresolved': sum(r['arms'][arm]['semantic'] == 'unresolved' for r in qualified),
                             'within48_regardless_of_semantics': sum(not r['arms'][arm]['overflow'] for r in qualified),
                             'overflow_regardless_of_semantics': sum(r['arms'][arm]['overflow'] for r in qualified),
                             'qualified_contracts': sum(r['arms'][arm]['qualified'] for r in qualified),
                             'coverage': coverage[arm]} for arm in ARMS},
              'paired_qualification': paired,
              'bindings': {'semantic_seal_sha256': sha(OUT / 'semantic-seal.json'), 'membership_sha256': sha(membership_path)},
              'model_inference': False, 'model_training': False, 'query_or_label_evaluation': False,
              'runtime_activated': False, 'accuracy_or_speed_estimate': False}
    write(OUT / 'tokenizer-metadata.json', metadata)
    write(OUT / 'membership-projection.json', membership)
    write(OUT / 'rendered-measured.json', {'contracts': rows})
    write(OUT / 'qualification.json', {'contracts': qualified})
    write(OUT / 'readiness-sidecar-account.json', {'note': 'Accounting strings only, not encoder input. Complete native sidecars remain in original frozen artifacts.', 'contracts': sidecars})
    write(OUT / 'comparison.json', result)
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
