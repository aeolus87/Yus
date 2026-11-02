"""Approved source-text token audit only. Never loads an encoder or queries."""
import hashlib
import importlib.metadata
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
REVISION = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
SNAPSHOT = Path.home() / '.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots' / REVISION


def read(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(value): return hashlib.sha256(value.encode()).hexdigest()


def run():
    manifest_path = OUT / 'token-input-manifest.json'; manifest = read(manifest_path)
    approval = read(OUT / 'token-execution-review.json')
    if (approval['status'] != 'approved_tokenizer_only_source_audit' or
            approval['script_sha256'] != sha(Path(__file__)) or approval['manifest_sha256'] != sha(manifest_path)):
        raise ValueError('Exact independent token audit approval required')
    for name, expected in manifest['files_sha256'].items():
        if sha(ROOT / name) != expected: raise ValueError('Frozen input changed: ' + name)
    for name, expected in manifest['tokenizer_files_sha256'].items():
        if sha(SNAPSHOT / name) != expected: raise ValueError('Pinned tokenizer changed: ' + name)
    if {k: importlib.metadata.version(k) for k in manifest['packages']} != manifest['packages']:
        raise ValueError('Tokenizer package versions changed')
    if read(SNAPSHOT / 'sentence_bert_config.json')['max_seq_length'] != 256:
        raise ValueError('Pinned native wrapper limit changed')
    ledger = read(OUT / 'source-ledger-02.json'); review = read(OUT / 'final-source-review.json')
    if review['candidate_sha256'] != sha(OUT / 'source-ledger-02.json'):
        raise ValueError('Source review binding differs')
    statuses = {r['id']: r for r in review['options']}
    options = {r['id']: r for r in ledger['options']}
    if len(options) != 24 or len(statuses) != 24 or set(options) != set(statuses) or len(ledger['menus']) != 12:
        raise ValueError('All24 options and12menus required')
    for source in ledger['sources'].values():
        if sha(ROOT / source['path']) != source['sha256']: raise ValueError('Source bytes changed')
    # Import only after immutable source and exact review checks. No encoder constructed.
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(SNAPSHOT, local_files_only=True)
    rows = []
    for identifier, option in options.items():
        text = option['prose']
        if digest(text) != option['prose_sha256'] or digest(text) != statuses[identifier]['prose_sha256']:
            raise ValueError('Prose bytes changed')
        ids = tokenizer(text, add_special_tokens=True, truncation=False)['input_ids']
        again = tokenizer(text, add_special_tokens=True, truncation=False)['input_ids']
        if ids != again: raise ValueError('Tokenizer replay differs')
        reasons = []
        if statuses[identifier]['status'] != 'pass': reasons.append('semantic_' + statuses[identifier]['status'])
        if len(text) > 2048: reasons.append('character_overflow')
        if len(ids) > 256: reasons.append('token_overflow_256')
        rows.append({'id': identifier, 'family': option['family'], 'prose_sha256': digest(text),
                     'tokens_with_special': len(ids), 'token_ids_sha256': digest(json.dumps(ids, separators=(',', ':'))),
                     'characters': len(text), 'unknown_tokens': ids.count(tokenizer.unk_token_id),
                     'semantic': statuses[identifier]['status'], 'fits48': len(ids) <= 48,
                     'eligible256': not reasons, 'exclusion_reasons': reasons,
                     'unknown_boundaries_retained': option['unknowns']})
    by = {r['id']: r for r in rows}; menus = []; members = []
    for menu in ledger['menus']:
        members.extend(menu['option_ids'])
        if len(menu['option_ids']) != 2 or len(set(menu['option_ids'])) != 2 or any(k not in by for k in menu['option_ids']):
            raise ValueError('Original complete2-option menu changed')
        eligible = all(by[k]['eligible256'] for k in menu['option_ids'])
        cohort = ('short' if all(by[k]['fits48'] for k in menu['option_ids']) else 'long_only') if eligible else 'unavailable'
        menus.append({k: menu[k] for k in ['id', 'family', 'split', 'option_ids']} |
                     {'eligible': eligible, 'cohort': cohort,
                      'exclusions': [{'id': k, 'reasons': by[k]['exclusion_reasons']} for k in menu['option_ids'] if not by[k]['eligible256']]})
    if len(set(m['id'] for m in menus)) != 12 or sorted(members) != sorted(options):
        raise ValueError('Every original option must occur exactly once in12 original menus')
    expected = {'python': 'calibration', 'go': 'calibration', 'node': 'development', 'ruby': 'development', 'rust': 'heldout', 'dotnet': 'heldout'}
    if any(m['split'] != expected[m['family']] for m in menus) or set(m['family'] for m in menus) != set(expected):
        raise ValueError('Family reservations changed')
    cohorts = {c: [m for m in menus if m['cohort'] == c] for c in ['short', 'long_only', 'unavailable']}
    checks = {'at_least4_long_menus': len(cohorts['long_only']) >= 4,
              'at_least2_short_menus': len(cohorts['short']) >= 2,
              'at_least2_long_families': len({m['family'] for m in cohorts['long_only']}) >= 2,
              'at_least2_short_families': len({m['family'] for m in cohorts['short']}) >= 2,
              'development_has_long': any(m['split'] == 'development' for m in cohorts['long_only']),
              'heldout_has_long': any(m['split'] == 'heldout' for m in cohorts['long_only']),
              'calibration_has_eligible': any(m['split'] == 'calibration' and m['eligible'] for m in menus)}
    result = {'status': 'source_input_feasible_targets_not_yet_approved' if all(checks.values()) else 'source_input_feasibility_failed_no_targets_or_model',
              'denominators': {'families': 6, 'options': 24, 'menus': 12}, 'options': rows, 'menus': menus,
              'counts': {c: {'menus': len(v), 'families': len({m['family'] for m in v})} for c, v in cohorts.items()},
              'partition_cohort_counts': {s: {c: sum(m['split'] == s for m in v) for c, v in cohorts.items()} for s in ['calibration', 'development', 'heldout']},
              'checks': checks, 'feasibility_failed_reasons': [k for k, v in checks.items() if not v],
              'future_queries_per_eligible_menu': 8, 'future_supported_per_eligible_menu': 4, 'future_known_none_per_eligible_menu': 4,
              'future_query_target_independence_required': True,
              'metadata': {'revision': REVISION, 'tokenizer_class': type(tokenizer).__name__,
                  'normalizer': json.loads(tokenizer.backend_tokenizer.normalizer.__getstate__()),
                  'packages': {k: importlib.metadata.version(k) for k in ['transformers', 'tokenizers']},
                  'add_special_tokens': True, 'truncation': False, 'wrapper': '', 'character_limit': 2048, 'option_limit': 256},
              'bindings': {'script_sha256': sha(Path(__file__)), 'manifest_sha256': sha(manifest_path),
                           'execution_review_sha256': sha(OUT / 'token-execution-review.json')},
              'model_loaded': False, 'inference': False, 'queries_or_labels_read': False, 'runtime_changed': False,
              'claim_limit': 'Source and input-budget qualification only. No accuracy, refusal, speed or generalization result. Failed feasibility cannot trigger source rewriting, padding, replacement or query authoring under this protocol.'}
    with (OUT / 'token-audit.json').open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({k: result[k] for k in ['status', 'counts', 'partition_cohort_counts', 'checks']}, indent=2))


if __name__ == '__main__': run()
