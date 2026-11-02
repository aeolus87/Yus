"""Read sealed counts only. No model, tokenizer, request or target dependency."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
BUDGETS = (48, 128, 256)
CHAR_LIMIT = 2048


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def index(rows):
    result = {row['id']: row for row in rows}
    if len(result) != len(rows):
        raise ValueError('Duplicate contract ID')
    return result


def run():
    manifest_path = OUT / 'input-manifest.json'
    manifest = read(manifest_path)
    approval = read(OUT / 'execution-review.json')
    if (approval['status'] != 'approved_saved_count_audit_only' or
            approval['script_sha256'] != sha(Path(__file__)) or
            approval['manifest_sha256'] != sha(manifest_path)):
        raise ValueError('Exact independent execution approval missing or changed')
    for path, expected in manifest['input_files_sha256'].items():
        if sha(ROOT / path) != expected:
            raise ValueError('Input changed: ' + path)
    source = ROOT / 'research/representation-comparison-v1'
    # All old byte bindings are verified without executing either old program.
    for filename, field in [('semantic-seal.json', 'files_sha256'),
                            ('measurement-verification.json', 'bindings')]:
        for path, expected in read(source / filename)[field].items():
            if sha(ROOT / path) != expected:
                raise ValueError('Prior frozen binding changed: ' + path)
    measured = index(read(source / 'rendered-measured.json')['contracts'])
    qualification = index(read(source / 'qualification.json')['contracts'])
    packet = index(read(ROOT / 'research/compact-contract-v1/source-packet.json'))
    if len(packet) != 58 or set(measured) != set(qualification) or set(measured) != set(packet):
        raise ValueError('All original58 contracts required')
    membership = read(source / 'membership-projection.json')
    matched = membership['occurrences']; unmatched = membership['unmatched']
    pairs = [(r['case_id'], r['option_id']) for r in matched + unmatched]
    if (len(matched) != 81 or len(unmatched) != 29 or len(pairs) != 110 or
            len(set(pairs)) != 110 or not all(r['contract_id'] in measured for r in matched)):
        raise ValueError('Original member accounting differs')
    if len({r['case_id'] for r in matched + unmatched}) != 36:
        raise ValueError('Original menu denominator differs')
    contracts = []
    for identifier, record in measured.items():
        if record['source_fingerprint'] != packet[identifier]['fingerprint']:
            raise ValueError('Source fingerprint differs')
        arm = record['arms']['prose']; reviewed = qualification[identifier]['arms']['prose']
        if any(arm[k] != reviewed[k] for k in ('text', 'serialized_sha256', 'tokens_with_special', 'token_ids_sha256')):
            raise ValueError('Saved rendering/count records differ')
        text = arm['text']; count = arm['tokens_with_special']
        if (hashlib.sha256(text.encode()).hexdigest() != arm['serialized_sha256'] or
                type(count) is not int or count < 2 or reviewed['semantic'] not in {'pass', 'fail', 'unresolved'}):
            raise ValueError('Saved text/count/semantic record invalid')
        scenarios = {}
        for budget in BUDGETS:
            reasons = []
            if reviewed['semantic'] != 'pass': reasons.append('semantic_' + reviewed['semantic'])
            if count > budget: reasons.append('token_overflow')
            if len(text) > CHAR_LIMIT: reasons.append('character_overflow')
            scenarios[str(budget)] = {'token_fit': count <= budget, 'character_fit': len(text) <= CHAR_LIMIT,
                                      'eligible': not reasons, 'exclusion_reasons': reasons}
        contracts.append({'id': identifier, 'source_fingerprint': record['source_fingerprint'],
                          'saved_tokens_with_special': count, 'saved_token_ids_sha256': arm['token_ids_sha256'],
                          'serialized_sha256': arm['serialized_sha256'], 'characters_python_len': len(text),
                          'utf8_bytes': len(text.encode()), 'inherited_semantic_status': reviewed['semantic'],
                          'budgets': scenarios})
    by_id = index(contracts)
    if {r['id'] for r in contracts if r['inherited_semantic_status'] != 'pass'} != {'contract-049', 'contract-058'}:
        raise ValueError('Historical semantic exclusions changed')
    results = {}; previous_contracts = set(); previous_menus = set()
    for budget in BUDGETS:
        key = str(budget)
        eligible = {r['id'] for r in contracts if r['budgets'][key]['eligible']}
        menus = {}
        for row in matched:
            state = by_id[row['contract_id']]['budgets'][key]
            menus.setdefault(row['case_id'], []).append({**row, 'eligible': state['eligible'], 'exclusion_reasons': state['exclusion_reasons']})
        for row in unmatched:
            menus.setdefault(row['case_id'], []).append({**row, 'eligible': False,
                'exclusion_reasons': ['native_' + row['reason']]})
        complete = {m for m, members in menus.items() if all(r['eligible'] for r in members)}
        if not previous_contracts <= eligible or not previous_menus <= complete:
            raise ValueError('Eligibility must be monotone with unchanged text/semantics/characters')
        reason_names = sorted({v for r in contracts for v in r['budgets'][key]['exclusion_reasons']})
        results[key] = {
            'token_fit_regardless_of_semantics': sum(r['budgets'][key]['token_fit'] for r in contracts),
            'character_fit_regardless_of_semantics': sum(r['budgets'][key]['character_fit'] for r in contracts),
            'joint_token_character_fit_regardless_of_semantics': sum(r['budgets'][key]['token_fit'] and r['budgets'][key]['character_fit'] for r in contracts),
            'qualified_contracts': len(eligible), 'qualified_contract_ids': sorted(eligible),
            'qualified_matched_occurrences': sum(r['contract_id'] in eligible for r in matched),
            'complete_menus': len(complete), 'complete_menu_ids': sorted(complete),
            'exclusion_reason_counts_overlapping': {reason: sum(reason in r['budgets'][key]['exclusion_reasons'] for r in contracts) for reason in reason_names},
            'new_contracts_vs_previous_budget': sorted(eligible - previous_contracts) if budget != 48 else [],
            'new_menus_vs_previous_budget': sorted(complete - previous_menus) if budget != 48 else [],
            'menus': [{'id': m, 'eligible': m in complete, 'members': sorted(members, key=lambda r: r['option_id'])} for m, members in sorted(menus.items())]}
        previous_contracts, previous_menus = eligible, complete
    old = read(source / 'comparison.json')['arms']['prose']
    if (results['48']['qualified_contracts'] != old['qualified_contracts'] or
            results['48']['complete_menu_ids'] != old['coverage']['fully_qualified_menus'] or
            results['48']['qualified_matched_occurrences'] != old['coverage']['qualified_occurrences']):
        raise ValueError('48-policy accounting does not reproduce sealed historical baseline')
    result = {'status': 'saved_count_input_availability_audit_only',
              'denominators': {'contracts': 58, 'fields': sum(len(p['contract']['fields']) for p in packet.values()),
                               'semantic_pass': 56, 'semantic_fail': 1, 'semantic_unresolved': 1,
                               'matched_occurrences': 81, 'all_options': 110, 'unmatched_options': 29, 'all_menus': 36},
              'candidate': 'future whole-prose-256-v1; not active', 'character_limit_unchanged': CHAR_LIMIT,
              'budgets': results, 'contracts': contracts,
              'bindings': {'manifest_sha256': sha(manifest_path), 'script_sha256': sha(Path(__file__)),
                           'execution_review_sha256': sha(OUT / 'execution-review.json')},
              'no_new_tokenization': True, 'no_model_weights_loaded': True, 'no_inference': True,
              'no_training': True, 'no_queries_or_targets_read': True, 'no_runtime_or_profile_change': True,
              'interpretation': 'Larger acceptance limits admit more unchanged full inputs. Availability is not accuracy, abstention quality, encoder comprehension, latency or deployment qualification. 48-policy rejection is input unsupported, not a model prediction error.'}
    with (OUT / 'saved-count-audit.json').open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False);stream.write('\n')
    print(json.dumps({key: {k: v for k, v in item.items() if k not in ('menus', 'qualified_contract_ids', 'complete_menu_ids', 'new_contracts_vs_previous_budget', 'new_menus_vs_previous_budget')} for key, item in results.items()}, indent=2))


if __name__ == '__main__':
    run()
