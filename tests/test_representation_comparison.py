from copy import deepcopy
import json
import pytest

from yus.representation_comparison import (
    leaves, render, validate_ledger, tokenize_text, qualification, menu_coverage,
)


def fixture():
    contract = {'description': 'Find items', 'fields': [
        {'field_id': 'parameter:size', 'schema': {'type': 'string', 'enum': ['S', 'L']}}]}
    source = {'id': 'c', 'fingerprint': 'fp', 'contract': contract,
              'evidence': {'operation': 'Find items', 'parameter:size': 'size string S L'}}
    fact = {'fact_id': 'f001', 'name': 'item search', 'role': 'operation',
            'value': 'Find items with size S or L', 'source_refs': ['operation', 'parameter:size'],
            'quotes': ['Find items', 'size string S L']}
    audit = [{'pointer': p, 'source_value': v, 'disposition': 'fact',
              'fact_ids': ['f001'], 'reason': 'Preserved input domain'} for p, v in leaves(contract).items()]
    row = {'id': 'c', 'source_fingerprint': 'fp', 'scope_status': 'clear', 'scope_reason': 'Source scoped',
           'facts': [fact], 'field_audit': [{'field_id': 'parameter:size', 'source_pointer': '/fields/0',
               'subclaims': [a for a in audit if a['pointer'].startswith('/fields/')]}],
           'scope_audit': [a for a in audit if not a['pointer'].startswith('/fields/')]}
    return [source], {'packet_sha256': 'p', 'contracts': [row]}


def test_a_missing_nested_enum_member_or_changed_typed_literal_cannot_pass_accounting():
    packet, ledger = fixture()
    validate_ledger(ledger, packet, 'p')
    changed = deepcopy(ledger)
    changed['contracts'][0]['field_audit'][0]['subclaims'].pop()
    with pytest.raises(ValueError, match='Every source leaf'):
        validate_ledger(changed, packet, 'p')
    changed = deepcopy(ledger)
    changed['contracts'][0]['field_audit'][0]['subclaims'][-1]['source_value'] = True
    with pytest.raises(ValueError, match='leaf value'):
        validate_ledger(changed, packet, 'p')


def test_unknown_meaning_cannot_be_deferred_without_visible_fact():
    packet, ledger = fixture()
    entry = ledger['contracts'][0]['field_audit'][0]['subclaims'][-1]
    entry.update(disposition='unresolved', fact_ids=[])
    with pytest.raises(ValueError, match='must be visible'):
        validate_ledger(ledger, packet, 'p')


def test_serialization_reuses_literal_values_and_counts_json_keys_escaping_and_specials():
    _, ledger = fixture()
    facts = ledger['contracts'][0]['facts']
    facts[0]['value'] = 'Find "S" or L; size is an input'
    named = render(facts, 'named_facts')
    assert json.loads(named)[0]['value'] == facts[0]['value']
    assert render(facts, 'prose') == facts[0]['value'] + '.'
    seen = []
    def tokenizer(text, **kwargs):
        seen.append((text, kwargs))
        return {'input_ids': [101] + list(text.encode()) + [102]}
    encoded = tokenize_text(named, tokenizer)
    assert encoded['tokens_with_special'] == len(named.encode()) + 2
    assert len(seen) == 2 and all(t == named and k == {'add_special_tokens': True, 'truncation': False} for t, k in seen)


def test_small_but_semantically_unresolved_and_large_but_complete_both_fail():
    rows = [{'id': 'c', 'arms': {'prose': {'overflow': False}, 'named_facts': {'overflow': True}}}]
    review = {'contracts': [{'id': 'c', 'arms': {'prose': {'status': 'unresolved'}, 'named_facts': {'status': 'pass'}}}]}
    assert not any(a['qualified'] for a in qualification(rows, review)[0]['arms'].values())


def test_unknown_original_member_cannot_disappear_to_make_menu_qualify():
    membership = {'occurrences': [{'case_id': 'm', 'option_id': 'a', 'contract_id': 'c'},
                                  {'case_id': 'n', 'option_id': 'a', 'contract_id': 'c'}],
                  'unmatched': [{'case_id': 'm', 'option_id': 'b', 'reason': 'missing'}],
                  'matched_occurrences': 2, 'total_options': 3}
    result = menu_coverage({'c'}, membership)
    assert result['fully_qualified_menus'] == ['n']
    assert (result['all_options'], result['all_menus'], result['unmatched_options']) == (3, 2, 1)
