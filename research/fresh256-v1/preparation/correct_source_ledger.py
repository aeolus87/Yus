"""Apply the sole source-only factual correction requested in semantic-review-01.
No tokenizer, model, query, runtime code, source swaps, or length measurement.
"""
import copy
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parents[1]
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def anchor(source_key, start, end):
    source = original['sources'][source_key]
    path = ROOT / source['path']
    lines = path.read_text().splitlines()
    return {'source_key': source_key, 'path': source['path'], 'sha256': digest(path),
            'start_line': start, 'end_line': end, 'quote': '\n'.join(lines[start-1:end])}
original_path = BASE / 'source-ledger-01.json'
original = json.loads(original_path.read_text())
assert digest(original_path) == 'a1e042c86210f1d1cea19a9062132269110f1ff3fdba2d12f53e949e38e4eda4'
review = json.loads((BASE / 'semantic-review-01.json').read_text())
assert review['candidate_sha256'] == digest(original_path)
assert original['correction_budget']['used'] == 0
corrected = copy.deepcopy(original)
by_id = {item['id']: item for item in corrected['options']}
changes = []
def revise(option_id, fact_number, text, refs, rationale):
    option = by_id[option_id]
    fact = option['facts'][fact_number-1]
    before = fact['text']
    fact['text'] = text
    claims = {c['id']: c for c in option['source_claims']}
    assert len(fact['source_claim_ids']) == 1
    claim = claims[fact['source_claim_ids'][0]]
    added = [anchor(*ref) for ref in refs]
    claim['anchors'].extend(added)
    changes.append({'option_id': option_id, 'fact_id': fact['id'],
                    'source_claim_id': claim['id'], 'before': before, 'after': text,
                    'added_anchors': added, 'reason': rationale})
for option_id in ['node-resolve4', 'node-resolve6']:
    old = by_id[option_id]['facts'][0]['text']
    revise(option_id, 1,
        old + ' DNS servers’ IP addresses and ports are configurable through dns.setServers using RFC 5952 formatted addresses; omitted port means 53. If the first configured server returns NOTFOUND, subsequent servers are not tried; fallback servers are used only after earlier timeout or another error.',
        [('node', 941, 945), ('node', 961, 970)],
        'Independent review requests material configured-server/port and NOTFOUND-versus-other-error fallback boundary; this is resolution environment, not an additional callable argument.')
old = by_id['node-lookup']['facts'][4]['text']
revise('node-lookup', 5,
    old + ' The setting from dns.setDefaultResultOrder takes precedence over --dns-result-order; calling it from the main thread does not change worker threads’ default DNS orders.',
    [('node', 900, 912)],
    'Independent review requests global result-order precedence and worker-thread scope.')
old = by_id['node-lookup']['facts'][7]['text']
revise('node-lookup', 8,
    old + ' dns.setServers does not affect this lookup operation.',
    [('node', 961, 963)],
    'Independent review requests explicit separation from DNS-server configuration affecting resolve operations.')
old = by_id['go-Parse']['facts'][0]['text']
revise('go-Parse', 1,
    old + ' Empty input is accepted as an empty URL, and the literal * is accepted with Path set to *.',
    [('go', 399, 412), ('go', 432, 509)],
    'Independent review requests the material empty-input and literal-star accepted-domain cases, already contrasted by request-URI behavior.')
revise('ruby-bsearch', 3,
    'In find-minimum mode the block returns true or false with all false results before all true results; the operation returns the first array element for which the block returns true.',
    [('ruby', 3605, 3627)],
    'Independent review requests unambiguous element return, replacing position-result wording that might mean a boolean block result.')
revise('ruby-bsearch_index', 3,
    'In find-minimum mode the block returns true or false with all false results before all true results; the operation returns the integer index of the first array element for which the block returns true.',
    [('ruby', 3629, 3637), ('ruby', 3643, 3686)],
    'Independent review requests unambiguous integer-index return, replacing position-result wording that might mean a boolean block result.')
changed_ids = sorted({c['option_id'] for c in changes})
assert len(changed_ids) == 6
assert changed_ids == sorted(o['option_id'] for o in review['operations'] if o['readiness'] == 'requires_single_factual_correction')
for option in corrected['options']:
    option['prose'] = ' '.join(f['text'] for f in option['facts'])
    option['prose_sha256'] = hashlib.sha256(option['prose'].encode()).hexdigest()
assert corrected['counts'] == original['counts']
assert corrected['menus'] == original['menus']
assert corrected['sources'] == original['sources']
for before, after in zip(original['options'], corrected['options']):
    assert before['id'] == after['id']
    assert before['unknowns'] == after['unknowns']
    if before['id'] not in changed_ids:
        assert before == after
corrected['status'] = 'sole_factual_correction_completed_pending_independent_reaudit_no_tokenization'
corrected['correction_budget']['used'] = 1
corrected['correction_budget']['remaining'] = 0
corrected['predecessor'] = {'path': 'research/fresh256-v1/source-ledger-01.json', 'sha256': digest(original_path)}
corrected['correction_review'] = {'path': 'research/fresh256-v1/semantic-review-01.json', 'sha256': digest(BASE / 'semantic-review-01.json')}
output = BASE / 'source-ledger-02.json'
output.write_text(json.dumps(corrected, ensure_ascii=False, indent=2) + '\n')
log = {'status': 'sole_source_factual_correction_pass_completed_pending_independent_reaudit',
       'original': corrected['predecessor'],
       'corrected': {'path': 'research/fresh256-v1/source-ledger-02.json', 'sha256': digest(output)},
       'independent_review': corrected['correction_review'],
       'supplement_checklist_sha256': digest(BASE / 'independent-supplement-checklist.json'),
       'script': {'path': 'research/fresh256-v1/preparation/correct_source_ledger.py', 'sha256': digest(Path(__file__))},
       'changed_option_ids': changed_ids, 'changes': changes,
       'counts_preserved': corrected['counts'], 'menus_sources_splits_unknowns_preserved': True,
       'correction_passes_used': 1, 'remaining': 0,
       'scope': 'Only independently requested source omissions and element/index ambiguity were corrected. No source replacement, token feedback, length measurement, shortening, padding, query authoring, tokenizer, model, runtime edits or inference. Facts/claim IDs remain unchanged; prose deterministically rebuilt from facts.',
       'remaining_defects_policy': 'Any remaining material defect must remain unqualified; no second correction is authorized.'}
(BASE / 'correction-log.json').write_text(json.dumps(log, ensure_ascii=False, indent=2) + '\n')
assert digest(original_path) == corrected['predecessor']['sha256']
print(json.dumps({'ledger': str(output), 'sha256': digest(output), 'counts': corrected['counts'], 'changed_options': changed_ids, 'remaining_correction_passes': 0}, indent=2))
