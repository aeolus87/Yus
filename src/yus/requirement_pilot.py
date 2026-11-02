"""Training-only requirement-evidence feasibility pilot, not model evaluation."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from .capability_contract import case_binding

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/requirement-pilot-v1'
STATES = {'supported', 'incompatible', 'undocumented'}


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def indexed(rows, key):
    if not isinstance(rows, list):
        raise ValueError('A complete list is required')
    result = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get(key), str) or not row[key].strip() or row[key] in result:
            raise ValueError('Unique nonempty record IDs required')
        result[row[key]] = row
    return result


def quotes(values, text, required=True):
    if not isinstance(values, list) or any(not isinstance(s, str) or not s.strip() or s not in text for s in values) or required and not values:
        raise ValueError('Evidence must quote the bound visible input literally')


def claim(record, text):
    if record.get('status') not in STATES or not isinstance(record.get('reason'), str) or not record['reason'].strip():
        raise ValueError('Each claim needs a support status and explanation')
    # Incompatibility may follow from an explicit different operation, not only "not".
    quotes(record.get('evidence'), text, required=True)
    return record['status']


def validate_review(review, packet, packet_sha256):
    if review.get('packet_sha256') != packet_sha256:
        raise ValueError('Review packet hash differs')
    by = indexed(review.get('reviews'), 'id')
    cases = indexed(packet, 'id')
    if set(by) != set(cases):
        raise ValueError('Exactly one review per case required')
    outputs = {}
    for key, case in cases.items():
        row = by[key]
        if row.get('case_sha256') != case_binding(case):
            raise ValueError('Exact request/menu binding differs')
        if row.get('intent_status') not in {'clear', 'needs_clarification'}:
            raise ValueError('Explicit intent status required')
        if not isinstance(row.get('intent_reason'), str) or not row['intent_reason'].strip():
            raise ValueError('Intent explanation required')
        outcomes = indexed(row.get('outcomes'), 'outcome_id')
        if not outcomes:
            raise ValueError('At least one requested outcome required')
        for outcome in outcomes.values():
            if not isinstance(outcome.get('operation'), str) or not outcome['operation'].strip():
                raise ValueError('Describe the requested operation')
            quotes(outcome.get('request_evidence'), case['request'])
            requirements = indexed(outcome.get('requirements'), 'requirement_id')
            for req in requirements.values():
                if not isinstance(req.get('text'), str) or not req['text'].strip():
                    raise ValueError('Explicit requirement text required')
                quotes(req.get('request_evidence'), case['request'])
        missing = row.get('missing_argument_values')
        if not isinstance(missing, list) or any(not isinstance(s, str) or not s.strip() for s in missing):
            raise ValueError('Missing values must be separate descriptive metadata')
        options = {o['id']: o['text'] for o in case['options']}
        judgments = indexed(row.get('judgments'), 'option_id')
        if set(judgments) != set(options):
            raise ValueError('Every offered action must be judged')
        option_statuses = {}
        for option_id, judgment in judgments.items():
            assessments = indexed(judgment.get('outcomes'), 'outcome_id')
            if set(assessments) != set(outcomes):
                raise ValueError('All requested outcomes must be accounted for')
            states = []
            for outcome_id, assessment in assessments.items():
                operation = claim(assessment.get('operation', {}), options[option_id])
                requirements = indexed(outcomes[outcome_id]['requirements'], 'requirement_id')
                evidence = indexed(assessment.get('requirements'), 'requirement_id')
                if set(evidence) != set(requirements):
                    raise ValueError('Required condition omitted or invented')
                conditions = [operation] + [claim(value, options[option_id]) for value in evidence.values()]
                states.append('incompatible' if 'incompatible' in conditions else
                              'undocumented' if 'undocumented' in conditions else 'supported')
            option_statuses[option_id] = ('supported' if 'supported' in states else
                                         'undocumented' if 'undocumented' in states else 'incompatible')
        status = ('needs_clarification' if row['intent_status'] == 'needs_clarification' else
                  'undocumented' if 'undocumented' in option_statuses.values() else
                  'supported' if 'supported' in option_statuses.values() else 'incompatible')
        outputs[key] = {'case_status': status, 'option_statuses': option_statuses,
                        'documented_supported_ids': sorted(k for k, v in option_statuses.items() if v == 'supported'),
                        'missing_argument_values': missing,
                        'complete_description_set_determined': status not in {'undocumented', 'needs_clarification'}}
    return outputs


def prepare():
    corpus_path = ROOT / 'benchmarks/challenges/applicability-v2-reviewed-corpus.json'
    train = [c for c in read(corpus_path)['cases'] if c['split'] == 'train']
    flagged_ids = {r['id'] for r in read(ROOT / 'research/training-audit-v1/label-audit.json')['rows'] if r['needs_triage']}
    flagged = [c for c in train if c['id'] in flagged_ids]
    if len(flagged) != 18:
        raise ValueError('Expected all18 flagged training rows')
    # Structural matching only: no source labels, prior model scores or errors.
    controls = []; available = [c for c in train if c['id'] not in flagged_ids]
    for c in sorted(flagged, key=lambda c: c['id']):
        control = min(available, key=lambda x: (
            x['provenance']['source'] != c['provenance']['source'],
            abs(len(x['options']) - len(c['options'])),
            hashlib.sha256(('requirement-pilot-v1:' + c['id'] + x['id']).encode()).hexdigest()))
        controls.append((c['id'], control)); available.remove(control)
    selected = flagged + [c for _, c in controls]
    packet = []; mapping = []
    for index, c in enumerate(sorted(selected, key=lambda c: hashlib.sha256(('pilot-order:' + c['id']).encode()).hexdigest()), 1):
        key = f'case-{index:02d}'
        menu = sorted(c['options'], key=lambda o: hashlib.sha256((key + o['text']).encode()).hexdigest())
        visible = {'id': key, 'request': c['request'], 'options': [{'id': f'action-{i+1}', 'text': o['text']} for i, o in enumerate(menu)]}
        packet.append({**visible, 'case_sha256': case_binding(visible)})
        mapping.append({'pilot_id': key, 'training_id': c['id'], 'selection': 'flagged' if c['id'] in flagged_ids else 'structural_control',
                        'option_id_map': {f'action-{i+1}': o['id'] for i, o in enumerate(menu)}})
    write(OUT / 'blind-packet.json', packet)
    write(OUT / 'join-map.json', mapping)
    write(OUT / 'selection.json', {'selection_basis': 'All18 flagged TRAIN cases plus18 disjoint source/menu-size/hash matched TRAIN controls, without model scores/errors or valid sets in matching.',
          'controls': [{'flagged_id': key, 'control_id': c['id']} for key, c in controls],
          'selected_source_counts': dict(Counter(c['provenance']['source'] for c in selected)),
          'corpus_sha256': sha(corpus_path), 'packet_sha256': sha(OUT / 'blind-packet.json'),
          'code_sha256': sha(Path(__file__)), 'annotation_status': 'not yet reviewed',
          'purpose': 'Deliberately selected target feasibility, not a representative sample or independent model test.'})
    return packet


if __name__ == '__main__':
    prepare()
