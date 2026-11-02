"""Inactive v2 annotation guard: explicit outcome/qualifier evidence, no model calls.

This checks record completeness and literal quote anchoring, not semantic truth
or whether annotators extracted every requirement from the user's request.
"""
import hashlib
import json

from .runtime import normalize_options

POLICY = 'literal-capability-v2-draft'
STATUSES = {'explicit', 'not_claimed', 'contradicted', 'unknown'}


def case_binding(case):
    visible = {k: case[k] for k in ('id', 'request', 'options')}
    return hashlib.sha256(json.dumps(visible, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def unique_by_id(rows, key='id'):
    if not isinstance(rows, list) or not rows:
        raise ValueError('Nonempty records required')
    result = {}
    for row in rows:
        identifier = row.get(key)
        if not isinstance(identifier, str) or not identifier.strip() or identifier in result:
            raise ValueError('Unique nonempty IDs required')
        result[identifier] = row
    return result


def claim_status(claim, text):
    status = claim.get('status')
    if status not in STATUSES or not isinstance(claim.get('reason'), str) or not claim['reason'].strip():
        raise ValueError('Claim needs explicit status and reason')
    evidence = claim.get('evidence')
    if not isinstance(evidence, list) or any(not isinstance(q, str) or not q.strip() or q not in text for q in evidence):
        raise ValueError('Every evidence quote must occur literally in this action description')
    if status in {'explicit', 'contradicted'} and not evidence:
        raise ValueError('Claimed or contradictory capability requires literal evidence')
    return status


def validate_annotation(case, annotation):
    if annotation.get('policy_id') != POLICY:
        raise ValueError('Only the inactive draft contract is supported')
    if annotation.get('case_sha256') != case_binding(case):
        raise ValueError('Annotation must bind exact request and full ordered menu')
    if annotation.get('case_id') != case['id'] or not isinstance(case.get('request'), str) or not case['request'].strip():
        raise ValueError('Annotation/request binding differs')
    options = {o.id: o.text for o in normalize_options(case['options'])}
    outcomes = unique_by_id(annotation.get('outcomes'))
    constraints = {}
    for identifier, outcome in outcomes.items():
        if not isinstance(outcome.get('operation'), str) or not outcome['operation'].strip():
            raise ValueError('Each independently requested outcome needs an operation')
        items = outcome.get('constraints')
        if not isinstance(items, list):
            raise ValueError('Explicit constraints list required, including an empty list')
        constraints[identifier] = unique_by_id(items) if items else {}
        for item in items:
            if not isinstance(item.get('requirement'), str) or not item['requirement'].strip():
                raise ValueError('Each constraint needs its requested requirement')
    if annotation.get('intent_status') not in {'clear', 'needs_clarification'}:
        raise ValueError('Explicit intent status required')
    judgments = unique_by_id(annotation.get('judgments'), 'option_id')
    if set(judgments) != set(options):
        raise ValueError('Every offered action must be judged once')
    supported = []; unresolved = []
    for option_id, judgment in judgments.items():
        by_outcome = unique_by_id(judgment.get('outcomes'), 'outcome_id')
        if set(by_outcome) != set(outcomes):
            raise ValueError('Every explicitly requested outcome must be accounted for')
        valid = False; unknown = False
        for outcome_id, record in by_outcome.items():
            operation = claim_status(record.get('operation', {}), options[option_id])
            declared = record.get('constraints')
            if not isinstance(declared, list):
                raise ValueError('Constraint judgments required')
            checked = unique_by_id(declared, 'constraint_id') if declared else {}
            if set(checked) != set(constraints[outcome_id]):
                raise ValueError('A required qualifier was omitted or invented')
            statuses = [operation] + [claim_status(c, options[option_id]) for c in checked.values()]
            if all(s == 'explicit' for s in statuses):
                valid = True
            elif 'unknown' in statuses and not any(s in {'not_claimed', 'contradicted'} for s in statuses):
                unknown = True
        if valid:
            supported.append(option_id)
        elif unknown:
            unresolved.append(option_id)
    status = ('needs_clarification' if annotation['intent_status'] == 'needs_clarification' else
              'annotation_unresolved' if unresolved else 'structurally_complete')
    return {'policy_id': POLICY, 'active_policy': False, 'status': status,
            'candidate_valid_option_ids': sorted(supported) if status == 'structurally_complete' else None,
            'unresolved_option_ids': sorted(unresolved), 'semantic_review_required': True,
            'limitation': 'Quote anchoring and complete evidence fields do not prove semantic entailment or complete request-requirement extraction.'}
