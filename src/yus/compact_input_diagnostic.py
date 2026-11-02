"""One frozen-encoder old/enriched TRAIN trace, never an accuracy benchmark."""
import json
from pathlib import Path
from types import SimpleNamespace

from .compact_contract import ROOT, OUT, read, sha, write
from .experiment_pipeline import Run, freeze, check_freeze, worker, quantile
from .runtime import decide_from_scores, TIE_TOLERANCE

PLAN = OUT / 'scoring-plan.json'


def build_cases(pairs, references, arm):
    if arm not in {'old', 'enriched'}:
        raise ValueError('Only old/enriched input arms')
    by = {r['id']: r for r in pairs}
    if len(by) != len(pairs) or len({r['id'] for r in references}) != len(references):
        raise ValueError('Unique pair/reference IDs required')
    cases = []
    for reference in references:
        pair = by[reference['id']]
        old, enriched = pair['old'], pair['enriched']
        if (old['id'] != enriched['id'] or old['request'] != enriched['request'] or
            [o['id'] for o in old['options']] != [o['id'] for o in enriched['options']]):
            raise ValueError('Paired request, full option IDs/order must be identical')
        valid = reference['valid_option_ids']
        if len(set(valid)) != len(valid) or not set(valid) <= {o['id'] for o in old['options']}:
            raise ValueError('Full reference set outside offered menu')
        source = pair[arm]
        cases.append({**source, 'valid_option_ids': valid})
    return cases


def traces(cases, rows):
    by = {r['id']: r['scores'] for r in rows}
    if len(by) != len(rows) or set(by) != {c['id'] for c in cases}:
        raise ValueError('Score coverage differs')
    result = []
    for case in cases:
        if set(by[case['id']]) != {o['id'] for o in case['options']}:
            raise ValueError('Scores do not cover the full original menu')
        decision = decide_from_scores(case['options'], [by[case['id']][o['id']] for o in case['options']],
                                      SimpleNamespace(threshold=-2., scope='Trace-only forced comparison; no calibrated acceptance'))
        valid = case['valid_option_ids']
        result.append({'id': case['id'], 'reference_ids': valid, 'reference_kind': 'supported' if valid else 'no_action_supported',
            'forced_choice_id': decision.forced_choice_id, 'top_cosine': decision.top_score,
            'margin': decision.margin, 'tie': decision.margin <= TIE_TOLERANCE,
            'strict_reference_choice_hit': bool(decision.forced_choice_id in valid and decision.margin > TIE_TOLERANCE) if valid else None,
            'no_match_note': None if valid else 'Raw top score only; no refusal cutoff, probability or acceptance claim.'})
    return result


def run(output):
    plan = read(PLAN); approval = read(OUT / 'scoring-review.json')
    if (approval.get('status') != 'approved_for_one_retrospective_trace_only' or
        approval.get('plan_sha256') != sha(PLAN) or approval.get('code_sha256') != sha(Path(__file__))):
        raise ValueError('Independent exact scoring approval required')
    if any(sha(ROOT / p) != expected for p, expected in plan['input_sha256'].items()):
        raise ValueError('Scoring inputs changed after review')
    labels = read(OUT / 'label-freeze.json')
    references = labels['eligible_references']; pairs = read(OUT / 'comparison-pairs.json')
    if not references or not any(r['valid_option_ids'] for r in references):
        raise ValueError('No supported qualified trace; do not launch a model')
    run = Run(output)
    write(run.path / 'config.json', {'name': 'Compact input sensitivity trace', 'dataset': 'compact-contract-v1 frozen enriched reference TRAIN cases'})
    files = [ROOT / p for p in plan['input_sha256']] + [PLAN, OUT / 'scoring-review.json', Path(__file__)]
    write(run.path / 'freeze.json', freeze(run, files))
    results = []
    try:
        run.stage('input_qualification', lambda: {'verification_sha256': sha(OUT / 'phase-A-verification.json'), 'contracts_qualified': 34, 'all_contracts': 58, 'full_menus': 6, 'all_menus': 36})
        run.stage('reference_qualification', lambda: {'reference_seal_sha256': sha(OUT / 'label-freeze.json'), 'eligible': len(references), 'supported': sum(bool(r['valid_option_ids']) for r in references), 'not_accuracy_gold': True})
        for index, arm in enumerate(['old', 'enriched', 'enriched', 'old']):
            cases = build_cases(pairs, references, arm)
            name = f'{index + 1}-{arm}'
            job = {'mode': 'score', 'device': 'mps', 'cases': cases, 'repetitions': 5, 'seed': 87}
            record = run.stage(name, lambda: worker(run, name, job, 180))
            if record['total_parameters'] != 22713216 or record['scalar_parameters'] != 0:
                raise ValueError('Unexpected model/head; frozen original raw encoder required')
            results.append({'arm': arm, 'order': index + 1, 'traces': traces(cases, record['scores']),
                'scores': record['scores'], 'parameters': record['total_parameters'],
                'serialized_weights_bytes': record['serialized_weights_bytes'],
                'rss_bytes': record['process_peak_rss_bytes'],
                'observed_handler_p95_ms': {k: quantile([t['seconds'] * 1000 for t in record[field]]) for k, field in
                    [('first', 'first_pass_handler_timings'), ('cached', 'cached_handler_timings'), ('changed', 'changed_options_handler_timings')]}})
        checks = {}
        for arm in ['old', 'enriched']:
            records = [r for r in results if r['arm'] == arm]
            score_by = [{r['id']: r['scores'] for r in entry['scores']} for entry in records]
            error = max(abs(score_by[0][key][option] - score_by[1][key][option]) for key in score_by[0] for option in score_by[0][key])
            if error > 1e-6 or any((a['forced_choice_id'], a['tie'], a['strict_reference_choice_hit']) != (b['forced_choice_id'], b['tie'], b['strict_reference_choice_hit']) for a, b in zip(records[0]['traces'], records[1]['traces'], strict=True)):
                raise ValueError('Fresh-process trace consistency failed; preserve without retry')
            checks[arm + '_score_max_abs_replay_error'] = error
        run.stage('comparison', lambda: {'consistency': checks, 'scope': 'Individual paired reference-choice traces only; no accuracy or refusal estimate.'})
        run.stage('confirmation_readiness', lambda: {'qualified_for_broader_claims': False, 'reason': 'One supported TRAIN reference and two no-match references cannot establish a reliability gain. None of the three strong omission witnesses survive this cohort.'})
        run.stages[-1]['status'] = 'blocked'
        check_freeze(run)
        result = {'status': 'completed_trace_not_benchmark', 'scope': plan['interpretation'], 'results': results,
                  'consistency': checks, 'reference_cases': len(references),
                  'supported_reference_cases': sum(bool(r['valid_option_ids']) for r in references),
                  'model_trained': False, 'threshold_fitted': False, 'model_promoted': False,
                  'evaluation_scored': False, 'protected_confirmation_opened': False,
                  'resource_qualification': False, 'accuracy_or_reliability_estimate': False,
                  'source_freeze_sha256': sha(run.path / 'freeze.json')}
        write(run.path / 'diagnostic.json', result)
        write(run.path / 'report.json', {'status': 'blocked', 'experiment_kind': 'compact_input_sensitivity',
              'reason': 'Retrospective trace completed; this tiny cohort cannot qualify accuracy, refusal or deployment resources.',
              'scope': plan['interpretation'], 'stages': run.stages, 'diagnostic': result,
              'checks': {'frozen_encoder': True, 'fresh_process_consistency': True, 'broader_reliability_qualified': False},
              'evaluation_scored': False, 'protected_confirmation_opened': False})
        print(json.dumps({k: v for k, v in result.items() if k != 'results'}, indent=2), flush=True)
        return result
    except Exception as exc:
        if not (run.path / 'report.json').exists():
            write(run.path / 'report.json', {'status': 'failed', 'reason': str(exc), 'stages': run.stages,
                  'evaluation_scored': False, 'protected_confirmation_opened': False})
        raise


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(); parser.add_argument('--output', required=True)
    run(parser.parse_args().output)
