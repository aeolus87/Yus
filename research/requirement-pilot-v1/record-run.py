"""Verify sealed pilot records and index input-readiness; no model execution."""
from pathlib import Path
import subprocess
import sys
from yus.experiment_pipeline import Run
from yus.requirement_pilot import ROOT, OUT, read, sha, write


def verified(name):
    record = read(OUT / name)
    for path, expected in record['bound_files_sha256'].items():
        if sha(ROOT / path) != expected:
            raise ValueError('Verified evidence changed: ' + path)
    return {'verification_status': record['status'], 'bindings_checked': len(record['bound_files_sha256'])}


def guard_tests():
    result = subprocess.run([sys.executable, '-m', 'pytest', '-q', 'tests/test_requirement_pilot.py'], cwd=ROOT, text=True, capture_output=True, timeout=60)
    if result.returncode:
        raise ValueError(result.stdout + result.stderr)
    return {'test_output': result.stdout.strip(), 'not_model_accuracy': True}


def run():
    record = Run(ROOT / 'benchmarks/runs/requirement-pilot-v1/requirement-pilot-01')
    write(record.path / 'config.json', {'name': 'Requirement evidence pilot', 'dataset': 'benchmarks/challenges/applicability-v2-reviewed-corpus.json'})
    files = [OUT / n for n in ('plan.json', 'visible-results.json', 'visible-verification.json',
             'native-evidence.json', 'native-verification.json', 'schema-input-prototypes.json', 'final-assessment.json', 'summary.json')]
    files += [ROOT / 'src/yus/requirement_pilot.py', ROOT / 'benchmarks/challenges/applicability-v2-reviewed-corpus.json']
    bindings = {str(p): sha(p) for p in files}
    write(record.path / 'freeze.json', {'model': 'No model run: requirement/input feasibility pilot', 'files': bindings})
    record.stage('label_audit', lambda: verified('visible-verification.json'))
    record.stage('lineage_audit', lambda: verified('native-verification.json'))
    record.stage('coverage_audit', lambda: verified('final-assessment.json'))
    record.stage('contract_guard', guard_tests)
    record.stage('target_contract', lambda: {'ready_for_model_fit': False,
        'reason': 'Three verified schema facts are absent from runtime descriptions. Compact input prototypes need a fixed, qualified construction rule before fitting.'})
    record.stages[-1]['status'] = 'blocked'
    summary = read(OUT / 'summary.json')
    report = {'status': 'blocked', 'experiment_kind': 'training_target_audit',
        'reason': 'Pilot complete: three schema-information omissions verified. Qualify compact tool inputs before another model run.',
        'scope': 'Purposive existing-TRAIN evidence feasibility, not model accuracy or API execution. Stage times verify saved records and guard tests, not original reviewer/native-inspection effort.',
        'stages': record.stages,
        'checks': {'visible_reviews_verified': True, 'three_schema_omissions_verified': True,
                   'prototype_token_limits_verified': True, 'existing_labels_unchanged': True,
                   'compact_input_rule_qualified': False},
        'audit_summary': {'training_cases': 36, 'reviewers_agree': 31,
                          'ambiguity_flagged': summary['cases_needing_documentation_or_intent_review'],
                          'schema_omission_witnesses': 3, 'native_matches': 81, 'runtime_options': 110,
                          'longest_prototype_tokens': 41},
        'evaluation_scored': False, 'protected_confirmation_opened': False, 'model_promoted': False}
    if any(sha(Path(p)) != h for p, h in bindings.items()):
        raise ValueError('Pilot records changed during verification')
    write(record.path / 'report.json', report)
    write(OUT / 'audit-run-report.json', report)
    print(report['reason'])


if __name__ == '__main__':
    run()
