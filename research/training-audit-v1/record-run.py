"""Verify saved audit evidence and record readiness; no model or corpus mutation."""
import gzip
import hashlib
import subprocess
import sys
from pathlib import Path

from yus.experiment_pipeline import Run, read, sha, write

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent


def check_bound(name):
    record = read(OUT / name)
    for path, expected in record['bound_files_sha256'].items():
        p = ROOT / path
        actual = sha(p) if p.exists() else hashlib.sha256(gzip.decompress(Path(str(p) + '.gz').read_bytes())).hexdigest()
        if actual != expected:
            raise ValueError('Independent verification evidence changed: ' + path)
    return {'verification_status': record['status'], 'bindings_checked': len(record['bound_files_sha256'])}


def test_guards():
    result = subprocess.run([sys.executable, '-m', 'pytest', '-q',
                             'tests/test_capability_contract.py', 'tests/test_training_label_audit.py'],
                            cwd=ROOT, text=True, capture_output=True, timeout=60)
    if result.returncode:
        raise ValueError(result.stdout + result.stderr)
    guard = read(OUT / 'contract-guard-review.json')
    if guard['code_sha256'] != sha(ROOT / 'src/yus/capability_contract.py'):
        raise ValueError('Reviewed guard differs')
    return {'software_test_output': result.stdout.strip(), 'guard_active': False,
            'not_model_accuracy': True, 'guard_review_status': guard['status']}


def run():
    run = Run(ROOT / 'benchmarks/runs/training-audit-v1/training-audit-01')
    write(run.path / 'config.json', {'name': 'Training reliability audit',
          'dataset': 'benchmarks/challenges/applicability-v2-reviewed-corpus.json'})
    files = [OUT / n for n in ('plan.json', 'label-audit.json', 'lineage-audit.json', 'coverage-audit.json',
             'candidate-contract.json', 'collection-specification.json', 'next-step-decision.json',
             'verification.json', 'lineage-verification.json', 'contract-guard-review.json')]
    files += [ROOT / n for n in ('src/yus/training_label_audit.py', 'src/yus/training_lineage_audit.py',
                                'src/yus/capability_contract.py', 'benchmarks/challenges/applicability-v2-reviewed-corpus.json')]
    write(run.path / 'freeze.json', {'model': 'No model run: training target audit', 'files': {str(p): sha(p) for p in files}})
    plan = read(OUT / 'plan.json')
    if any(sha(ROOT / p) != h for p, h in plan['inputs'].items()):
        raise ValueError('Original source or corpus changed')
    run.stage('label_audit', lambda: check_bound('verification.json'))
    run.stage('lineage_audit', lambda: check_bound('lineage-verification.json'))
    coverage = run.stage('coverage_audit', lambda: {k: read(OUT / 'coverage-audit.json')[k] for k in (
        'training_cases', 'unique_source_units', 'unique_exact_unordered_menus', 'unique_exact_descriptions')})
    run.stage('contract_guard', test_guards)
    run.stage('target_contract', lambda: {'policy_active': False, 'ready_for_training': False,
             'reason': 'The clarified target and fresh collection are drafts, not qualified training data.'})
    run.stages[-1]['status'] = 'blocked'
    labels = read(OUT / 'label-audit.json')
    report = {'status': 'blocked', 'experiment_kind': 'training_target_audit',
              'reason': 'Audit complete. Required conditions need a stable labeling contract before another model run.',
              'scope': 'Training-only target audit, not model accuracy. Global native aliases were used solely to reconstruct original grouping.',
              'stages': run.stages,
              'checks': {'blind_join_verified': True, 'lineage_reconstruction_verified': True,
                         'existing_labels_unchanged': True, 'annotation_guard_tests_passed': True,
                         'new_target_qualified_for_training': False},
              'audit_summary': {'training_cases': labels['training_cases'],
                  'reviewers_agree': labels['reviewers_full_set_agreement'],
                  'both_match_existing': labels['both_match_existing'],
                  'ambiguity_flagged': labels['flagged_cases'],
                  'unique_menus': coverage['unique_exact_unordered_menus'],
                  'unique_descriptions': coverage['unique_exact_descriptions']},
              'evaluation_scored': False, 'protected_confirmation_opened': False,
              'model_promoted': False,
              'time_basis_note': 'Stage times verify saved audit artifacts and execute guard tests; they do not measure original reviewer work or source reconstruction.'}
    if any(sha(Path(p)) != h for p, h in read(run.path / 'freeze.json')['files'].items()):
        raise ValueError('Audit evidence changed during recording')
    write(run.path / 'report.json', report)
    write(OUT / 'audit-run-report.json', report)
    print(report['reason'])


if __name__ == '__main__':
    run()
