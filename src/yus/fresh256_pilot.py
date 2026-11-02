"""Single approved phase1: cal/dev, short compatibility, calibration-only costs.
Held-out case bytes are hashed for freezing but never decoded by this module.
"""
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from .fresh256_runtime import FreshProfile
from .fresh256_worker import metrics

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/fresh256-long-only-v1'


def read(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path, value):
    with Path(path).open('x') as f: json.dump(value, f, indent=2, allow_nan=False); f.write('\n')

def summary(values):
    values = sorted(values)
    return {'n': len(values), 'p50': values[math.ceil(.5*len(values))-1],
            'p95': values[math.ceil(.95*len(values))-1], 'max': max(values)}

def gates(m):
    return {'forced': m['forced_correct'] >= 8, 'useful': m['correct_accepted'] >= 7,
            'wrong_supported': m['wrong_supported_accepted'] == 0,
            'known_none': m['known_none_accepted'] == 0, 'errors': m['errors'] == 0,
            'exact_counts': m['supported'] == 8 and m['known_none'] == 8}


def check(plan, approval):
    if approval['status'] != 'approved_phase1_score_and_calibration_cost_only': raise ValueError('Phase1 approval required')
    if approval['plan_sha256'] != sha(OUT/'phase1-plan.json'): raise ValueError('Plan changed')
    for path, expected in approval['code_sha256'].items():
        if sha(ROOT/path) != expected: raise ValueError('Reviewed code changed: '+path)
    for path, expected in plan['files_sha256'].items():
        if sha(ROOT/path) != expected: raise ValueError('Frozen input changed: '+path)
    if {k: importlib.metadata.version(k) for k in plan['packages']} != plan['packages']:
        raise ValueError('Packages changed')
    for path, expected in plan['model_assets_sha256'].items():
        if sha(path) != expected: raise ValueError('Pinned asset changed: '+path)


def run(path):
    plan = read(OUT/'phase1-plan.json'); approval = read(OUT/'model-execution-review.json'); check(plan, approval)
    path = Path(path); path.mkdir(parents=True, exist_ok=False); started = time.perf_counter(); stages = []
    write(path/'config.json', {'name': 'Fresh256 phase1', 'dataset': 'Fresh post-source exploratory long-input pilot; heldout untouched'})
    write(path/'freeze.json', {'model': 'sentence-transformers/all-MiniLM-L6-v2', 'revision': '1110a243fdf4706b3f48f1d95db1a4f5529b4d41',
                             'files': {str((ROOT/p).resolve()): h for p,h in plan['files_sha256'].items()}})
    from datetime import datetime, timezone
    def child(name, job, timeout=120):
        check(plan, approval)
        remaining = 3600 - (time.perf_counter()-started)
        if remaining <= 0: raise TimeoutError('Phase wall budget exceeded')
        timeout = min(timeout, remaining)
        write(path/(name+'.started.json'), {'started_utc': datetime.now(timezone.utc).isoformat()})
        job = {**job, 'protocol_sha256': plan['protocol_sha256'], 'device': 'mps', 'launch_ns': time.perf_counter_ns(),
               'calibration_result_path': str(path/'calibration.json') if job.get('profile') else None}
        jp = path/(name+'.job.json'); op = path/(name+'.json'); write(jp, job)
        t = time.perf_counter()
        result = subprocess.run([sys.executable, '-m', 'yus.fresh256_worker', '--job', str(jp), '--output', str(op)],
            cwd=ROOT, env={**os.environ, 'PYTHONHASHSEED': '87', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
                          'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'},
            capture_output=True, text=True, timeout=timeout)
        elapsed = time.perf_counter()-t
        (path/(name+'.log')).write_text(result.stdout+'\n'+result.stderr)
        if result.returncode != 0 or not op.exists():
            stages.append({'stage': name, 'status': 'failed', 'seconds': elapsed})
            raise RuntimeError(name+' worker failed; see saved log')
        stages.append({'stage': name, 'status': 'passed', 'seconds': elapsed})
        check(plan, approval)
        return read(op), elapsed
    try:
        # Deliberately no heldout target deserialization anywhere in this phase.
        cal = read(OUT/'targets-calibration.json')['cases']
        cal_result, _ = child('calibration', {'mode': 'score', 'cases': cal})
        by = {r['id']: r['scores'] for r in cal_result['scores']}
        known_none = [max(by[c['id']].values()) for c in cal if not c['valid_option_ids']]
        if len(known_none) != 8 or sum(bool(c['valid_option_ids']) for c in cal) != 8:
            raise ValueError('Exact long calibration8/8 required')
        cutoff = math.nextafter(max(known_none), math.inf)
        profile = FreshProfile(cutoff, plan['protocol_sha256'], sha(path/'calibration.json'))
        write(path/'profile.json', asdict(profile))
        cal_quality = metrics(cal, cal_result['scores'], profile)
        write(path/'calibration-quality.json', cal_quality)
        dev = read(OUT/'targets-development.json')['cases']
        development, _ = child('development', {'mode': 'score', 'cases': dev, 'profile': asdict(profile)})
        development_gates = gates(development['quality']['counts'])
        mechanism = read(OUT/'targets-mechanism.json')['cases']
        compatibility, _ = child('short_compatibility', {'mode': 'compatibility', 'cases': mechanism, 'profile': asdict(profile)})
        fixture = read(OUT/'phase1-calibration-cost-fixture.json')
        diagnostic, _ = child('calibration_cost', {'mode': 'calibration_cost', 'fixture': fixture,
                            'profile': asdict(profile), 'repetitions': 30}, timeout=180)
        cold = []
        for i in range(3):
            result, elapsed = child('cold_'+str(i+1), {'mode': 'cold', 'fixture': fixture, 'profile': asdict(profile)}, timeout=30)
            cold.append({'model_ready_ms': result['load_ms'], 'first_request_after_load_ms': result['first_decision_ms'],
                         'launch_to_first_response_ms': result['launch_to_first_response_ms'],
                         'launch_to_exit_ms': elapsed*1000, 'peak_process_rss_bytes': result['peak_process_rss_bytes']})
        timings = {k: summary(v) for k,v in diagnostic['timings_ms'].items()}
        fresh_first = summary([r['first_request_after_load_ms'] for r in cold])
        cold_first = summary([r['launch_to_first_response_ms'] for r in cold])
        weights = Path(plan['checkpoint_path']).stat().st_size
        rss = max([cal_result['peak_process_rss_bytes'], development['peak_process_rss_bytes'], compatibility['peak_process_rss_bytes'],
                   diagnostic['peak_process_rss_bytes']] + [r['peak_process_rss_bytes'] for r in cold])
        cost_gates = {'cached20ms': timings['cached']['p95'] <= 20,
                      'fresh_first100ms': fresh_first['p95'] <= 100,
                      'empty_first100ms': timings['first_empty_cache']['p95'] <= 100,
                      'one_changed100ms': timings['one_changed']['p95'] <= 100,
                      'all_changed100ms': timings['all_changed']['p95'] <= 100,
                      'cold30s': max(r['launch_to_exit_ms'] for r in cold) <= 30000,
                      'weights100MB': weights + (path/'profile.json').stat().st_size <= 100000000,
                      'parameter100MB': cal_result['model']['parameter_bytes'] + 8 <= 100000000,
                      'rss1GB': rss <= 1000000000}
        cost_gates['phase_wall3600s'] = time.perf_counter()-started <= 3600
        quality_pass = all(development_gates.values()) and compatibility['passed']
        diagnostic_summary = {'timings_ms': timings, 'fresh_model_ready_first_request_ms': fresh_first,
            'fresh_launch_to_first_response_ms': cold_first, 'cold_trials': cold,
            'fresh_diagnostic_first_request_ms': diagnostic['first_decision_ms'],
            'observed_peak_process_rss_bytes': rss, 'checkpoint_bytes': weights,
            'checkpoint_plus_profile_bytes': weights+(path/'profile.json').stat().st_size,
            'parameter_tensor_bytes': cal_result['model']['parameter_bytes'], 'calibrated_policy_scalars': 1,
            'cost_gates': cost_gates, 'scope': 'Two-option fixed calibration fixtures on this machine. Warm OS/filesystem cache; fresh processes. No4/8-option,pressure/eviction or device-peak qualification.'}
        write(path/'cost-summary.json', diagnostic_summary)
        result = {'status': 'candidate_rejected' if not quality_pass or not all(cost_gates.values()) else 'blocked',
            'experiment_kind': 'fresh256_phase1',
            'reason': 'Development or measured calibration-cost targets missed; heldout unopened.' if not quality_pass or not all(cost_gates.values()) else 'Phase1 screens passed; heldout and full cost qualification remain unexecuted.',
            'scope': 'Exploratory post-source long-only pilot. Development8supported/8known-none from oneRubyfamily. Independent AI targets are provisional. First-use cost diagnostics use only calibrationmenus. No heldout score or runtime activation.',
            'stages': stages, 'profile_threshold': cutoff,
            'calibration': cal_quality, 'development': development['quality'], 'development_gates': development_gates,
            'short_compatibility_passed': compatibility['passed'], 'cost_summary': diagnostic_summary,
            'heldout_opened': False, 'evaluation_scored': False, 'protected_confirmation_opened': False,
            'model_trained': False, 'model_promoted': False, 'runtime_changed': False,
            'wall_seconds': time.perf_counter()-started}
        write(path/'report.json', result)
        print(json.dumps({'status': result['status'], 'calibration': cal_quality['counts'],
            'development': development['quality']['counts'], 'development_gates': development_gates,
            'cost_summary': diagnostic_summary, 'heldout_opened': False}, indent=2))
        return result
    except Exception as exc:
        if not (path/'report.json').exists():
            write(path/'report.json', {'status': 'failed', 'reason': str(exc), 'stages': stages,
                'heldout_opened': False, 'evaluation_scored': False, 'protected_confirmation_opened': False,
                'wall_seconds': time.perf_counter()-started})
        raise


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True)
    run(parser.parse_args().output)
