"""Audit every recorded decision, then archive the two experiment families."""
import hashlib
import json
import statistics
from pathlib import Path

from yus.benchmark import digest, write_new


def main():
    destination=Path('benchmarks/results/compression-v1')
    if destination.exists():raise FileExistsError(destination)
    families=[Path('benchmarks/runs/compression-v1'),Path('benchmarks/runs/compression-features-v1')]
    challenge=json.loads(Path('benchmarks/challenges/reliability-v1.json').read_text())
    cases=challenge['cases']; ids={c['id'] for c in cases}
    summaries=[json.loads((root/'summary.json').read_text()) for root in families]
    for key in ['base_model_sha256','teacher_head_sha256','challenge_sha256','fit_rows_sha256','dev_rows_sha256']:
        assert summaries[0][key]==summaries[1][key],key
    assert summaries[0]['challenge_sha256']==digest(challenge)
    audited=[];archive={};teachers={};checkpoint_paths={}
    for root,summary in zip(families,summaries):
        expected={(arm,seed) for arm in summary['protocol']['arms'] for seed in summary['protocol']['seeds']}
        actual={(r['arm'],r['seed']) for r in summary['runs']}
        assert expected==actual and len(actual)==len(summary['runs'])
        teachers[root.name]=json.loads((root/'teacher.json').read_text())
        archive[root.name+'-summary.json']=summary
        archive[root.name+'-teacher.json']=teachers[root.name]
        for arm,seed in sorted(expected):
            run=root/f'{arm}-{seed}';r=json.loads((run/'result.json').read_text());head=json.loads((run/'head.json').read_text())
            assert digest(head)==r['head_sha256']
            assert hashlib.sha256((run/'encoder.safetensors').read_bytes()).hexdigest()==head['weights_sha256']
            assert r['protocol_sha256']==digest(summary['protocol'])
            pred={p['id']:p for p in r['challenge_predictions']}
            assert set(pred)==ids and len(pred)==len(r['challenge_predictions']) and r['replay_verified']==len(cases)
            official=r['official']['predictions']
            assert len(official)==r['official']['n']==2880
            assert len({p['id'] for p in official})==len(official)
            assert sum(p['choice']==p['gold'] for p in official)==r['official']['correct']
            for name,metrics in r['slices'].items():
                group=[c for c in cases if c['slice']==name]
                assert metrics['n']==len(group)
                assert metrics['correct']==sum(pred[c['id']]['choice']==c['gold'] for c in group)
                for q,threshold in r['thresholds'].items():
                    accepted=[c for c in group if pred[c['id']]['familiarity']>=threshold]
                    gate=r['gates'][q][name]
                    assert gate['accepted']==len(accepted) and gate['rejected']==len(group)-len(accepted)
                    assert gate['accepted_correct']==sum(pred[c['id']]['choice']==c['gold'] for c in accepted)
            archive[f'{arm}-{seed}.json']=r
            archive[f'{arm}-{seed}-head.json']=head
            checkpoint_paths[f'{arm}-{seed}']=str(run/'encoder.safetensors')
            audited.append(r)
    aggregate={}
    for arm in sorted({r['arm'] for r in audited}):
        rows=[r for r in audited if r['arm']==arm]
        acc=[r['official']['correct']/2880 for r in rows]
        latency=[statistics.median(v['full_median_ms'] for v in r['timing'].values()) for r in rows]
        aggregate[arm]={'seeds':[r['seed'] for r in rows], 'parameters':rows[0]['model_parameters'],
            'float32_tensor_bytes':rows[0]['tensor_weight_bytes'],
            'official_accuracy_mean':statistics.mean(acc),'official_accuracy_min':min(acc),'official_accuracy_max':max(acc),
            'mean_of_seed_median_full_ms':statistics.mean(latency),'seed_median_full_ms':latency,
            'slices_mean_correct':{name:statistics.mean(r['slices'][name]['correct'] for r in rows) for name in rows[0]['slices']},
            'gate_1pct':{'mean_ood_rejected':statistics.mean(sum(r['gates']['0.01'][s]['rejected'] for s in ['ood_far','ood_near']) for r in rows),
                'mean_clean_rejected':statistics.mean(r['gates']['0.01']['clean']['rejected'] for r in rows),
                'mean_typo_rejected':statistics.mean(r['gates']['0.01']['typo']['rejected'] for r in rows),
                'mean_correct_accepted_supported_short':statistics.mean(sum(r['gates']['0.01'][s]['accepted_correct'] for s in ['clean','typo','contrastive']) for r in rows)},
            'mean_training_seconds':statistics.mean(r['training_seconds'] for r in rows)}
    result={'experiment_count':len(audited),'aggregate':aggregate,'local_checkpoint_paths':checkpoint_paths,
            'teachers':{k:{key:r[key] for key in ['model_parameters','slices','gates','timing']} for k,r in teachers.items()},
            'audit':'Model/head hashes, complete unique case coverage, correctness and all gates recomputed; all 18 checkpoints replayed in runner.',
            'limitations':summaries[0]['limitations']+['Follow-up family chosen after inspecting initial-family failures.',
                'Means summarize three training seeds on the same cases, not three independent datasets.',
                'Latency: mean across seed medians, each the median of three repeat medians on the same 77 clean inputs.']}
    # Do not create partially audited result archives.
    destination.mkdir()
    for name,content in archive.items():write_new(destination/name,content)
    write_new('benchmarks/results/compression-v1-summary.json',result)
    print(json.dumps(result['aggregate'],indent=2))


if __name__=='__main__':main()
