"""Recompute experiment targets and archive all token-matching results."""
import hashlib
import json
import statistics
from pathlib import Path

from yus.benchmark import digest,write_new


def median_ms(r,scorer):
    return statistics.median(v['median_ms'] for v in r['timing'][scorer])


def useful(r,scorer):
    g=r['scorers'][scorer]['gates']['0.01']
    return sum(g[s]['accepted_correct'] for s in ['clean','typo','contrastive'])


def unsupported(r,scorer):
    g=r['scorers'][scorer]['gates']['0.01']
    return sum(g[s]['accepted'] for s in ['ood_far','ood_near'])


def main():
    import numpy as np
    root=Path('benchmarks/runs/token-matching-v1');dest=Path('benchmarks/results/token-matching-v1')
    if dest.exists():raise FileExistsError(dest)
    summary=json.loads((root/'summary.json').read_text());protocol=summary['protocol']
    recorded=json.loads((root/'protocol.json').read_text())
    assert hashlib.sha256(Path('benchmarks/TOKEN_MATCHING_V1_BRIEF.md').read_bytes()).hexdigest()==recorded['brief_sha256']
    assert {k:v for k,v in recorded.items() if k!='brief_sha256'}==protocol
    challenge=json.loads(Path('benchmarks/challenges/reliability-v1.json').read_text());cases=challenge['cases']
    assert digest(challenge)==summary['challenge_sha256']
    expected={(arm,seed) for arm in protocol['arms'] for seed in protocol['seeds']}
    assert {(r['arm'],r['seed']) for r in summary['runs']}==expected and len(summary['runs'])==len(expected)
    rows=[];archive={}
    for arm,seed in sorted(expected):
        path=root/f'{arm}-{seed}';r=json.loads((path/'result.json').read_text());head=json.loads((path/'head.json').read_text())
        gate=json.loads((path/'gate-and-references.json').read_text())
        assert r['arm']==arm and r['seed']==seed and r['protocol_sha256']==digest(protocol)
        assert digest(head)==r['head_sha256']==gate['head_sha256']
        assert head['encoder_files_sha256']==r['manifest']
        for name,h in r['manifest'].items():assert hashlib.sha256((path/'encoder'/name).read_bytes()).hexdigest()==h
        assert hashlib.sha256((path/'prototypes.npz').read_bytes()).hexdigest()==gate['prototypes_sha256']
        assert len(set(gate['fitting_row_indices']))==77
        with np.load(path/'prototypes.npz',allow_pickle=False) as arrays:
            assert arrays['tokens'].shape==(77,64,384) and arrays['mask'].shape==(77,64)
            assert np.isfinite(arrays['tokens']).all() and arrays['mask'].any(axis=1).all()
        assert r['replay_verified']=={'cases':227,'scorers':2}
        for scorer,metrics in r['scorers'].items():
            by_id={p['id']:p for p in metrics['predictions']}
            assert len(by_id)==len(metrics['predictions'])==len(cases)
            assert set(by_id)=={c['id'] for c in cases}
            official=metrics['official'];p=official['predictions']
            assert len(p)==official['n']==len({v['id'] for v in p})==2880
            assert sum(v['gold']==v['choice'] for v in p)==official['correct']
            for name,m in metrics['slices'].items():
                group=[c for c in cases if c['slice']==name]
                assert m=={'n':len(group),'correct':sum(c['gold']==by_id[c['id']]['choice'] for c in group)}
                for q,t in r['thresholds'].items():
                    accepted=[c for c in group if by_id[c['id']]['familiarity']>=t]
                    assert metrics['gates'][q][name]=={'n':len(group),'accepted':len(accepted),'rejected':len(group)-len(accepted),
                        'accepted_correct':sum(c['gold']==by_id[c['id']]['choice'] for c in accepted)}
        archive[f'{arm}-{seed}.json']=r;archive[f'{arm}-{seed}-head.json']=head
        archive[f'{arm}-{seed}-gate.json']=gate;rows.append(r)
    aggregates={}
    for arm in protocol['arms']:
        group=[r for r in rows if r['arm']==arm]
        for scorer in protocol['serving']:
            acc=[r['scorers'][scorer]['official']['correct']/2880 for r in group]
            dev=[r['scorers'][scorer]['dev_correct']/1001 for r in group]
            aggregates[f'{arm}/{scorer}']={'dev_accuracy_mean':statistics.mean(dev),
                'official_accuracy_mean':statistics.mean(acc),'official_accuracy_range':[min(acc),max(acc)],
                'mean_of_seed_median_ms':statistics.mean(median_ms(r,scorer) for r in group),
                'seed_median_ms':[median_ms(r,scorer) for r in group],
                'mean_of_seed_repeat_median_p95_ms':statistics.mean(statistics.median(t['p95_ms'] for t in r['timing'][scorer]) for r in group),
                'mean_correct_accepted_supported_short':statistics.mean(useful(r,scorer) for r in group),
                'mean_unsupported_accepted':statistics.mean(unsupported(r,scorer) for r in group),
                'mean_clean_correct':statistics.mean(r['scorers'][scorer]['slices']['clean']['correct'] for r in group),
                'mean_typo_correct':statistics.mean(r['scorers'][scorer]['slices']['typo']['correct'] for r in group),
                'mean_contrastive_correct':statistics.mean(r['scorers'][scorer]['slices']['contrastive']['correct'] for r in group)}
    control=aggregates['pooled/pooled_head'];candidate=aggregates['tokens/pooled_head']
    paired_dev=[]
    for seed in protocol['seeds']:
        a=next(r for r in rows if r['arm']=='pooled' and r['seed']==seed)
        b=next(r for r in rows if r['arm']=='tokens' and r['seed']==seed)
        paired_dev.append((b['scorers']['pooled_head']['dev_correct']-a['scorers']['pooled_head']['dev_correct'])/1001)
    thresholds=protocol['targets']
    targets={'dev_mean_gain':candidate['dev_accuracy_mean']-control['dev_accuracy_mean']>=thresholds['mean_dev_gain'],
        'no_seed_dev_loss_over_limit':min(paired_dev)>=-thresholds['max_per_seed_dev_loss'],
        'no_official_mean_regression':candidate['official_accuracy_mean']>=control['official_accuracy_mean'],
        'no_useful_answer_loss':candidate['mean_correct_accepted_supported_short']>=control['mean_correct_accepted_supported_short'],
        'no_extra_unsupported_acceptance':candidate['mean_unsupported_accepted']<=control['mean_unsupported_accepted'],
        'latency_within_limit':candidate['mean_of_seed_median_ms']/control['mean_of_seed_median_ms']<=thresholds['max_primary_latency_ratio'],
        'same_architecture_and_reference_bytes':len({(r['model_parameters'],r['head_parameters'],r['reference_bank_bytes']) for r in rows})==1}
    # Post-run input-budget audit, separate from timed model execution.
    from transformers import AutoTokenizer
    from yus.compression import data
    tokenizer=AutoTokenizer.from_pretrained(str(root/'pooled-87/encoder'),trust_remote_code=False)
    old=json.loads(Path('benchmarks/models/banking77-linear-v1.json').read_text())
    fit,dev,held=data(old)
    dev_replay=json.loads((root/'dev-replay.json').read_text())
    assert dev_replay['dev_rows_sha256']==digest(dev)==summary['dev_rows_sha256']
    assert len(dev_replay['runs'])==len(rows)
    official_gold={r['id']:r['category'] for r in held}
    for r in rows:
        reproduced=next(v for v in dev_replay['runs'] if v['arm']==r['arm'] and v['seed']==r['seed'])
        for scorer in protocol['serving']:
            preds=reproduced['predictions'][scorer]
            assert len(preds)==1001==len({p['id'] for p in preds})
            for i,(p,row) in enumerate(zip(preds,dev)):
                assert p['id']==f'original-dev-{i:04d}' and p['text_sha256']==digest(row['text']) and p['gold']==row['category']
            assert sum(p['choice']==p['gold'] for p in preds)==r['scorers'][scorer]['dev_correct']
            official=r['scorers'][scorer]['official']['predictions']
            assert {p['id']:p['gold'] for p in official}==official_gold
        head=archive[f"{r['arm']}-{r['seed']}-head.json"]
        gate=archive[f"{r['arm']}-{r['seed']}-gate.json"]
        assert all(fit[ix]['category']==c for ix,c in zip(gate['fitting_row_indices'],head['classes']))
    archive['dev-replay.json']=dev_replay
    prefix=old['query_instruction']+'\n';budgets={}
    for name,group in [('fit',fit),('dev',dev),('official',held),('challenge',cases)]:
        lengths=[];content_lengths=[]
        for start in range(0,len(group),128):
            batch=tokenizer([prefix+r['text'] for r in group[start:start+128]],truncation=False,
                            return_offsets_mapping=True,return_attention_mask=False,return_token_type_ids=False)
            lengths.extend(len(ids) for ids in batch['input_ids'])
            content_lengths.extend(sum(a>=len(prefix) and b>a for a,b in offsets) for offsets in batch['offset_mapping'])
        budgets[name]={'n':len(group),'encoder_budget_exceeded':sum(n>256 for n in lengths),
            'content_scoring_budget_exceeded_before_reader_truncation':sum(n>64 for n in content_lengths),
            'max_original_input_tokens':max(lengths)}
    result={'protocol':protocol,'aggregates':aggregates,'primary_targets':targets,
        'all_primary_targets_pass':all(targets.values()),'paired_primary_dev_gains':paired_dev,
        'model_parameters':rows[0]['model_parameters'],'head_parameters':rows[0]['head_parameters'],
        'reference_bank_bytes':rows[0]['reference_bank_bytes'],'prototype_tensor_bytes':rows[0]['prototype_tensor_bytes'],
        'run_identity':summary,'brief_sha256':recorded['brief_sha256'],'input_budget_audit':budgets,
        'audit':'All case IDs, correctness and gates recomputed; encoder/head/prototype hashes verified; six checkpoints replayed through both scorers on challenge and development.',
        'limitations':['Inspected evaluation data and provisional challenge labels; no fresh final generalization claim.',
            'Three seeds reuse identical cases; seed ranges are not confidence intervals.',
            'Timing is mean of per-seed median-of-repeat medians; same 77 clean requests; no startup or peak-memory study.',
            'Shared pooled-vector rejection detector; token matching is not independently validated unknown detection.',
            'Custom mean-MaxSim ablation, not full FastFit; one medoid per class may limit retrieval accuracy.']}
    dest.mkdir()
    for name,value in archive.items():write_new(dest/name,value)
    write_new(dest/'protocol.json',recorded)
    write_new('benchmarks/results/token-matching-v1-summary.json',result)
    print(json.dumps({k:v for k,v in result.items() if k in ['aggregates','primary_targets','all_primary_targets_pass']},indent=2))


if __name__=='__main__':main()
