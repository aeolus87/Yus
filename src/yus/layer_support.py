"""Development-only layer diagnostic with unscored root-intent reserves."""
import argparse
import gc
import hashlib
import importlib.metadata
import io
import json
import math
import re
import warnings
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from . import adequacy as a
from .adequacy_data import canonical
from .adequacy_evaluate import normalized_scores
from .benchmark import digest, write_new
from .projector_data import ROOT as PREVIOUS, history, partition as prior_partition, read, sha
from .projector_experiment import choices

ROOT = Path('benchmarks/runs/layer-support-v1')
SOURCE = Path('benchmarks/runs/layer-support-v1-source/mtop.zip')
FREEZE = Path('benchmarks/models/layer-support-v1-freeze.json')
BRIEF = Path('benchmarks/LAYER_SUPPORT_V1_BRIEF.md')
ARCHIVE_SHA = '0c086500aed2ed48d3df383c91664b152e4a46e2adef6a635fa16d508ebaec0b'
SPEC = {
    'layers': [1, 3, 6], 'primary': 'original', 'secondary_seeds': [87, 137, 2026],
    'intent_salt': 'yus-layer-support-v1|intent|', 'row_salt': 'yus-layer-support-v1|row|',
    'eligibility_min_pool_groups': 60, 'min_eligible_labels': 33,
    'final_unknown_fraction': .25, 'development_unknown_fraction': .25, 'development_groups': 3,
    'known_split': [.6, .2, .2], 'fit_cap_per_intent': 100, 'unknown_cap_per_intent': 100,
    'min_fit_per_known': 20, 'min_cal_per_known': 8, 'min_dev_per_known': 8,
    'min_cal_total': 200, 'min_unknown_labels_each_set': 8,
    'min_dev_group_labels': 3, 'min_dev_group_rows': 100,
    'nested_rule': 'Known rows exclude all withheld intents anywhere in parse; development unknown rows exclude final and other development-group intents anywhere in parse',
    'duplicate_rule': 'Canonical conflicts quarantined; test-canonical texts excluded from development; collapse within canonical group to smallest source id',
    'classifier': {'C': 1., 'max_iter': 5000, 'features': 'raw layer6', 'nonconvergence': 'stop; no fallback'},
    'instruction': a.instruction('projector'), 'max_tokens': 256, 'batch_size': 64,
    'calibration_quantile': .05, 'quantile_method': 'lower', 'accept': '>=',
    'gate': 'max cosine to same capped known fitting requests, separately at blocks1/3/6',
    'select': 'Original only: useful >= layer6, macro-intent OOD reduction >= .02, >=2/3 groups improve, no group worsens > .01; lowest macro OOD, ties favor layer3; otherwise6',
    'bootstrap_samples': 2000, 'bootstrap_seed': 20261115,
    'intent_resamples': 2000, 'intent_seed': 20261117,
    'calibration_resamples': 1000, 'calibration_seed': 20261116,
    'no_encoder_training': True, 'no_final_scoring': True, 'no_promotion': True,
    'scope': 'New project root-intent development transfer task; not certified absent from encoder pretraining. Secondary encoders previously Bitext-supervised.',
}


def key(value, salt): return hashlib.sha256((salt + value).encode()).hexdigest()


def prepare():
    if sha(SOURCE) != ARCHIVE_SHA: raise ValueError('Archive differs')
    ROOT.mkdir(parents=True, exist_ok=False)
    z = zipfile.ZipFile(io.BytesIO(SOURCE.read_bytes())); allrows = []
    for split in ['train', 'eval', 'test']:
        for index, line in enumerate(z.read('mtop/en/' + split + '.txt').decode().splitlines()):
            v = line.split('\t')
            if len(v) != 8 or not v[1].startswith('IN:'): raise ValueError('Schema differs')
            parsed = ['IN:' + s for s in re.findall(r'\[IN:([^\s\]]+)', v[6])]
            intents = set(parsed)
            if not parsed or parsed[0] != v[1]: raise ValueError('Parse/root mismatch')
            allrows.append({'id': f'mtop-en-{split}-{index:05d}', 'source_split': split,
                            'text': v[3], 'category': v[1], 'intents': sorted(intents)})
    hist, hb = history()
    for name in ['fit', 'selection', 'calibration', 'test_id', 'test_ood']:
        rr = prior_partition(name); hist.update(canonical(r['text']) for r in rr)
        hb[str(PREVIOUS/'data'/(name+'.json'))] = sha(PREVIOUS/'data'/(name+'.json'))
    groups = defaultdict(list)
    for r in allrows: groups[canonical(r['text'])].append(r)
    excluded = []; pool = []; test = []
    for text, rr in groups.items():
        reason = 'historical exact' if text in hist else 'conflicting root labels' if len({r['category'] for r in rr}) != 1 else None
        if reason:
            excluded.extend({'id': r['id'], 'reason': reason} for r in rr); continue
        official_test = [r for r in rr if r['source_split'] == 'test']
        keep = min(official_test or rr, key=lambda r: r['id']).copy()
        # Union parse metadata across duplicate texts conservatively before exclusion.
        keep['intents'] = sorted({c for r in rr for c in r['intents']})
        (test if official_test else pool).append(keep)
        excluded.extend({'id': r['id'], 'reason': 'canonical duplicate or reserved-test overlap'} for r in rr if r['id'] != keep['id'])
    counts = Counter(r['category'] for r in pool)
    labels = sorted([c for c, n in counts.items() if n >= SPEC['eligibility_min_pool_groups']], key=lambda c: key(c, SPEC['intent_salt']))
    nq = math.ceil(len(labels)*.25); final = labels[:nq]; dev = labels[nq:2*nq]; known = sorted(labels[2*nq:])
    devgroups = [dev[i::3] for i in range(3)]; parts = {k: [] for k in ['fit', 'calibration', 'development_id', 'development_ood']}
    discarded = Counter()
    for c in known:
        rr = [r for r in pool if r['category'] == c and not (set(r['intents']) & set(final+dev))]
        discarded['known_nested_withheld'] += counts[c]-len(rr)
        rr.sort(key=lambda r: key(canonical(r['text']), SPEC['row_salt']))
        nf, nc = math.floor(.6*len(rr)), math.floor(.2*len(rr))
        parts['fit'].extend(rr[:min(nf, 100)])
        discarded['fit_cap'] += max(0, nf-100)
        parts['calibration'].extend(rr[nf:nf+nc]); parts['development_id'].extend(rr[nf+nc:])
    for group_index, cc in enumerate(devgroups):
        for c in cc:
            rr = [r for r in pool if r['category'] == c and not (set(r['intents']) & (set(final+dev)-set(cc)))]
            discarded['development_unknown_nested_other_holdout'] += counts[c]-len(rr)
            rr.sort(key=lambda r: key(canonical(r['text']), SPEC['row_salt']))
            parts['development_ood'].extend({**r, 'unknown_group': group_index} for r in rr[:100])
            discarded['unknown_cap'] += max(0, len(rr)-100)
    errors = []
    if len(labels) < SPEC['min_eligible_labels']: errors.append('too few eligible labels')
    if min(len(dev), len(final)) < 8: errors.append('too few withheld labels')
    for name, minimum in [('fit', 20), ('calibration', 8), ('development_id', 8)]:
        got = Counter(r['category'] for r in parts[name])
        if set(got) != set(known) or min(got.values(), default=0) < minimum: errors.append('known coverage: '+name)
    if len(parts['calibration']) < 200: errors.append('too little pooled calibration')
    for i, cc in enumerate(devgroups):
        rr = [r for r in parts['development_ood'] if r['unknown_group'] == i]
        if len(cc) < 3 or len(rr) < 100 or {r['category'] for r in rr} != set(cc): errors.append('development unknown coverage: '+str(i))
    manifest = {'spec': SPEC, 'source': {'url': 'https://dl.fbaipublicfiles.com/mtop/mtop.zip', 'sha256': ARCHIVE_SHA,
        'license': 'CC BY-SA 4.0', 'license_sha256': hashlib.sha256(z.read('mtop/LICENSE.txt')).hexdigest(),
        'english_files': {s: hashlib.sha256(z.read('mtop/en/'+s+'.txt')).hexdigest() for s in ['train','eval','test']}},
        'historical_bindings': hb, 'known_classes': known, 'development_unknown_groups': devgroups, 'final_unknown_classes': final,
        'eligible_label_counts': {c: counts[c] for c in labels}, 'excluded': excluded, 'discarded_counts': dict(discarded),
        'parts': {name: {'n': len(rr), 'sha256': digest(rr), 'class_counts': dict(Counter(r['category'] for r in rr))} for name, rr in parts.items()},
        'reserve': {'official_test_canonical_n': len(test), 'official_test_rows_sha256': digest(test),
                    'final_unknown_pool_n': sum(r['category'] in final for r in pool), 'no_features_or_scores': True},
        'preflight_errors': errors}
    for name, rr in parts.items(): write_new(ROOT/'data'/(name+'.json'), rr)
    write_new(ROOT/'manifest.json', manifest)
    write_new('benchmarks/layer-support-v1-data-manifest.json', manifest)
    print(json.dumps({'eligible_labels': len(labels), 'known': len(known), 'development_unknown_groups': list(map(len, devgroups)),
                      'final_unknown': len(final), 'parts': {k: len(v) for k,v in parts.items()}, 'errors': errors}), flush=True)
    if errors: raise ValueError('Data preflight failed; do not reallocate')


def rows(name):
    if name not in ['fit', 'calibration', 'development_id', 'development_ood']: raise ValueError('Reserved partition prohibited')
    manifest = read(ROOT/'manifest.json')
    if manifest != read('benchmarks/layer-support-v1-data-manifest.json') or manifest['preflight_errors']: raise ValueError('Manifest differs/failed')
    rr = read(ROOT/'data'/(name+'.json'))
    if digest(rr) != manifest['parts'][name]['sha256']: raise ValueError('Data changed')
    return rr


def encoder_jobs():
    jobs = [{'id': 'original', 'weights': None, 'base_artifact_sha256': digest(a.base_artifact())}]
    c = choices()
    for seed in SPEC['secondary_seeds']:
        j = next(j for j in c['jobs'] if j['id'] == 'projected_hybrid-'+str(seed))
        jobs.append({'id': j['id'], 'weights': j['weights'], 'weights_sha256': j['weights_sha256']})
    return jobs


def code_hash():
    names = ['layer_support.py', 'adequacy.py', 'adequacy_data.py', 'adequacy_evaluate.py', 'benchmark.py', 'familiarity.py', 'challenge.py']
    return digest({n: sha(Path(__file__).parent/n) for n in names})


def freeze():
    manifest = read(ROOT/'manifest.json')
    if manifest['spec'] != SPEC or manifest['preflight_errors']: raise ValueError('Data preflight differs')
    write_new(FREEZE, {'spec': SPEC, 'code_sha256': code_hash(), 'brief_sha256': sha(BRIEF),
                      'manifest_sha256': digest(manifest), 'jobs': encoder_jobs(),
                      'packages': {n: importlib.metadata.version(n) for n in ['torch','transformers','sentence-transformers','numpy','scikit-learn']}})


def check():
    f = read(FREEZE)
    if f['spec'] != SPEC or f['code_sha256'] != code_hash() or f['brief_sha256'] != sha(BRIEF) or f['manifest_sha256'] != digest(read(ROOT/'manifest.json')) or f['jobs'] != encoder_jobs():
        raise ValueError('Freeze changed')
    if f['packages'] != {n: importlib.metadata.version(n) for n in f['packages']}: raise ValueError('Packages changed')
    for name in ['fit','calibration','development_id','development_ood']: rows(name)
    return f


def pool_hidden(hidden, mask):
    mask = mask.to(hidden.dtype)
    return (hidden*mask[:,:,None]).sum(dim=1)/mask.sum(dim=1)[:,None]


def features():
    import torch
    f = check(); records = []
    for j in f['jobs']:
        out = ROOT/j['id']; out.mkdir()
        m = a.load(a.base_artifact(), 'mps') if j['weights'] is None else a.restore(j['weights'], 'mps')
        m.eval(); baseline_checked = False; parts = {}; token_audit = {}
        for name in ['fit','calibration','development_id','development_ood']:
            rr = rows(name); cache = a.Cache(m, 'projector', rr); values = {layer: [] for layer in SPEC['layers']}
            lengths = [len(t) for t in m[0].tokenizer([SPEC['instruction']+'\n'+r['text'] for r in rr], truncation=False)['input_ids']]
            token_audit[name] = {'n': len(rr), 'max_tokens': max(lengths), 'over_256': sum(v>256 for v in lengths)}
            with torch.inference_mode():
                for start in range(0,len(rr),64):
                    batch = cache.batch(list(range(start,min(start+64,len(rr)))), 'mps')
                    result = m[0].auto_model(**batch, output_hidden_states=True, return_dict=True)
                    if len(result.hidden_states) != 7: raise ValueError('Expected embedding plus six blocks')
                    pooled = {layer: pool_hidden(result.hidden_states[layer],batch['attention_mask']) for layer in SPEC['layers']}
                    if not baseline_checked:
                        direct = a.raw_forward(m, dict(batch))
                        if not torch.allclose(direct, pooled[6], rtol=0, atol=1e-5): raise ValueError('Layer6 serving pool mismatch')
                        baseline_checked = True
                    for layer in SPEC['layers']: values[layer].append(pooled[layer].cpu().numpy())
            arrays = {str(layer): np.concatenate(v) for layer,v in values.items()}
            if any(v.shape != (len(rr),384) or not np.isfinite(v).all() for v in arrays.values()): raise ValueError('Invalid features')
            path = out/(name+'.npz'); np.savez_compressed(path, **arrays)
            parts[name] = {'rows_sha256': digest(rr), 'features_sha256': sha(path)}
        write_new(out/'features.json', {'job':j,'parts':parts,'token_audit':token_audit,'layer6_pool_matches_serving':baseline_checked})
        records.append({'job_id':j['id'],'features_record_sha256':digest(read(out/'features.json'))})
        print(json.dumps({'encoded_development_only':j['id'],'token_audit':token_audit}),flush=True)
        del m; gc.collect(); torch.mps.empty_cache()
    write_new(ROOT/'features-sealed.json',{'freeze_sha256':digest(f),'records':records,'reserved_features_created':False})


def fit():
    from sklearn.linear_model import LogisticRegression
    from sklearn.exceptions import ConvergenceWarning
    f = check(); fs = read(ROOT/'features-sealed.json'); records = []
    if fs['freeze_sha256'] != digest(f) or [r['job_id'] for r in fs['records']] != [j['id'] for j in f['jobs']]: raise ValueError('Feature coverage differs')
    classes = read(ROOT/'manifest.json')['known_classes']; fitrows = rows('fit')
    for j, sr in zip(f['jobs'], fs['records']):
        out = ROOT/j['id']; fr = read(out/'features.json')
        if digest(fr) != sr['features_record_sha256'] or fr['job'] != j: raise ValueError('Feature record changed')
        cached = {}
        for name in ['fit','calibration']:
            path = out/(name+'.npz')
            if sha(path) != fr['parts'][name]['features_sha256'] or digest(rows(name)) != fr['parts'][name]['rows_sha256']: raise ValueError('Feature binding differs')
            with np.load(path,allow_pickle=False) as v: cached[name] = {str(layer):v[str(layer)].copy() for layer in SPEC['layers']}
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter('always'); h = LogisticRegression(C=1.,max_iter=5000).fit(cached['fit']['6'],[r['category'] for r in fitrows])
        if list(h.classes_) != classes or max(h.n_iter_) >= 5000 or any(issubclass(w.category,ConvergenceWarning) for w in seen): raise ValueError('Head failed convergence/order')
        head = {'classes':classes,'coefficients':h.coef_.tolist(),'intercept':h.intercept_.tolist(),'C':1.,'iterations':h.n_iter_.tolist()}
        cal = {str(layer): normalized_scores(cached['calibration'][str(layer)],cached['fit'][str(layer)]) for layer in SPEC['layers']}
        cp = out/'calibration-scores.npz'; np.savez_compressed(cp, **cal)
        record = {'job_id':j['id'],'head':head,'features_record_sha256':digest(fr),'calibration_scores_sha256':sha(cp),
                  'thresholds':{k:float(np.quantile(v,.05,method='lower')) for k,v in cal.items()},
                  'calibration_accepted':{k:int((v>=np.quantile(v,.05,method='lower')).sum()) for k,v in cal.items()}}
        write_new(out/'head-calibration.json',record); records.append(record)
        print(json.dumps({'head_and_thresholds_sealed':j['id'],'thresholds':record['thresholds']}),flush=True)
    write_new(ROOT/'head-calibration-sealed.json',{'freeze_sha256':digest(f),'features_seal_sha256':digest(fs),'records':records,'development_gate_outcomes_opened':False,'final_opened':False})


def bootstrap(good, accepts_a, accepts_b, labels, seed):
    # One canonical request per row; class-stratified case resampling.
    strata = [np.flatnonzero(np.asarray(labels)==c) for c in sorted(set(labels))]
    difference = accepts_b.astype(float)-accepts_a.astype(float)
    if good is not None: difference *= good
    rng = np.random.default_rng(seed); values = []
    for _ in range(2000):
        ix = np.concatenate([rng.choice(ix,size=len(ix),replace=True) for ix in strata]); values.append(float(difference[ix].mean()))
    return {'difference':float(difference.mean()),'paired_class_stratified_95':np.quantile(values,[.025,.975]).tolist()}


def evaluate():
    f = check(); seal = read(ROOT/'head-calibration-sealed.json'); fs = read(ROOT/'features-sealed.json')
    if seal['freeze_sha256'] != digest(f) or seal['features_seal_sha256'] != digest(fs) or [r['job_id'] for r in seal['records']] != [j['id'] for j in f['jobs']]: raise ValueError('Head seal differs')
    idrows, oodrows = rows('development_id'), rows('development_ood'); allrows = idrows+oodrows; n = len(idrows)
    output = {}; candidates = []
    for j, hr in zip(f['jobs'],seal['records']):
        out = ROOT/j['id']; fr = read(out/'features.json')
        if digest(fr) != hr['features_record_sha256'] or read(out/'head-calibration.json') != hr or digest(fr) != next(r['features_record_sha256'] for r in fs['records'] if r['job_id']==j['id']): raise ValueError('Features/head record changed')
        cached = {}
        for name in ['fit','calibration','development_id','development_ood']:
            path = out/(name+'.npz')
            if sha(path) != fr['parts'][name]['features_sha256'] or digest(rows(name)) != fr['parts'][name]['rows_sha256']: raise ValueError('Feature binding differs')
            with np.load(path,allow_pickle=False) as v: cached[name] = {str(layer):v[str(layer)].copy() for layer in SPEC['layers']}
        if sha(out/'calibration-scores.npz') != hr['calibration_scores_sha256']: raise ValueError('Calibration scores changed')
        raw = np.concatenate([cached['development_id']['6'],cached['development_ood']['6']])
        head = hr['head']; logits = raw@np.asarray(head['coefficients']).T+np.asarray(head['intercept']); ix=logits.argmax(axis=1)
        good = np.asarray([head['classes'][int(k)]==r['category'] for k,r in zip(ix[:n],idrows)])
        scores = {}; accepts = {}; metrics = {}
        for layer in SPEC['layers']:
            k = str(layer); query = np.concatenate([cached['development_id'][k],cached['development_ood'][k]])
            scores[k] = normalized_scores(query,cached['fit'][k]); accepts[k] = scores[k]>=hr['thresholds'][k]
            by_intent = {c:float(accepts[k][n:][np.asarray([r['category']==c for r in oodrows])].mean()) for c in sorted({r['category'] for r in oodrows})}
            by_group = {str(g):float(np.mean([v for c,v in by_intent.items() if c in read(ROOT/'manifest.json')['development_unknown_groups'][g]])) for g in range(3)}
            metrics[k] = {'accuracy':float(good.mean()),'useful':float((good&accepts[k][:n]).mean()),'coverage':float(accepts[k][:n].mean()),
                          'accepted_wrong':float(((~good)&accepts[k][:n]).mean()),'ood_micro':float(accepts[k][n:].mean()),
                          'ood_macro_intent':float(np.mean(list(by_intent.values()))),'by_unknown_intent':by_intent,'by_unknown_group_macro':by_group}
        effects = {str(layer):{'useful':bootstrap(good,accepts['6'][:n],accepts[str(layer)][:n],[r['category'] for r in idrows],SPEC['bootstrap_seed']),
                              'ood_micro':bootstrap(None,accepts['6'][n:],accepts[str(layer)][n:],[r['category'] for r in oodrows],SPEC['bootstrap_seed'])} for layer in [1,3]}
        unknown_labels = sorted({r['category'] for r in oodrows})
        rng = np.random.default_rng(SPEC['intent_seed'])
        sampled_intents = rng.integers(len(unknown_labels),size=(SPEC['intent_resamples'],len(unknown_labels)))
        for layer in [1,3]:
            change = np.asarray([metrics[str(layer)]['by_unknown_intent'][c]-metrics['6']['by_unknown_intent'][c] for c in unknown_labels])
            effects[str(layer)]['ood_macro_intent'] = {'difference':float(change.mean()),
                'paired_intent_cluster_95':np.quantile(change[sampled_intents].mean(axis=1),[.025,.975]).tolist()}
        # Threshold sensitivity only: fitting geometry/weights/development requests fixed.
        with np.load(out/'calibration-scores.npz',allow_pickle=False) as v:
            cal_scores = {str(layer):v[str(layer)].copy() for layer in SPEC['layers']}
        for k, cs in cal_scores.items():
            if float(np.quantile(cs,.05,method='lower')) != hr['thresholds'][k]: raise ValueError('Calibration quantile changed')
        rng = np.random.default_rng(SPEC['calibration_seed']); sensitivity = {str(layer):[] for layer in [1,3]}
        calibration_n = len(rows('calibration'))
        label_masks = [np.asarray([r['category']==c for r in oodrows]) for c in unknown_labels]
        for _ in range(SPEC['calibration_resamples']):
            cal_ix = rng.integers(calibration_n,size=calibration_n); stats = {}
            for k in ['1','3','6']:
                accept = scores[k]>=np.quantile(cal_scores[k][cal_ix],.05,method='lower')
                stats[k] = np.asarray([float((good&accept[:n]).mean()),float(np.mean([accept[n:][mask].mean() for mask in label_masks]))])
            for k in ['1','3']: sensitivity[k].append((stats[k]-stats['6']).tolist())
        for k, values in sensitivity.items():
            effects[k]['calibration_sensitivity'] = {'useful_and_macro_ood_percentiles':np.quantile(values,[.025,.5,.975],axis=0).tolist(),
                'scope':'Conditional threshold resampling, fixed representations/head/requests; not fresh confidence intervals'}
        if j['id']=='original':
            for layer in [1,3]:
                m,b = metrics[str(layer)],metrics['6']; diffs=[m['by_unknown_group_macro'][str(g)]-b['by_unknown_group_macro'][str(g)] for g in range(3)]
                if m['useful']>=b['useful'] and b['ood_macro_intent']-m['ood_macro_intent']>=.02 and sum(d<0 for d in diffs)>=2 and max(diffs)<=.01: candidates.append(layer)
        npz = out/'development-scores.npz'; np.savez_compressed(npz,logits=logits,**{k+'_scores':v for k,v in scores.items()},**{k+'_accepted':v for k,v in accepts.items()})
        result = {'job_id':j['id'],'head_record_sha256':digest(hr),'scores_sha256':sha(npz),'metrics':metrics,'effects_vs_layer6':effects,
                  'predictions':[{'id':r['id'],'text_sha256':digest(r['text']),'group_sha256':digest(canonical(r['text'])),'gold':r['category'],
                                  'choice':head['classes'][int(k)],**{layer+'_accepted':bool(v[i]) for layer,v in accepts.items()}} for i,(r,k) in enumerate(zip(allrows,ix))]}
        write_new(out/'development-result.json',result); output[j['id']]=result
        print(json.dumps({'development_results':j['id'],'metrics':metrics}),flush=True)
    selected = min(candidates,key=lambda l:(output['original']['metrics'][str(l)]['ood_macro_intent'],-l)) if candidates else 6
    write_new(ROOT/'summary.json',{'freeze_sha256':digest(f),'head_calibration_seal_sha256':digest(seal),
        'jobs':{k:{'result_sha256':digest(v),'metrics':v['metrics'],'effects_vs_layer6':v['effects_vs_layer6']} for k,v in output.items()},
        'selected_primary_layer':selected,'eligible_early_layers':candidates,'final_opened':False,'no_promotion':True,'scope':SPEC['scope'],
        'interpretation_limit':'Development selection, not confirmation; intermediate detector still requires layer6 classification and does not truncate encoder.'})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','freeze','features','fit','evaluate']);args=parser.parse_args()
    with threadpool_limits(limits=1): {'prepare':prepare,'freeze':freeze,'features':features,'fit':fit,'evaluate':evaluate}[args.stage]()
