"""Experimental nearest-example gate; thresholds use development inputs only."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import time
import urllib.request
from pathlib import Path

from .benchmark import digest, percentile, write_new
from .challenge import load, synchronize
from .train_linear import canonical, probabilities


def familiarity(features, references):
    """Maximum cosine similarity for unit vectors; chunk to bound temporary memory."""
    import numpy as np
    features, references = np.asarray(features), np.asarray(references)
    if features.ndim != 2 or references.ndim != 2 or not len(references) or features.shape[1] != references.shape[1]:
        raise ValueError('Expected compatible nonempty reference matrix')
    if not np.isfinite(features).all() or not np.isfinite(references).all():
        raise ValueError('Nonfinite embeddings')
    return np.concatenate([(features[i:i+64] @ references.T).max(axis=1) for i in range(0,len(features),64)]) if len(features) else np.array([])


def main():
    import numpy as np
    from threadpoolctl import threadpool_limits
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='mps', choices=['cpu','mps','cuda'])
    parser.add_argument('--output', required=True)
    a = parser.parse_args()
    if Path(a.output).exists():
        raise FileExistsError(a.output)
    artifact = json.loads(Path('benchmarks/models/banking77-linear-v1.json').read_text())
    challenge = json.loads(Path('benchmarks/challenges/reliability-v1.json').read_text())
    raw = urllib.request.urlopen(artifact['source']+'train.csv', timeout=60).read()
    if hashlib.sha256(raw).hexdigest() != artifact['training_source_sha256']:
        raise ValueError('Training source hash differs')
    test_raw = urllib.request.urlopen(artifact['source']+'test.csv', timeout=60).read()
    training_report = json.loads(Path('benchmarks/results/banking77-linear-v1.json').read_text())
    if hashlib.sha256(test_raw).hexdigest() != training_report['source_sha256']['test.csv']:
        raise ValueError('Test source hash differs')
    # Only test TEXT is used to reconstruct the original exact-overlap exclusion.
    test_texts = {canonical(r['text']) for r in csv.DictReader(io.StringIO(test_raw.decode()))}
    clean = [r for r in csv.DictReader(io.StringIO(raw.decode())) if canonical(r['text']) not in test_texts]
    fit = [clean[i] for i in artifact['fit_row_indices_after_dedup']]
    dev = [clean[i] for i in artifact['dev_row_indices_after_dedup']]
    if {canonical(r['text']) for r in fit} & {canonical(r['text']) for r in dev}:
        raise ValueError('Fit/calibration overlap')
    model = load(artifact,a.device)
    def encode(rows):
        return model.encode([artifact['query_instruction']+'\n'+r['text'] for r in rows], batch_size=64,
                            normalize_embeddings=True, show_progress_bar=True)
    refs = encode(fit)
    calibration = encode(dev)
    # Two predeclared operating points. Neither is selected using challenge results.
    with threadpool_limits(limits=1):
        scores = familiarity(calibration,refs)
    thresholds = {str(rate):float(np.quantile(scores,rate,method='lower')) for rate in (.01,.05)}
    print(json.dumps({'thresholds_frozen_before_challenge':thresholds}),flush=True)
    predictions = []
    # Warm the complete path before timing batch-one requests.
    with threadpool_limits(limits=1):
        v = encode([challenge['cases'][0]])
        familiarity(v,refs); probabilities(v,artifact); synchronize(a.device)
        for case in challenge['cases']:
            synchronize(a.device); start = time.perf_counter()
            v = model.encode([artifact['query_instruction']+'\n'+case['text']],normalize_embeddings=True)
            p = probabilities(v,artifact)[0]
            score = float(familiarity(v,refs)[0])
            synchronize(a.device)
            predictions.append({'id':case['id'],'choice':artifact['classes'][int(p.argmax())],
                                'familiarity':score,'handler_ms':(time.perf_counter()-start)*1000})
    reports = {}
    for rate,threshold in thresholds.items():
        slices = {}
        for name in sorted({c['slice'] for c in challenge['cases']}):
            rows = [(c,p) for c,p in zip(challenge['cases'],predictions) if c['slice']==name]
            accepted = [(c,p) for c,p in rows if p['familiarity']>=threshold]
            good = sum(c['gold']==p['choice'] for c,p in accepted) if not name.startswith('ood_') else 0
            slices[name] = {'n':len(rows),'accepted':len(accepted),'rejected':len(rows)-len(accepted),
                            'accepted_correct':good,'accepted_wrong':len(accepted)-good,
                            'correct_and_accepted_fraction':good/len(rows)}
        reports[rate] = {'threshold':threshold,'calibration_rejected':int((scores<threshold).sum()),
                         'calibration_n':len(scores),'slices':slices}
    result = {'method':'max cosine to fitting examples; no encoder/head changes',
              'model_sha256':digest(artifact),'challenge_sha256':digest(challenge),
              'reference_n':len(refs),'reference_bytes':refs.nbytes,'device':a.device,
              'operating_points':reports,'predictions':predictions,
              'timing':{'median_ms':percentile([p['handler_ms'] for p in predictions],.5),
                        'p95_ms':percentile([p['handler_ms'] for p in predictions],.95)},
              'limitations':['Inspected AI-authored diagnostic challenge; not fresh independent validation.',
                             'Development rows previously used for classifier selection; no conformal guarantee.',
                             'Known-input calibration only; near-domain unknowns can resemble training examples.',
                             'Reference search uses one BLAS thread; baseline timing used a separate run.']}
    write_new(a.output,result)
    print(json.dumps({k:v for k,v in result.items() if k!='predictions'},indent=2))


if __name__=='__main__':
    main()
