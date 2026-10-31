"""Safe lexical metadata export; preserves the frozen vectorizer and SVC recipe."""
import hashlib
import json
import warnings
from pathlib import Path

from .adequacy import PROTOCOL
from .adequacy_data import partition
from .adequacy_baselines import vectorizer,overlap_audit
from .benchmark import digest,write_new


def state(v):
    return {name:{'vocabulary_sha256':digest({str(k):int(i) for k,i in vec.vocabulary_.items()}),
                  'idf_sha256':digest(vec.idf_.tolist())} for name,vec in v.transformer_list}


def reconstruct(task,path):
    import numpy as np
    fit=partition(PROTOCOL['data_root'],task,'fit');meta=json.loads((Path(path)/'model.json').read_text())
    if digest(fit)!=meta['fit_rows_sha256']:raise ValueError('Lexical fit rows changed')
    v=vectorizer();v.fit([r['text'] for r in fit])
    if state(v)!=meta['vectorizers']:raise ValueError('Lexical state differs')
    p=Path(path)/'weights.npz'
    if hashlib.sha256(p.read_bytes()).hexdigest()!=meta['weights_sha256']:raise ValueError('Lexical weights differ')
    with np.load(p,allow_pickle=False) as a:weights=(a['coefficients'].copy(),a['intercept'].copy())
    return v,weights,meta


def fit_lexical(task,path):
    import numpy as np
    from sklearn.svm import LinearSVC
    from threadpoolctl import threadpool_limits
    fit=partition(PROTOCOL['data_root'],task,'fit');dev=partition(PROTOCOL['data_root'],task,'selection')
    v=vectorizer();x=v.fit_transform([r['text'] for r in fit]);xd=v.transform([r['text'] for r in dev])
    trials=[];best=None
    with threadpool_limits(limits=4):
        for c in [.1,1,10]:
            with warnings.catch_warnings(record=True) as observed:
                warnings.simplefilter('always')
                m=LinearSVC(C=c,dual='auto',max_iter=5000,random_state=7).fit(x,[r['category'] for r in fit])
            acc=float(np.mean(m.predict(xd)==[r['category'] for r in dev]))
            trials.append({'C':c,'selection_accuracy':acc,'iterations':int(m.n_iter_),
                           'warnings':[str(w.message) for w in observed],'converged':int(m.n_iter_)<5000})
            if best is None or acc>best[0]:best=acc,c,m
    acc,c,m=best;path.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(path/'weights.npz',coefficients=m.coef_,intercept=m.intercept_)
    metadata={'classes':[str(s) for s in m.classes_],'C':c,'trials':trials,'vectorizers':state(v),
        'feature_count':x.shape[1],'selection_accuracy':acc,'fit_rows_sha256':digest(fit),
        'selection_rows_sha256':digest(dev),'support_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'weights_sha256':hashlib.sha256((path/'weights.npz').read_bytes()).hexdigest()}
    write_new(path/'model.json',metadata)
    vr,(w,b),_=reconstruct(task,path)
    verification={}
    for name,rows,original in [('fit',fit,x),('selection',dev,xd)]:
        expected=m.decision_function(original);replayed=np.asarray(vr.transform([r['text'] for r in rows])@w.T+b)
        if not np.allclose(expected,replayed,rtol=0,atol=1e-8) or not np.array_equal(expected.argmax(axis=1),replayed.argmax(axis=1)):
            raise ValueError('Lexical reconstruction differs')
        verification[name]={'n':len(rows),'max_abs_score_difference':float(np.max(np.abs(expected-replayed)))}
    write_new(path/'replay.json',verification)
    print(json.dumps({'lexical':task,'selection_accuracy':acc,'reconstruction':verification}),flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output-dir',required=True);a=p.parse_args()
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=False)
    overlap_audit(out/'near-duplicate-audit.json')
    for task in PROTOCOL['tasks']:fit_lexical(task,out/task)
