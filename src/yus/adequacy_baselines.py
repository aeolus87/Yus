"""Development-only lexical controls and a separate text-overlap audit."""
import json
from pathlib import Path

from .adequacy_data import partition
from .benchmark import digest,write_new
from .adequacy import PROTOCOL


def vectorizer():
    from sklearn.pipeline import FeatureUnion
    from sklearn.feature_extraction.text import TfidfVectorizer
    return FeatureUnion([
        ('word',TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=50000,sublinear_tf=True)),
        ('char',TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2,max_features=50000,sublinear_tf=True))])


def fit_lexical(task,path):
    import numpy as np
    from sklearn.svm import LinearSVC
    from threadpoolctl import threadpool_limits
    fit=partition(PROTOCOL['data_root'],task,'fit');dev=partition(PROTOCOL['data_root'],task,'selection')
    v=vectorizer();x=v.fit_transform([r['text'] for r in fit]);xd=v.transform([r['text'] for r in dev])
    trials=[];best=None
    with threadpool_limits(limits=4):
        for c in [.1,1,10]:
            model=LinearSVC(C=c,dual='auto',max_iter=5000,random_state=7).fit(x,[r['category'] for r in fit])
            acc=float(np.mean(model.predict(xd)==[r['category'] for r in dev]))
            trials.append({'C':c,'selection_accuracy':acc,'iterations':model.n_iter_})
            if best is None or acc>best[0]:best=acc,c,model
    acc,c,m=best
    path.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(path/'weights.npz',coefficients=m.coef_,intercept=m.intercept_)
    states={name:{'vocabulary_sha256':digest(vec.vocabulary_),'idf_sha256':digest(vec.idf_.tolist())}
            for name,vec in v.transformer_list}
    write_new(path/'model.json',{'classes':m.classes_.tolist(),'C':c,'trials':trials,
                               'vectorizers':states,'feature_count':x.shape[1],'selection_accuracy':acc})
    print(json.dumps({'lexical':task,'selection_accuracy':acc}),flush=True)


def reconstruct_lexical(task,path):
    import numpy as np
    fit=partition(PROTOCOL['data_root'],task,'fit')
    metadata=json.loads((Path(path)/'model.json').read_text())
    v=vectorizer();v.fit([r['text'] for r in fit])
    for name,vec in v.transformer_list:
        if digest(vec.vocabulary_)!=metadata['vectorizers'][name]['vocabulary_sha256'] or digest(vec.idf_.tolist())!=metadata['vectorizers'][name]['idf_sha256']:
            raise ValueError('Lexical state reconstruction differs')
    with np.load(Path(path)/'weights.npz',allow_pickle=False) as a:
        weights=(a['coefficients'].copy(),a['intercept'].copy())
    return v,weights,metadata


def overlap_audit(output):
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from yus.adequacy_data import canonical
    result={}
    for task in PROTOCOL['tasks']:
        fit=partition(PROTOCOL['data_root'],task,'fit')
        other={name:partition(PROTOCOL['data_root'],task,name) for name in ['selection','calibration','lockbox']}
        if task=='clinc150':other['ood_lockbox']=partition(PROTOCOL['data_root'],task,'ood_lockbox')
        # Audit-only binary character-trigram cosine. Never reused by a classifier.
        vec=TfidfVectorizer(analyzer='char',ngram_range=(3,3),binary=True,use_idf=False)
        x=vec.fit_transform([canonical(r['text']) for r in fit])
        result[task]={}
        for split,rows in other.items():
            pairs=[]
            for start in range(0,len(rows),64):
                batch=rows[start:start+64];q=vec.transform([canonical(r['text']) for r in batch])
                sim=(q@x.T).toarray();ix=sim.argmax(axis=1);values=sim[np.arange(len(batch)),ix]
                pairs.extend({'held_id':r['id'],'fit_id':fit[int(i)]['id'],'similarity':float(s)}
                    for r,i,s in zip(batch,ix,values) if s>=.98)
            result[task][split]={'n':len(rows),'nearest_binary_char_trigram_cosine_ge_098':len(pairs),'pairs':pairs}
    write_new(output,{'method':'Audit-only nearest fitting canonical-text binary character-trigram cosine >= .98; not a paraphrase guarantee or partition repair.',
                      'results':result})


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output-dir',required=True);a=p.parse_args()
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=False)
    overlap_audit(out/'near-duplicate-audit.json')
    for task in PROTOCOL['tasks']:fit_lexical(task,out/task)
