"""Source-bound, procedurally held-out partitions for new adequacy fits."""
import csv
import hashlib
import io
import json
import re
import unicodedata
import urllib.request
from collections import Counter,defaultdict
from pathlib import Path

from .benchmark import digest,write_new

SALT='yus-adequacy-v1'
CLINC_REVISION='828f8093932c8fe6ca7936c3d2e52903b1c523de'


def canonical(text):
    return re.sub(r'\s+',' ',unicodedata.normalize('NFKC',text).casefold()).strip()


def fraction(text):
    return int(hashlib.sha256((SALT+'|'+canonical(text)).encode()).hexdigest()[:16],16)/2**64


def conflict_free(rows):
    labels=defaultdict(set)
    for r in rows:labels[canonical(r['text'])].add(r['category'])
    bad={text for text,classes in labels.items() if len(classes)>1}
    return [r for r in rows if canonical(r['text']) not in bad],len(bad)


def bank_partition(rows):
    result={k:[] for k in ['fit','selection','calibration','lockbox']}
    for r in rows:
        f=fraction(r['text'])
        split='fit' if f<.6 else 'selection' if f<.75 else 'calibration' if f<.85 else 'lockbox'
        result[split].append(r)
    return result


def prepare(destination):
    out=Path(destination);out.mkdir(parents=True,exist_ok=False)
    old=json.loads(Path('benchmarks/models/banking77-linear-v1.json').read_text())
    sources={'banking77':old['source']+'train.csv',
             'clinc150':f'https://raw.githubusercontent.com/clinc/oos-eval/{CLINC_REVISION}/data/data_full.json'}
    raw={k:urllib.request.urlopen(v,timeout=60).read() for k,v in sources.items()}
    if hashlib.sha256(raw['banking77']).hexdigest()!=old['training_source_sha256']:raise ValueError('BANK source changed')
    bank=[dict(r,id=f'banking77-original-train-{i:05d}') for i,r in enumerate(csv.DictReader(io.StringIO(raw['banking77'].decode())))]
    bank,bank_conflicts=conflict_free(bank)
    tasks={'banking77':bank_partition(bank)}
    full=json.loads(raw['clinc150'])
    def items(name):
        return [{'id':f'clinc150-{name}-{i:05d}','text':text,'category':label} for i,(text,label) in enumerate(full[name])]
    fit,conflicts=conflict_free(items('train'))
    original_fit_n=len(fit)
    val=items('val');test=items('test');ood=items('oos_test')
    test_texts={canonical(r['text']) for r in test+ood}
    val=[r for r in val if canonical(r['text']) not in test_texts]
    forbidden={canonical(r['text']) for r in val}|test_texts
    fit=[r for r in fit if canonical(r['text']) not in forbidden]
    tasks['clinc150']={'fit':fit,'selection':[r for r in val if fraction(r['text'])<.5],
                       'calibration':[r for r in val if fraction(r['text'])>=.5],
                       'lockbox':test,'ood_lockbox':ood}
    manifest={'salt':SALT,'canonicalization':'Unicode NFKC, casefold, whitespace collapse',
              'sources':{k:{'url':sources[k],'sha256':hashlib.sha256(v).hexdigest()} for k,v in raw.items()},
              'license':{'banking77':'CC BY 4.0, PolyAI task-specific-datasets',
                         'clinc150':'CC BY 3.0, Larson et al. 2019, clinc/oos-eval'},
              'exclusions':{'bank_conflicting_groups':bank_conflicts,'clinc_train_conflicting_groups':conflicts,
                  'clinc_train_overlapping_rows_removed':original_fit_n-len(fit),
                  'clinc_val_overlapping_test_rows_removed':len(full['val'])-len(val)},'tasks':{}}
    for task,parts in tasks.items():
        path=out/task;path.mkdir()
        classes=sorted({r['category'] for r in parts['fit']})
        if len(classes)!=(77 if task=='banking77' else 150):raise ValueError('Class count changed')
        # No class-coverage repair or movement based on observed outcomes.
        for name in ['selection','calibration','lockbox']:
            if {r['category'] for r in parts[name]}!=set(classes):raise ValueError('Class coverage missing')
        for i,left in enumerate(['fit','selection','calibration','lockbox']):
            for right in ['fit','selection','calibration','lockbox'][i+1:]:
                if {canonical(r['text']) for r in parts[left]}&{canonical(r['text']) for r in parts[right]}:
                    raise ValueError(f'Cross-split text overlap {task} {left} {right}')
        info={'classes':classes,'splits':{}}
        for name,rows in parts.items():
            if len({r['id'] for r in rows})!=len(rows):raise ValueError('Duplicate IDs')
            write_new(path/(name+'.json'),rows)
            info['splits'][name]={'n':len(rows),'rows_sha256':digest(rows),
                'class_counts':dict(Counter(r['category'] for r in rows)),
                'groups':len({canonical(r['text']) for r in rows}),
                'members':[{'id':r['id'],'text_sha256':digest(r['text']),
                            'group_sha256':digest(canonical(r['text'])),'label_sha256':digest(r['category'])} for r in rows]}
        write_new(path/'classes.json',classes)
        manifest['tasks'][task]=info
    write_new(out/'manifest.json',manifest)
    print(json.dumps({'sources':manifest['sources'],'exclusions':manifest['exclusions'],
        'counts':{task:{k:v['n'] for k,v in info['splits'].items()} for task,info in manifest['tasks'].items()}},indent=2))


def partition(root,task,name):
    rows=json.loads((Path(root)/task/(name+'.json')).read_text())
    manifest=json.loads((Path(root)/'manifest.json').read_text())
    frozen=json.loads(Path('benchmarks/adequacy-v1-data-manifest.json').read_text())
    if digest(manifest)!=digest(frozen):raise ValueError('Local manifest differs from committed data freeze')
    if digest(rows)!=manifest['tasks'][task]['splits'][name]['rows_sha256']:raise ValueError('Partition changed')
    return rows


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output-dir',required=True)
    prepare(p.parse_args().output_dir)
