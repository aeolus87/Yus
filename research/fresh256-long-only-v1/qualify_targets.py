"""Compile independently reviewed targets and audit requests; tokenizer only."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SNAPSHOT = Path.home()/'.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
    with Path(p).open('x') as f: json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')


def main():
    plan=read(OUT/'request-token-manifest.json');approval=read(OUT/'request-token-execution-review.json')
    if (approval['status']!='approved_request_token_audit_only' or approval['script_sha256']!=sha(Path(__file__)) or
        approval['manifest_sha256']!=sha(OUT/'request-token-manifest.json')):
        raise ValueError('Exact tokenizer-only approval required')
    for p,h in plan['files_sha256'].items():
        if sha(ROOT/p)!=h:raise ValueError('Input changed: '+p)
    for p,h in plan['tokenizer_files_sha256'].items():
        if sha(SNAPSHOT/p)!=h:raise ValueError('Tokenizer changed')
    if {k:importlib.metadata.version(k) for k in plan['packages']}!=plan['packages']:raise ValueError('Package drift')
    peer=read(OUT/'target-review.json')
    if peer['status']!='approved_provisional_targets_for_token_audit':raise ValueError('Semantic targets not approved')
    packet=read(OUT/'reviewer-packet-01.json');mapping=read(OUT/'custodian-mapping.json')
    refs=[read(OUT/name) for name in ['reference-a-01.json','reference-b-01.json']]
    judgments=[{r['id']:r for r in ref['judgments']} for ref in refs]
    cases={c['id']:c for c in packet['cases']};menus={m['id']:m for m in packet['menus']}
    maps={m['opaque_menu_id']:m for m in mapping['menus']}
    if len(cases)!=64 or any(set(j)!=set(cases) for j in judgments):raise ValueError('All64 independently reviewed cases required')
    from transformers import AutoTokenizer
    t=AutoTokenizer.from_pretrained(SNAPSHOT,local_files_only=True)
    parts={s:[] for s in ['calibration','development','heldout','mechanism']};audit=[];seen={};failures=[]
    for cid,c in cases.items():
        a,b=(j[cid] for j in judgments)
        if (a['judgment'],sorted(a['complete_valid_option_ids']))!=(b['judgment'],sorted(b['complete_valid_option_ids'])):
            raise ValueError('Unadjudicated independent-reference difference')
        if a['judgment'] not in ['supported','known_none']:raise ValueError('Undetermined target cannot be known-none')
        m=menus[c['menu_id']];provenance=maps[c['menu_id']]
        part='mechanism' if provenance['cohort']=='short' else provenance['split']
        options=[{'id':o['id'],'text':o['text']} for o in m['options']];valid=sorted(a['complete_valid_option_ids'])
        if len(set(valid))!=len(valid) or not set(valid)<={o['id'] for o in options} or bool(valid)!=(a['judgment']=='supported'):
            raise ValueError('Complete reference set malformed')
        ids=t(c['request'],add_special_tokens=True,truncation=False)['input_ids']
        if ids!=t(c['request'],add_special_tokens=True,truncation=False)['input_ids']:raise ValueError('Request encoding unstable')
        canonical=' '.join(unicodedata.normalize('NFKC',c['request']).casefold().split())
        if canonical in seen:failures.append({'id':cid,'reason':'duplicate_request','other':seen[canonical]})
        seen[canonical]=cid
        if len(ids)>128 or len(c['request'])>2048:failures.append({'id':cid,'reason':'request_overflow'})
        audit.append({'id':cid,'partition':part,'tokens_with_special':len(ids),'characters':len(c['request']),
                      'token_ids_sha256':hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest(),
                      'unknown_tokens':ids.count(t.unk_token_id)})
        parts[part].append({'id':cid,'menu_id':c['menu_id'],'family':provenance['family'],'request':c['request'],
                            'options':options,'valid_option_ids':valid})
    counts={}
    for part,rows in parts.items():
        rows.sort(key=lambda c:c['id']);by_menu={}
        for c in rows:by_menu.setdefault(c['menu_id'],[]).append(c)
        for mid,values in by_menu.items():
            if len(values)!=8 or sum(bool(c['valid_option_ids']) for c in values)!=4:
                failures.append({'menu':mid,'reason':'not_exact4supported4none'})
        counts[part]={'cases':len(rows),'supported':sum(bool(c['valid_option_ids']) for c in rows),'known_none':sum(not c['valid_option_ids'] for c in rows),'menus':len(by_menu)}
    expected={'calibration':16,'development':16,'heldout':24,'mechanism':8}
    if any(counts[k]['cases']!=v for k,v in expected.items()):failures.append({'reason':'partition_counts'})
    write(OUT/'request-token-audit.json',{'status':'passed' if not failures else 'failed','rows':audit,'counts':counts,'failures':failures,
         'packages':plan['packages'],'tokenizer_files_sha256':plan['tokenizer_files_sha256'],
         'script_sha256':sha(Path(__file__)),'no_model_loaded':True})
    if failures:raise ValueError('Request qualification failed; preserve original attempts')
    for part,rows in parts.items():write(OUT/('targets-'+part+'.json'),{'annotation_status':'AI-reviewed-provisional','cases':rows})
    cal=parts['calibration'];base_case=cal[0];alternate=next(c for c in cal if c['menu_id']!=base_case['menu_id'])
    write(OUT/'phase1-calibration-cost-fixture.json',{'request':base_case['request'],'base':base_case['options'],'alternate':alternate['options'],
          'source_case_ids':[base_case['id'],alternate['id']],'selection':'Lexicographically first calibration case and first other calibration menu; selected before scores; two-option timing only.'})
    files=[OUT/('targets-'+p+'.json') for p in parts]+[OUT/n for n in ['request-token-audit.json','target-review.json','protocol.json','reference-seal-01.json','phase1-calibration-cost-fixture.json']]
    write(OUT/'target-seal.json',{'status':'qualified_provisional_ai_targets_for_phase1_harness_review','counts':counts,
          'files_sha256':{str(p.relative_to(ROOT)):sha(p) for p in files},'request_token_audit_sha256':sha(OUT/'request-token-audit.json'),
          'no_scores_seen':True,'no_model_loaded':True,'scope':'Post-source exploratory pilot, not confirmatory or human gold. Heldout target file compiled for sealing; never provided to phase1 encoder.'})
    print(json.dumps({'counts':counts,'token_audit':'passed','no_model_loaded':True},indent=2))

if __name__=='__main__':main()
