"""Freeze owner labels and prepare a source-grounded blind corpus review.

No model access, automatic native-label import, or qualification by row count.
"""
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re

from .run_history import History
from .data_review import Reviews
from .runtime import REVISION
from .seed_repair import DATASET

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research/applicability-v2'

def digest(blob):return hashlib.sha256(blob).hexdigest()
def encode(value):return (json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode()
def read(path):return json.loads(Path(path).read_text())
def canonical(text):
    import unicodedata
    return ' '.join(unicodedata.normalize('NFKC',text).casefold().split())
def immutable(path,value):
    raw=encode(value);path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_bytes()!=raw:raise ValueError(f'Frozen artifact differs: {path.name}')
    else:path.write_bytes(raw)
    return digest(raw)
def tool(value):return json.loads(value) if isinstance(value,str) else value

class Groups:
    def __init__(self):self.parents={}
    def find(self,key):
        self.parents.setdefault(key,key)
        if self.parents[key]!=key:self.parents[key]=self.find(self.parents[key])
        return self.parents[key]
    def union(self,a,b):
        a,b=self.find(a),self.find(b)
        if a!=b:self.parents[max(a,b)]=min(a,b)

def freeze_owner():
    reviews=Reviews(History());export=reviews.export();listing=reviews.listing()
    if listing['reviewed']!=listing['total'] or listing['unsure']:raise ValueError('Owner seed review incomplete')
    raw=(ROOT/DATASET).read_bytes()
    if export['dataset_sha256']!=digest(raw):raise ValueError('Review/data version differs')
    seed=json.loads(raw);policy=read(ROOT/'research/applicability-v1/owner-labeling-notes.json')
    latest={r['case_id']:r for r in export['latest_reviews']}
    if set(latest)!={c['id'] for c in seed['cases']}:raise ValueError('Owner review coverage differs')
    snapshot_hash=immutable(OUT/'owner-review-snapshot.json',export)
    for c in seed['cases']:
        v=latest[c['id']]
        c['original_ai_valid_option_ids']=c['valid_option_ids']
        c['valid_option_ids']=v['selected_ids'];c['annotation_authority']='owner-reviewed'
        c['owner_review']={k:v[k] for k in ['revision','recorded_at','note','ai_label_seen','reviewer']}
        c['split']='train'
    seed.update(label_policy=policy['rule'],policy_id=policy['policy_id'],annotation_status='human-reviewed',
                scope='Owner-reviewed seed, reserved for training only; not fresh heldout evidence or corpus qualification.',
                owner_review_snapshot_sha256=snapshot_hash,policy_sha256=digest(encode(policy)))
    immutable(ROOT/'benchmarks/challenges/applicability-v2-owner-seed.json',seed)
    return seed

def prepare():
    owner=freeze_owner();groups=Groups();all_rows=[];manifest=[]
    old_source=read(ROOT/'benchmarks/challenges/applicability-v1-feasibility-source.json')
    archive=read(ROOT/'research/applicability-v1/selector-v2-archive/applicability-v1-feasibility-source.json')
    old_source['attempts']+=archive['attempts']
    inspected={r['source_unit'] for r in old_source['attempts']}
    schemas={s['service_name']:s for s in read(ROOT/'research/applicability-v1/source/sgd-schema.json')}
    def api_key(name):return 'api:'+re.sub(r'[^a-z0-9]','',name.casefold())
    def service_group(service):return 'sgd-domain:'+service.rsplit('_',1)[0].casefold()
    def link_api(unit,tools):
        for t in tools:
            groups.union(unit,api_key(t['name']))
            groups.union(unit,'description:'+canonical(t['description']))
            match=re.match(r'^([A-Za-z]+)_\d+[_\.]',t['name'])
            if match:groups.union(unit,'sgd-domain:'+match[1].casefold())
    # Group every native descendant before mechanical or semantic filtering.
    manifests=read(ROOT/'research/applicability-v1/source/manifest.json')+read(OUT/'source/manifest.json')
    for item in manifests:
        path=ROOT/item['path']
        if digest(path.read_bytes())!=item['sha256']:raise ValueError('Pinned source changed: '+item['path'])
        manifest.append(item)
    rows=[json.loads(line) for line in (ROOT/'research/applicability-v1/source/when2call-test.jsonl').read_text().splitlines()]
    for r in rows:
        unit='when2call:'+r['source_id'];original=[tool(t) for t in r.get('orig_tools',r['tools'])];link_api(unit,original)
        offered=[tool(t) for t in r['tools']]
        all_rows.append({'source':'When2Call','source_unit':unit,'request':r['question'],'actions':[t['description'] for t in offered],
                         'source_record':r['uuid'],'source_revision':'0582f7749df63a96fdc3070932e83e72396ace53',
                         'native':{'correct_answer':r['correct_answer'],'target_tool':r['target_tool'],'menu_names':[t['name'] for t in offered]},
                         'source_file':'research/applicability-v1/source/when2call-test.jsonl'})
    sft_path=OUT/'source/when2call-train-sft.jsonl'
    for index,line in enumerate(sft_path.read_text().splitlines()):
        r=json.loads(line);tools=[tool(t) for t in r['tools']];unit='when2call-sft:'+str(index)
        link_api(unit,tools)
        users=[m for m in r['messages'] if m['role']=='user']
        if len(users)!=1 or not isinstance(users[0]['content'],str):continue
        all_rows.append({'source':'When2Call','source_unit':unit,'request':users[0]['content'],'actions':[t['description'] for t in tools],
                         'source_record':str(index),'source_revision':'0582f7749df63a96fdc3070932e83e72396ace53',
                         'native':{'assistant_messages':[m for m in r['messages'] if m['role']=='assistant'],'menu_names':[t['name'] for t in tools]},
                         'source_file':str(sft_path.relative_to(ROOT))})
    for file in sorted([*(ROOT/'research/applicability-v1/source').glob('sgd-dialogues_*.json'),*(OUT/'source').glob('sgd-dialogues_*.json')]):
        for d in read(file):
            index,t=next((i,t) for i,t in enumerate(d['turns']) if t['speaker']=='USER')
            frames=t['frames'];unit='sgd:'+d['dialogue_id']
            for f in frames:
                service=f['service'];groups.union(unit,service_group(service))
                link_api(unit,[{'name':service+'_'+intent['name'],'description':intent['description']} for intent in schemas[service]['intents']])
            if len(frames)!=1:continue
            f=frames[0]
            if not any(a.get('act')=='INFORM_INTENT' and f['state']['active_intent'] in a.get('values',[]) for a in f.get('actions',[])):continue
            intents=schemas[f['service']]['intents']
            all_rows.append({'source':'SGD','source_unit':unit,'request':t['utterance'],'actions':[i['description'] for i in intents],
                             'source_record':d['dialogue_id'],'source_revision':'e852981ae34990f4358979625854259302feaa78',
                             'native':{'active_intent':f['state']['active_intent'],'menu_names':[i['name'] for i in intents]},
                             'source_file':str(file.relative_to(ROOT)),'source_turn_index':index})
    # Exact normalized request descendants are indivisible, even under different APIs.
    for r in all_rows:groups.union(r['source_unit'],'request:'+canonical(r['request']))
    for old in old_source['attempts']:
        if old['source']=='SGD':groups.union(old['source_unit'],service_group(old['source_native']['selected_turn']['frames'][0]['service']))
    for c in owner['cases']:groups.union(c['provenance']['source_unit'],'request:'+canonical(c['request']))
    locked={groups.find(unit) for unit in inspected}
    from transformers import AutoTokenizer
    snapshot=Path.home()/'.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots'/REVISION
    tokenizer=AutoTokenizer.from_pretrained(snapshot,local_files_only=True)
    pool={};excluded=Counter()
    for r in all_rows:
        if r['source_unit'] in inspected:excluded['already_inspected']+=1;continue
        texts=[r['request']]+r['actions']
        if not 1<=len(r['actions'])<=8 or any(not t or len(t)>2048 for t in texts):excluded['shape']+=1;continue
        if len(set(map(canonical,r['actions'])))!=len(r['actions']):excluded['duplicate_action']+=1;continue
        lengths=list(map(len,tokenizer(texts,truncation=False)['input_ids']))
        role=list(map(len,tokenizer(['request: '+texts[0]]+['action: '+t for t in texts[1:]],truncation=False)['input_ids']))
        if lengths[0]>128 or max(lengths[1:])>48 or max(role)>256:excluded['token_limits']+=1;continue
        if r['source_unit'] in pool and (len(pool[r['source_unit']]['actions'])>=2 or len(r['actions'])<2):continue
        r['component']=groups.find(r['source_unit']);pool[r['source_unit']]=r
    components=defaultdict(list)
    for r in pool.values():components[r['component']].append(r)
    summary={'mechanical_units':len(pool),'training_locked_units':sum(len(v) for k,v in components.items() if k in locked),
             'unseen_group_units':sum(len(v) for k,v in components.items() if k not in locked),'unseen_groups':len([k for k in components if k not in locked]),'excluded':dict(excluded)}
    print(json.dumps(summary))
    return owner,groups,locked,components,manifest,summary

def packets():
    owner,groups,locked,components,manifest,summary=prepare()
    protocol={'version':2,'policy_id':'literal-description-v1','seed':87,'new_attempt_targets':{'train':100,'development':80,'calibration':100,'evaluation':170},
              'minimum_eligible_cases':{'train':100,'development':40,'calibration':60,'evaluation':100},
              'qualification_rules':{'exact_independent_review_agreement_min':0.9,'minimum_final_groups_per_split':5,'max_heldout_group_share':0.5},
              'sampling':'Stable SHA256 order; pre-review component allocation and round-robin within split. One exact normalized request per corpus. No model scores or semantic outcomes used.',
              'menu_construction':'Preserve native menus with 2–8 options. For one-option sources, add up to three distinct exact native descriptions from a fixed bundle of up to four previously uninspected API components. Bundle all peer components BEFORE allocation. Never invent action text. Re-review the final menu; never inherit native labels.',
              'review':'Two independent blind AI reviews of every attempted case under owner literal-description-v1. No source labels or split assignments visible. Disagreements are retained and require adjudication, not deletion to improve agreement.',
              'limits':['Provisional AI labels outside owner seed; no human-gold or statistical power claim.','Configured floors and family controls are engineering prerequisites, not population guarantees.','No automatic training or promotion. Protected confirmation is not accessed.']}
    immutable(OUT/'protocol.json',protocol)
    unseen=sorted([k for k in components if k not in locked],key=lambda k:digest(k.encode()))
    bundles=[]
    for start in range(0,len(unseen),4):
        members=unseen[start:start+4];key='bundle:'+digest(encode(members))[:20]
        rows=[r for member in members for r in components[member]]
        descriptions=sorted({text for r in rows for text in r['actions']},key=lambda t:digest(t.encode()))
        if len(descriptions)<2:continue
        bundles.append((key,members,rows,descriptions))
    targets=protocol['new_attempt_targets'];assigned=defaultdict(list);sizes=Counter();alloc={}
    # Largest groups first, hash tie-break. Allocation uses candidate capacity only.
    for key,members,rows,descriptions in sorted(bundles,key=lambda b:(-len({canonical(r['request']) for r in b[2]}),digest(b[0].encode()))):
        split=min(('development','calibration','evaluation'),key=lambda s:sizes[s]/targets[s])
        assigned[split].append((key,members,rows,descriptions));sizes[split]+=len({canonical(r['request']) for r in rows});alloc[key]=split
    for member in sorted(locked):
        if member in components:
            rows=components[member];descriptions=sorted({t for r in rows for t in r['actions']},key=lambda t:digest(t.encode()))
            if len(descriptions)>=2:assigned['train'].append(('train:'+digest(member.encode())[:20],[member],rows,descriptions))
    old=read(ROOT/'benchmarks/challenges/applicability-v1-feasibility-source.json')['attempts']+read(ROOT/'research/applicability-v1/selector-v2-archive/applicability-v1-feasibility-source.json')['attempts']
    used={canonical(r['runtime']['request']) for r in old}|{canonical(c['request']) for c in owner['cases']}
    selected=[]
    for split in targets:
        queues=[]
        for key,members,rows,descriptions in assigned[split]:
            queue=[]
            for r in sorted(rows,key=lambda r:digest(r['source_unit'].encode())):
                actions=list(r['actions'])
                if len(actions)==1:
                    choices=[t for t in descriptions if canonical(t)!=canonical(actions[0])]
                    actions+=sorted(choices,key=lambda t:digest((r['source_unit']+t).encode()))[:3]
                if len(actions)<2:continue
                case_id=digest(('corpus-v2:'+r['source_unit']).encode())[:20]
                queue.append({**r,'id':case_id,'actions':actions,'original_actions':r['actions'],'split':split,'lineage_group':key,'component_members':members})
            queues.append(queue)
        count=0
        while any(queues) and count<targets[split]:
            for queue in queues:
                while queue and canonical(queue[0]['request']) in used:queue.pop(0)
                if queue and count<targets[split]:
                    r=queue.pop(0);selected.append(r);used.add(canonical(r['request']));count+=1
        if count<targets[split]:raise ValueError(f'Insufficient unique mechanical candidates for {split}: {count}/{targets[split]}')
    packet=[{'id':r['id'],'request':r['request'],'options':[{'id':str(i),'text':text} for i,text in enumerate(r['actions'])]} for r in selected]
    packet.sort(key=lambda r:digest(r['id'].encode()))
    immutable(OUT/'blind-packet.json',packet)
    immutable(OUT/'construction.json',{'protocol_sha256':digest(encode(protocol)),'owner_seed_sha256':digest((ROOT/'benchmarks/challenges/applicability-v2-owner-seed.json').read_bytes()),'packet_sha256':digest(encode(packet)),'sources':manifest,'pool_summary':summary,'component_allocation':alloc,'selected':selected,'counts':dict(Counter(r['split'] for r in selected)),'augmented_menus':sum(r['actions']!=r['original_actions'] for r in selected)})
    print(json.dumps({'blind_review_attempts':len(packet),'split_attempts':dict(Counter(r['split'] for r in selected)),'packet_sha256':digest(encode(packet))}))

if __name__=='__main__':packets()


def amend_training_diversity():
    """Preserve the initial design and bind a pre-semantic-result whole-group move."""
    if (OUT/'blind-review-a.json').exists() or (OUT/'blind-review-b.json').exists():
        if not (OUT/'construction-final.json').exists():raise ValueError('Cannot amend after semantic review results exist')
        return read(OUT/'construction-final.json')
    owner,groups,_,_,_,_=prepare()
    base=read(OUT/'construction.json');final=deepcopy(base)
    candidates={r['lineage_group'] for r in base['selected'] if r['split']=='evaluation'}
    chosen=min(candidates,key=lambda k:digest(k.encode()))
    moved=[r['id'] for r in base['selected'] if r['lineage_group']==chosen]
    for r in final['selected']:
        if r['lineage_group']==chosen:r['split']='train'
    final['component_allocation'][chosen]='train'
    final['owner_components']={c['id']:groups.find(c['provenance']['source_unit']) for c in owner['cases']}
    final['counts']=dict(Counter(r['split'] for r in final['selected']))
    amendment={'reason':'Structural audit found only four training components, below the predeclared five-group floor. Move one entire hash-chosen evaluation bundle into training before any semantic review outputs exist; keep the blind packet unchanged.',
               'original_construction_sha256':digest((OUT/'construction.json').read_bytes()),'original_protocol_sha256':digest((OUT/'protocol.json').read_bytes()),
               'packet_sha256':base['packet_sha256'],'moved_group':chosen,'moved_ids':moved,'counts':final['counts'],
               'semantic_outputs_opened':False,'minimum_cases_or_family_gate_relaxed':False}
    final['amendment_sha256']=immutable(OUT/'protocol-amendment-01.json',amendment)
    final['original_construction_sha256']=amendment['original_construction_sha256']
    immutable(OUT/'construction-final.json',final)
    print(json.dumps({'amended_counts':final['counts'],'moved_cases':len(moved)}))
    return final
