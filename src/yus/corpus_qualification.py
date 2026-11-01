"""Qualify reviewed corpus evidence without loading a model or opening protected tests."""
from collections import Counter
from copy import deepcopy

from .corpus_v2 import ROOT,OUT,read,encode,digest,immutable,canonical

SPLITS=('train','development','calibration','evaluation')
DATA='benchmarks/challenges/applicability-v2-reviewed-corpus.json'
QUAL='research/applicability-v2/qualification.json'


def judgments(path,packet,expected_hash,required_ids=None):
    review=read(path)
    if review.get('packet_sha256')!=expected_hash:raise ValueError('Review packet binding differs')
    rows=review.get('records',[]);by={r['id']:r for r in rows}
    ids=set(packet) if required_ids is None else set(required_ids)
    if len(by)!=len(rows) or set(by)!=ids:raise ValueError('Review exact coverage differs')
    for key,r in by.items():
        valid=r.get('valid_option_ids');offered={o['id'] for o in packet[key]['options']}
        if not isinstance(valid,list) or any(not isinstance(v,str) for v in valid) or len(set(valid))!=len(valid) or not set(valid)<=offered:raise ValueError('Invalid reviewed full action set')
        if r.get('eligibility') not in ('eligible','unclear','non_english') or not isinstance(r.get('reason'),str) or not r['reason'].strip():raise ValueError('Missing semantic judgment/reason')
    return by


def signature(row):
    return (row['eligibility'],tuple(sorted(row['valid_option_ids'])) if row['eligibility']=='eligible' else ())


def assess():
    packet_rows=read(OUT/'blind-packet.json');packet={r['id']:r for r in packet_rows}
    packet_hash=digest((OUT/'blind-packet.json').read_bytes());construction=read(OUT/'construction-final.json');protocol=read(OUT/'protocol.json')
    if construction['packet_sha256']!=packet_hash:raise ValueError('Construction packet changed')
    base=read(OUT/'construction.json');amendment=read(OUT/'protocol-amendment-01.json')
    if base['protocol_sha256']!=digest((OUT/'protocol.json').read_bytes()) or amendment['original_protocol_sha256']!=base['protocol_sha256']:
        raise ValueError('Frozen protocol changed')
    if construction['original_construction_sha256']!=digest((OUT/'construction.json').read_bytes()) or amendment['original_construction_sha256']!=construction['original_construction_sha256']:
        raise ValueError('Original construction changed')
    if construction['amendment_sha256']!=digest((OUT/'protocol-amendment-01.json').read_bytes()):raise ValueError('Amendment changed')
    for item in construction['sources']:
        path=(ROOT/item['path']).resolve()
        allowed=[(ROOT/'research/applicability-v1/source').resolve(),(OUT/'source').resolve()]
        if not any(path.is_relative_to(parent) for parent in allowed):raise ValueError('Source outside pinned input directories')
        if digest(path.read_bytes())!=item['sha256']:raise ValueError('Pinned source changed')
    for name in ['blind-review-a.json','blind-review-b.json']:
        if not read(OUT/name).get('reviewer'):raise ValueError('Named independent reviewers required')
    if read(OUT/'blind-review-a.json')['reviewer']==read(OUT/'blind-review-b.json')['reviewer']:raise ValueError('Distinct independent reviewers required')
    owner_path=ROOT/'benchmarks/challenges/applicability-v2-owner-seed.json';owner=read(owner_path)
    if digest(owner_path.read_bytes())!=construction['owner_seed_sha256']:raise ValueError('Owner seed changed')
    a=judgments(OUT/'blind-review-a.json',packet,packet_hash);b=judgments(OUT/'blind-review-b.json',packet,packet_hash)
    conflicts=[key for key in packet if signature(a[key])!=signature(b[key])]
    expected_disputed=[r for r in packet_rows if r['id'] in set(conflicts)]
    if read(OUT/'adjudication-packet.json')!=expected_disputed:raise ValueError('Adjudication visible packet changed')
    third_path=OUT/'adjudication-review-c.json'
    third=judgments(third_path,packet,packet_hash,conflicts) if third_path.exists() else {}
    if third_path.exists():
        names={read(OUT/name)['reviewer'] for name in ['blind-review-a.json','blind-review-b.json']}
        if not read(third_path).get('reviewer') or read(third_path)['reviewer'] in names:raise ValueError('Adjudicator must be distinct from both reviewers')
    both_eligible=[key for key in packet if a[key]['eligibility']==b[key]['eligibility']=='eligible']
    agreement=sum(signature(a[key])==signature(b[key]) for key in packet)/len(packet)
    eligible_agreement=sum(signature(a[key])==signature(b[key]) for key in both_eligible)/len(both_eligible) if both_eligible else 0
    selected={r['id']:r for r in construction['selected']}
    if len(selected)!=len(construction['selected']) or set(selected)!=set(packet):raise ValueError('Construction coverage differs')
    for key,r in selected.items():
        if packet[key]!={'id':key,'request':r['request'],'options':[{'id':str(i),'text':text} for i,text in enumerate(r['actions'])]}:
            raise ValueError('Visible packet differs from constructed case')
    expected=deepcopy(base);moved=[]
    for r in expected['selected']:
        if r['lineage_group']==amendment['moved_group']:
            if r['split']!='evaluation':raise ValueError('Amendment group was not evaluation-only')
            moved.append(r['id']);r['split']='train'
    if moved!=amendment['moved_ids']:raise ValueError('Amendment coverage differs')
    expected['component_allocation'][amendment['moved_group']]='train'
    expected['counts']=dict(Counter(r['split'] for r in expected['selected']))
    if any(construction.get(key)!=value for key,value in expected.items()) or construction['counts']!=amendment['counts']:
        raise ValueError('Final construction differs from the frozen whole-group amendment')
    cases=[];quarantined=[];decisions=[]
    for c in owner['cases']:
        row=deepcopy(c);component=construction['owner_components'][c['id']]
        row['provenance']['lineage_group']='train:'+digest(component.encode())[:20]
        row['provenance']['api_family_key']=row['provenance']['lineage_group']
        row['annotation_authority']='owner-reviewed';cases.append(row)
    for key,p in packet.items():
        votes=[a[key],b[key]]+([third[key]] if key in third else [])
        counts=Counter(signature(v) for v in votes);winner,count=counts.most_common(1)[0]
        resolved=count>=2;chosen=next(v for v in votes if signature(v)==winner)
        record={'id':key,'resolved':resolved,'review_a':a[key],'review_b':b[key],**({'review_c':third[key]} if key in third else {})}
        decisions.append(record)
        if not resolved or chosen['eligibility']!='eligible':
            quarantined.append({**p,'status':'unresolved' if not resolved else chosen['eligibility'],'evidence':record});continue
        meta=selected[key];group=meta['lineage_group']
        cases.append({**p,'valid_option_ids':chosen['valid_option_ids'],'split':meta['split'],'annotation_authority':'AI-independent-consensus' if key not in conflicts else 'AI-blind-adjudicated-majority',
                      'review_evidence':{'reason':chosen['reason'],'review_a_reason':a[key]['reason'],'review_b_reason':b[key]['reason'],'adjudicated':key in conflicts},
                      'provenance':{'source':meta['source'],'source_unit':meta['source_unit'],'source_record':meta['source_record'],'source_revision':meta['source_revision'],
                                    'lineage_group':group,'api_family_key':group,'paraphrase_group':group,'source_file':meta['source_file'],
                                    'menu_augmented':meta['actions']!=meta['original_actions'],'original_component':meta['component']}})
    parts={s:[c for c in cases if c['split']==s] for s in SPLITS}
    family_counts={s:dict(Counter(c['provenance']['lineage_group'] for c in rows)) for s,rows in parts.items()}
    overlaps=[];seen={}
    for c in cases:
        for kind,value in [('request',canonical(c['request'])),('unit',c['provenance']['source_unit']),('lineage',c['provenance']['lineage_group'])]:
            key=(kind,value)
            if key in seen and seen[key]!=c['split']:overlaps.append({'id':c['id'],'kind':kind})
            seen[key]=c['split']
    floors=protocol['minimum_eligible_cases'];rules=protocol['qualification_rules']
    gates={'independent_exact_set_agreement':agreement>=rules['exact_independent_review_agreement_min'],
           'eligible_exact_set_agreement':eligible_agreement>=rules['exact_independent_review_agreement_min'],
           'all_disagreements_resolved':all(d['resolved'] for d in decisions),'no_known_split_overlap':not overlaps,
           'unique_source_units':len({c['provenance']['source_unit'] for c in cases})==len(cases),
           'unique_normalized_requests':len({canonical(c['request']) for c in cases})==len(cases)}
    verification_path=OUT/'independent-verification.json'
    structural=False
    if verification_path.exists():
        verification=read(verification_path)
        expected_reviews={name:digest((OUT/name).read_bytes()) for name in ['blind-review-a.json','blind-review-b.json','adjudication-review-c.json']}
        structural=verification.get('status')=='verified' and verification.get('construction_sha256')==digest((OUT/'construction-final.json').read_bytes()) and verification.get('packet_sha256')==packet_hash and verification.get('review_files_sha256')==expected_reviews and bool(verification.get('checks')) and all(v is True for v in verification['checks'].values())
    gates['independent_structural_verification']=structural
    for s,rows in parts.items():
        gates[s+'_minimum_cases']=len(rows)>=floors[s]
        gates[s+'_supported_and_none']=any(c['valid_option_ids'] for c in rows) and any(not c['valid_option_ids'] for c in rows)
        gates[s+'_family_diversity']=len(family_counts[s])>=rules['minimum_final_groups_per_split']
        if s!='train':gates[s+'_family_dominance']=bool(rows) and max(family_counts[s].values(),default=0)/len(rows)<=rules['max_heldout_group_share']
    evidence_paths=['blind-packet.json','blind-review-a.json','blind-review-b.json','protocol.json','protocol-amendment-01.json','construction.json','construction-final.json','owner-review-snapshot.json','review-rubric.json','adjudication-packet.json']+(['adjudication-review-c.json'] if third else [])+(['independent-verification.json'] if verification_path.exists() else [])
    evidence={name:digest((OUT/name).read_bytes()) for name in evidence_paths}
    data={'schema_version':2,'language':'en','label_policy':read(ROOT/'research/applicability-v1/owner-labeling-notes.json')['rule'],
          'policy_id':'literal-description-v1','annotation_status':'AI-reviewed-provisional','licenses':owner['licenses'],
          'scope':'Derived source-grounded research corpus, with mixed owner-reviewed seed and provisional independent AI labels. Not an official SGD/When2Call benchmark or fresh human gold.',
          'evidence_sha256':evidence,'cases':cases,'quarantined':quarantined,
          'limits':['All previously reviewed source/API components reserved for training. Known API names, exact description aliases and normalized request links grouped before filtering. Unknown upstream paraphrase lineage cannot be certified absent.',
                    'Single-option source menus may be augmented with verbatim peer descriptions within preassigned family bundles. Each final menu was newly reviewed; native labels were never copied.',
                    'Heldout cases in this construction are When2Call-derived; this does not establish SGD-heldout generalization.','Source convenience sample and AI-only labels limit deployment conclusions. No protected confirmation access or automatic promotion.']}
    assessment={'status':'provisionally_qualified' if all(gates.values()) else 'corpus_not_qualified','dataset_sha256':digest(encode(data)),
                'gates':gates,'independent_exact_agreement':agreement,'both_eligible_exact_agreement':eligible_agreement,
                'review_attempts':len(packet),'initial_review_disagreements':len(conflicts),'conflict_ids':conflicts,
                'counts':{s:len(v) for s,v in parts.items()},'group_counts':{s:len(v) for s,v in family_counts.items()},
                'family_counts':family_counts,'quarantined':len(quarantined),'overlaps':overlaps,'evidence_sha256':evidence,
                'annotation_status':'AI-reviewed-provisional','training_started':False,'protected_confirmation_opened':False,
                'note':'Counts, agreement and family floors are engineering prerequisites, not statistical guarantees; mixed review authority is recorded per case.'}
    return data,assessment,decisions


def main():
    data,assessment,decisions=assess()
    immutable(ROOT/DATA,data);immutable(ROOT/QUAL,assessment);immutable(OUT/'review-decisions.json',decisions)
    print({k:v for k,v in assessment.items() if k in ('status','counts','group_counts','initial_review_disagreements','independent_exact_agreement','both_eligible_exact_agreement','quarantined')})

if __name__=='__main__':main()
