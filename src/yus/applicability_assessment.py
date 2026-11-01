"""Replay native-target versus blind valid-set agreement; never loads a model."""
import hashlib
import json
from pathlib import Path

ROOT=Path('research/applicability-v1')
SOURCE=Path('benchmarks/challenges/applicability-v1-feasibility-source.json')

def load(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def expected(case):
    n=case['source_native']
    if case['source']=='SGD':
        intent=n['selected_turn']['frames'][0]['state']['active_intent']
        result=[i for i,x in enumerate(n['menu']) if x['intent']['name']==intent]
    else:
        if n['correct_answer']=='cannot_answer':return []
        if n['correct_answer'] not in ['tool_call','request_for_info']:raise ValueError('Unmapped native outcome')
        target=n['target_tool'];target=json.loads(target) if isinstance(target,str) else target
        tools=[json.loads(x) if isinstance(x,str) else x for x in n['tools']]
        result=[i for i,x in enumerate(tools) if x['name']==target['name']]
    if len(result)!=1:raise ValueError('Ambiguous native target mapping')
    return result

def assess():
    source=load(SOURCE);packet=load(ROOT/'blind-packet.json');review=load(ROOT/'blind-review.json')
    if review['packet_sha256']!=sha(ROOT/'blind-packet.json'):raise ValueError('Reviewed packet changed')
    cases={c['id']:c for c in source['attempts']};judgments={j['id']:j for j in review['records']}
    if len(cases)!=40 or len(judgments)!=40 or set(cases)!=set(judgments) or {c['id'] for c in packet}!=set(cases):raise ValueError('Exact40 coverage differs')
    for c in packet:
        if c!={'id':c['id'],**cases[c['id']]['runtime']}:raise ValueError('Packet/source differs')
    rows=[]
    for key,c in cases.items():
        j=judgments[key];valid=sorted(j['supported_ids'])
        if len(set(valid))!=len(valid) or any(not isinstance(i,int) or i<0 or i>=len(c['runtime']['actions']) for i in valid):raise ValueError('Invalid positions')
        eligible=j['sufficient_context'] and j['English_scope']=='within' and 'composite_contract' not in j['flags']
        native=expected(c)
        rows.append({'id':key,'source':c['source'],'lineage_group':c['lineage_group'],
                     'native_expected_ids':native,'blind_supported_ids':valid,'eligible':eligible,
                     'unique_routing_eligible':eligible and len(valid)<=1,'matches':native==valid,
                     'sufficient_context':j['sufficient_context'],'English_scope':j['English_scope'],
                     'missing_arguments':j['missing_arguments'],'flags':j['flags'],'review_reason':j['reason']})
    def metrics(values):
        el=[r for r in values if r['eligible']];unique=[r for r in values if r['unique_routing_eligible']]
        return {'attempts':len(values),'eligible':len(el),'eligible_matches':sum(r['matches'] for r in el),
                'eligible_agreement':sum(r['matches'] for r in el)/len(el) if el else None,
                'context_underdetermined':sum(not r['sufficient_context'] for r in values),
                'outside_English':sum(r['English_scope']!='within' for r in values),
                'composite':sum('composite_contract' in r['flags'] for r in values),
                'multiple_valid_eligible':sum(r['eligible'] and len(r['blind_supported_ids'])>1 for r in values),
                'unique_routing_eligible':len(unique),'unique_matches':sum(r['matches'] for r in unique),
                'all_attempt_matches':sum(r['matches'] for r in values)}
    totals=metrics(rows);gates={'context_at_most_4_of_40':totals['context_underdetermined']<=4,
                             'exact_set_agreement_at_least_90_percent':totals['eligible_agreement'] is not None and totals['eligible_agreement']>=.9}
    result={'status':'provisionally_qualified' if all(gates.values()) else 'source_conversion_not_qualified',
            'binding':{'source_sha256':sha(SOURCE),'packet_sha256':sha(ROOT/'blind-packet.json'),'review_sha256':sha(ROOT/'blind-review.json')},
            'totals':totals,'by_source':{s:metrics([r for r in rows if r['source']==s]) for s in sorted({r['source'] for r in rows})},
            'gates':gates,'rows':rows,'interpretation':'Multiple-valid sets remain eligible for pair-target agreement. Unique-only agreement cannot rescue qualification. Eligibility details clarified after blind review; no neural outcomes used.',
            'annotation':'Independent blind AI reviewer plus native comparison/root adjudication; not human gold or deployment accuracy',
            'training_started':False,'protected_confirmation_inspected':False}
    (ROOT/'assessment.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    return result

if __name__=='__main__':
    result=assess();print(json.dumps({'status':result['status'],'totals':result['totals'],'gates':result['gates']}))
