"""Bounded training-only discovery. No tokenizer, model, or label selection."""
import hashlib,json,pathlib,random,urllib.request,collections
P=pathlib.Path(__file__).parent
REV='0582f7749df63a96fdc3070932e83e72396ace53'
URL=f'https://huggingface.co/datasets/nvidia/When2Call/resolve/{REV}/train/when2call_train_sft.jsonl'
plan={'seed':87,'population_declared':15000,'sample_size':24,'indices':sorted(random.Random(87).sample(range(15000),24)),'selection':'uniform row indices without replacement, before inspecting content','semantic_review_cap':6,'constraints':'native menu 2–8; each raw tool and user text <=2048 chars; exactly one user followed by one assistant; normalized duplicate tools excluded; token fit not yet measured','role':'training discovery only; not fresh confirmation'}
plan_path=P/'when2call-sampling-plan.json'
if plan_path.exists(): assert json.loads(plan_path.read_text())==plan
else: plan_path.write_text(json.dumps(plan,indent=2)+'\n')
selected={}; digest=hashlib.sha256(); count=0
with urllib.request.urlopen(URL,timeout=60) as f:
 for i,line in enumerate(f):
  digest.update(line);count+=1
  if i in plan['indices']: selected[i]=json.loads(line)
assert count==15000 and len(selected)==24
import unicodedata
attempts=[]; packet=[]; native=[]
for i,row in selected.items():
 reasons=[]; tools=row['tools']; messages=row['messages'];users=[m for m in messages if m['role']=='user']
 if not 2<=len(tools)<=8: reasons.append('menu_count')
 if [m['role'] for m in messages]!=['user','assistant']: reasons.append('context_shape')
 if any(len(t)>2048 for t in tools) or any(len(m['content'])>2048 for m in users): reasons.append('character_limit')
 norm=[' '.join(unicodedata.normalize('NFKC',t).casefold().split()) for t in tools]
 if len(norm)!=len(set(norm)): reasons.append('duplicate_text')
 ident=f'w2c_train_{i}'
 attempts.append({'id':ident,'row_index':i,'tool_count':len(tools),'structural_reasons':reasons,'review_selected':not reasons and len(packet)<6})
 if not reasons and len(packet)<6:
  packet.append({'id':ident,'input':{'request':users[0]['content'],'options':[{'id':f'option_{j}','text':t} for j,t in enumerate(tools)]}})
  native.append({'id':ident,'native_assistant':messages[-1]})
(P/'when2call-attempts.json').write_text(json.dumps({'source_revision':REV,'source_sha256':digest.hexdigest(),'source_rows':count,'sample_rows':24,'attempts':attempts,'token_fit':'not measured; no tokenizer calls','components':'not qualified; full source lineage unavailable in SFT schema'},indent=2)+'\n')
(P/'when2call-blind-inputs.json').write_text(json.dumps(packet,indent=2)+'\n')
(P/'when2call-native-targets.json').write_text(json.dumps(native,indent=2)+'\n')
print(json.dumps({'sampled':24,'structural_pass':sum(not a['structural_reasons'] for a in attempts),'review_cases':len(packet),'exclusions':dict(collections.Counter(r for a in attempts for r in a['structural_reasons']))}))
print(json.dumps(packet,indent=2))
