"""One-pass source-only ledger construction; no rendering or tokenization."""
import json, hashlib, sys, types
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'src'))
# Bypass package runtime imports; only the approved validator and its pure source helpers load.
package=types.ModuleType('yus'); package.__path__=[str(ROOT/'src/yus')]; sys.modules['yus']=package
from yus.representation_comparison import leaves, validate_ledger
P=ROOT/'research/compact-contract-v1/source-packet.json'
packet=json.loads(P.read_text()); inventory=json.loads((P.parent/'independent-inventory.json').read_text())
inv={x['id']:x for x in inventory['contracts']}
def J(x): return json.dumps(x,ensure_ascii=False,separators=(',',':'),allow_nan=False)
def human(s): return s.replace('_',' ').replace('is id','identifier')
UNKNOWN={
'contract-004':('RapidAPI key binding','The Azure past-events operation mentions a RapidAPI key, but this scoped schema declares no key field; key binding is unknown',False),
'contract-012':('Response format domain','The time-zone response format is selectable, but its allowed values are unspecified',True),
'contract-028':('Tournament category domain','The tennis tournament category description stops at “Options include:” without options; the category domain is unknown and default "atpgs" is not an allowed-value list',True),
'contract-035':('Weather output domains','Weather output language and update-interval domains are unspecified; json and xml response formats and interval "1" for hourly updates are examples, not exhaustive domains',True),
'contract-045':('Product filter default conflict','Product color and size defaults are "any", outside their declared enums; "any" is not added to either allowed input domain, and the default-versus-domain conflict remains unresolved',True),
'contract-049':('Flight date default conflict','Flight departure and return dates remain selectable; descriptions default departure to today and return to seven days from today, while both schema defaults are null, so default execution semantics are unresolved',False),
'contract-058':('Inventory stock updates ambiguity','Inventory wording mentions stock updates, while the color and size inputs describe checking updates and quantity describes querying availability; whether stock mutation is available is unresolved and no mutation capability is inferred',True),
}
rows=[]
for source in packet:
 c=source['contract']; cid=source['id']; evidence=source['evidence']; facts=[]; field_audit=[]; scope_audit=[]; mappings={}; dispositions={}
 def add(name,role,value,refs,unknown=None):
  value=value.strip().rstrip('.')
  # Exact equivalent values only, preserving every evidence anchor.
  for f in facts:
   if f['value']==value and f['role']==role:
    for ref in refs:
     if ref not in f['source_refs']: f['source_refs'].append(ref);f['quotes'].append(evidence[ref])
    return f['fact_id']
  fid=f'f{len(facts)+1:03d}'
  facts.append(dict(fact_id=fid,name=name,role=role,value=value,source_refs=refs,quotes=[evidence[r] for r in refs],unknown_or_conflict=unknown));return fid
 opname=human(c['tool_name'])
 op=add(opname,'operation',f'Operation {opname}: {c["description"]}',['operation'])
 mappings['/description']=[op]
 scope=c['scope_metadata']; sgd=c['schema_kind']=='sgd_intent'
 if sgd:
  trans=scope['intent']['is_transactional']
  sf=add(human(scope['intent']['name'])+' transaction scope','scope',f'The {scope["intent"]["name"]} intent is '+('transactional' if trans else 'nontransactional'),['scope'])
  mappings['/scope_metadata/intent/is_transactional']=[sf]
  mappings['/scope_metadata/intent/description']=[op]
 unknown=UNKNOWN.get(cid)
 if unknown:
  name,value,critical=unknown
  refs=['operation'] if cid in ('contract-004','contract-058') else [f['field_id'] for f in c['fields'] if (cid=='contract-012' and f['name']=='format') or (cid=='contract-028' and f['name']=='category') or (cid=='contract-035' and f['name'] in ('format','lang','tp')) or (cid=='contract-045' and f['name'] in ('color','size')) or (cid=='contract-049' and f['name'] in ('departure_date','return_date'))]
  if cid=='contract-058': refs += [f['field_id'] for f in c['fields'] if f['name'] in ('color','sizes','quantity')]
  uf=add(name,'scope',value,refs,{'kind':'source_unknown_or_conflict','prevents_semantic_qualification':critical,'reason':value})
 fields_by_name={}
 for n,field in enumerate(c['fields']):
  schema=field['schema']; name=human(field['name']); prefix=f'/fields/{n}'; refs=[field['field_id']]
  desc=schema.get('description','')
  if sgd:
   roles=field['roles']; inputrole='required input' if 'required_input' in roles else 'optional input' if 'optional_input' in roles else None
   relation=' and '.join(([inputrole] if inputrole else [])+(['output result'] if 'result' in roles else []))
   role='input' if inputrole else 'output'
   value=f'{name} is {relation}: {desc}'
   if schema['is_categorical']:
    value+=f'; {name} has exact categorical '+('input and output' if inputrole and 'result' in roles else 'input' if inputrole else 'output')+' domain '+J(schema['possible_values'])
   else:
    value+=f'; {name} is noncategorical, with no enumerated domain and no declared primitive type'
  else:
   role='input'; value=f'Input {name}: {desc}'
   if 'type' in schema: value+=f'; input {name} has declared type '+J(schema['type'])
   else: value+=f'; input {name} has unspecified type'
   if 'enum' in schema: value+=f'; input {name} has exact allowed enum '+J(schema['enum'])
   # Preserve recursively declared array elements and any nonstandard restrictions.
   for key,val in schema.items():
    if key not in ('description','type','enum','default'):
     value+=f'; input {name} declares {human(key)} '+J(val)
  fid=add(name,role,value,refs)
  fields_by_name[field['name']]=fid
  entries=[]
  for ptr,val in leaves(field,prefix).items():
   suffix=ptr[len(prefix)+1:]; ids=[fid]; disp='fact'
   if suffix=='field_id' or suffix=='name' or suffix=='schema/name':
    meaning=f'Native identity for {name}'
    disp='readiness_only';ids=[];reason=f'Exact native spelling {J(val)} identifies {name}; its semantic subject is explicit in {fid}, so the spelling adds no capability or domain'
   elif suffix=='optional_default' or suffix.startswith('schema/default'):
    meaning=f'Native default annotation for {name}: {J(val)}'
    if cid in ('contract-045','contract-049'):
     ids=[uf];disp='unresolved' if unknown[2] else 'fact';reason=f'Default annotation conflicts with the declared domain or prose default; {uf} preserves the exact conflict without widening any domain'
    else:
     ids=[];disp='readiness_only';reason=f'Default {J(val)} binds omitted {name}; it is not an exhaustive domain. Any enablement or special behavior stated in the description remains in {fid}'
   else:
    meaning=f'{name} '+human(suffix)+': '+J(val)
    reason=f'Preserved in the self-contained {relation if sgd else "input"} clause {fid}; exact literal/type/domain and description qualifiers are retained without promoting defaults or examples'
   entries.append(dict(pointer=ptr,source_value=val,meaning=meaning,disposition=disp,fact_ids=ids,reason=reason))
  field_audit.append(dict(field_id=field['field_id'],source_pointer=prefix,subclaims=entries))
 # All remaining source leaves are scoped provenance, readiness, or linked semantic claims.
 for ptr,val in leaves(c).items():
  if ptr.startswith('/fields/'): continue
  ids=mappings.get(ptr,[]); disp='fact' if ids else 'readiness_only'
  meaning=f'Source scope {ptr}: {J(val)}'
  if ptr=='/tool_name':
   reason=f'Native operation identifier; the operation meaning is visible in {op}, so exact wire spelling adds no capability'
  elif ptr=='/schema_kind': reason=f'Native schema dialect {J(val)} controls interpretation; input/output roles and categorical restrictions are explicitly rendered rather than inferred from this label'
  elif ptr.startswith('/scope_metadata/intent/required_slots/') or ptr.startswith('/scope_metadata/intent/result_slots/') or ptr.startswith('/scope_metadata/required/'):
   ids=[fields_by_name[val]];disp='fact';reason=f'Scoped membership of {human(val)} is linked to {ids[0]}; SGD roles are rendered explicitly, while function required binding remains call readiness with no domain extension'
  elif ptr.startswith('/scope_metadata/intent/optional_slots/'):
   name=ptr.split('/')[-1]; ids=[fields_by_name[name]];disp='fact';reason=f'Optional input membership is explicit in {ids[0]}; native default {J(val)} is an overridable readiness annotation, not a categorical domain member'
  elif ids: reason=f'Source operation/transaction scope is expressed directly by {", ".join(ids)}'
  elif ptr.endswith('/optional_slots') and val=={}: reason='Empty optional-slot map declares no optional inputs; all declared required input and result roles are explicitly represented in field facts'
  elif ptr=='/fields' and val==[]: reason='Empty field list contributes no selectable argument or result capability'
  elif ptr.endswith('/name') or ptr.endswith('/service'): reason=f'Source intent/service identity {J(val)} is provenance; operation and exact scoped field membership are already represented, with no sibling intent capability inferred'
  elif ptr.endswith('/type'): reason=f'Native parameter container type {J(val)} affects call packaging only; every field type is represented separately'
  else: reason=f'Native scope annotation {ptr} is retained as readiness/provenance; it adds no action, filter, result, restriction or conditional capability beyond the linked field and operation facts'
  scope_audit.append(dict(pointer=ptr,source_value=val,meaning=meaning,disposition=disp,fact_ids=ids,reason=reason))
 # Make omitted native requiredness explicitly unknown in audit reasoning, without declaring optionality.
 if not sgd and 'required' not in scope:
  for e in scope_audit:
   if e['pointer']=='/schema_kind': e['reason']+='; global requiredness is unspecified and is not inferred from defaults'
 rows.append(dict(id=cid,source_fingerprint=source['fingerprint'],scope_status='unresolved' if unknown and unknown[2] else 'clear',scope_reason=unknown[1] if unknown else 'Operation and exact scoped fields have source-supported meaning; missing primitive types or requiredness stay unspecified, and defaults/examples do not establish domains',facts=facts,field_audit=field_audit,scope_audit=scope_audit))
ledger=dict(packet_sha256=hashlib.sha256(P.read_bytes()).hexdigest(),contracts=rows)
validate_ledger(ledger,packet,ledger['packet_sha256'])
out=ROOT/'research/representation-comparison-v1/ledger-01.json'
out.write_text(json.dumps(ledger,ensure_ascii=False,indent=2)+'\n')
print(J(dict(path=str(out),sha256=hashlib.sha256(out.read_bytes()).hexdigest(),contracts=len(rows),fields=sum(len(r['field_audit']) for r in rows),status='mechanical_validation_passed_no_rendering_or_tokenization')))
