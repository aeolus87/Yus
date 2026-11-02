"""Sole source-only semantic correction D1-D4 / CP01-CP05; no measurement."""
import json, hashlib, sys, types, copy, re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
pkg=types.ModuleType('yus');pkg.__path__=[str(ROOT/'src/yus')];sys.modules['yus']=pkg
sys.path.insert(0,str(ROOT/'src'))
from yus.representation_comparison import leaves, validate_ledger
D=ROOT/'research/representation-comparison-v1';P=ROOT/'research/compact-contract-v1/source-packet.json'
packet=json.loads(P.read_text());old=json.loads((D/'ledger-01.json').read_text());inv=json.loads((P.parent/'independent-inventory.json').read_text())
# Reviews are mandatory source-only correction inputs, never rendering/measurement inputs.
review=json.loads((D/'semantic-review-01.json').read_text());protocol_review=json.loads((D/'curation-protocol-review.json').read_text())
I={x['id']:x for x in inv['contracts']};O={x['id']:x for x in old['contracts']}
def J(v):return json.dumps(v,ensure_ascii=False,separators=(',',':'),allow_nan=False)
def H(v):return hashlib.sha256(v).hexdigest()
def human(v):return v.replace('_',' ')
# Operation, object and output only; field facts supply non-equivalent selectors and restrictions.
OPS={
1:'Add two integer inputs and return their sum',2:'Retrieve all matches played in a selected WTA tournament',3:'Fetch the latest 100 headlines',4:'Fetch past Azure events using a RapidAPI key',5:'Search for social profile links by query or keywords',6:'Search products and return matching products',7:'Check product availability, stock levels and bulk availability',8:'Search for one-way flights to a destination',9:'Calculate recommended daily calorie intake and macronutrient distribution from personal characteristics and fitness goals',10:'Fetch media information for a baseball team',11:'Fetch statistics for an MMA event',12:'Retrieve current local time and UTC offset hour and minute for a location',13:'Multiply two integer inputs and return their product',14:'Reserve a round-trip flight',15:'Fetch a product’s information from the API',16:'Fetch a location’s weather forecast',17:'Fetch current weather data for a location',18:'Retrieve the last matches played by a football manager',19:'Transfer money from one bank account to another user’s account',20:'Verify the existence of YouTube videos',21:'Search available houses and allow results to be sorted by rating',22:'Find a bus journey between cities',23:'Check an order’s current status by order identifier and product name',24:'Fetch Receita Federal data by tax ID',25:'Add a text item to the to-do list for tracking and further processing',26:'Search for round-trip flights to a destination',27:'Fetch fixtures and results for a cricket series using RapidAPI',28:'Retrieve all tennis tournaments to be played in a selected year and category, including venue, surface and winners',29:'Check an order’s current status by order identifier and product name',30:'Retrieve a city name by ZIP code using Ziptastic',31:'Find events in a city',32:'Add two integer inputs and return their sum',33:'Fetch live, detailed team and player statistics for a basketball match using RapidAPI',34:'Predict changes in forest area',35:'Fetch local weather data using World Weather Online',36:'Generate a QR code image using API Ninjas',37:'Buy tickets for a bus journey',38:'Search for one-way flights',39:'Retrieve an IP address’s ZIP code using ip-api.com',40:'Fetch special competition view data using RapidAPI',41:'Retrieve detailed product information, including color and size availability',42:'Check the amount of money in a user’s bank account',43:'Fetch trending stickers or creators from the Mojitok sticker store',44:'Add two floating-point inputs and return their sum',45:'Search inventory products by criteria',46:'Buy tickets for an event',47:'Retrieve a YouTube video’s rating by title and publisher',48:'Reserve a one-way flight',49:'Search round-trip flights',50:'Fetch information about an IP address using Toolbench',51:'Book a selected house',52:'Multiply two integer inputs and return their product',53:'Fetch a list of cricket teams from Cricbuzz',54:'Retrieve detailed product information, including color and size availability',55:'Fetch hosts that ran an EcoIndex analysis, ordered by number of requests',56:'Fetch actors and actresses by specified birth day and month from the Online Movie Database via RapidAPI',57:'Retrieve an IP address’s latitude and longitude using ip-api.com',58:'Query product availability, stock updates, size availability, color availability and bulk availability'}
# Self-contained semantic clauses; wire spellings/defaults never supply hidden meaning.
F={
2:{'year':'Input tournament year is an integer; not every tournament is held every year'},
3:{'country':'Input country filter is an ISO 3166-1 alpha-2 string; experimental and best used with the language filter','lang':None,'media':'Input media mode is a string; "True" includes the article’s main image and a comma-separated string of all article images in the output','topic':None},
4:{'page':'Input event-results page number is an integer'},
5:{'social_networks':'Optional input social-network selection is a comma-delimited string'},
6:{'category':'Mandatory input product-category filter is a string','color':'Optional input product-color filter is a string; red, blue and green are examples, not an exhaustive domain','size':'Optional input product-size filter is a string; S, M, L and XL are examples, not an exhaustive domain'},
7:{'color':'Input stock-availability color filter is a string','sizes':'Input stock-availability sizes are an array of strings; S, M and L are examples, not an exhaustive domain'},
9:{'activity_level':'Input activity level is an integer from 1 to 5, where 1 means sedentary and 5 extremely active','age':'Input age is an integer in years','goal':'Input fitness goal is a string: "lose", "maintain" or "gain"','height_cm':'Input height is floating-point centimeters','sex':'Input biological sex is a string: "male" or "female"','weight_kg':'Input body weight is floating-point kilograms'},
10:{'is_id':'Input baseball-team identifier is an integer'},11:{'is_id':'Input MMA-event identifier is an integer'},
12:{'format':'Optional input response-format selection is a string with unspecified allowed values','q':'Input location query is a string accepting city name, coordinates or IP address'},
15:{'is_id':'Input product identifier is an integer'},16:{'days':'Optional input forecast duration is an integer from 1 through 16 days','location':'Input forecast location is a city or location name string'},17:{'lat':'Input location latitude is a string','lon':'Input location longitude is a string'},18:{'is_id':'Input football-manager identifier is an integer','page':'Input last-match-results page is a zero-based integer'},
20:{'publisher':'Input video publisher is a string naming the channel or individual','tags':'Input video hashtags are an array of strings','title':'Input YouTube video title is an exact-title string'},
21:{'has_laundry_service':'Optional input laundry-service requirement is a string','number_of_adults':'Optional input house occupancy is an integer number of adults','rating':'Input minimum house review-rating filter is a string representing 1–5 stars; "dontcare" means no preference','where_to':'Input house-search location is a string in City, State or City, Country format'},
24:{'maxage':'Optional input maximum age of fetched data is an integer; age units are unspecified'},
27:{'series_id':'Input cricket-series identifier is an integer'},28:{'category':'Input tournament-category selection is a string; its description lists no options, so the allowed domain is unknown','year':'Input tournament year is a string'},
33:{'matchid':'Input basketball-match identifier is an integer'},34:{'include_humans':'Optional boolean input enables or excludes human-activity impacts in the forest-area prediction','location':'Input forest-prediction geographic location is a string','num_years':'Input forecast horizon is an integer number of future years'},
35:{'alerts':'Optional string input selects whether weather alerts are included: "yes" or "no"','aqi':'Optional string input selects whether Air Quality Index data are included: "yes" or "no"','format':'Optional string input selects response format; "json" and "xml" are examples, not an exhaustive domain','lang':'Optional string input selects output language; its domain is unspecified','num_of_days':'Optional integer input selects weather-forecast duration in days','q':'Input weather location is a string accepting city name, town name or geographic coordinates','tp':'Optional string input selects weather-update interval; "1" means hourly updates as an example, not an exhaustive domain'},
36:{'bg_color':'Optional input QR background color is a 6-digit hexadecimal string','data':'Input QR payload is a string to encode','fg_color':'Optional input QR foreground color is a 6-digit hexadecimal string','format':'Input QR output image format is a string: "png", "jpg", "jpeg", "eps" or "svg"','size':'Optional input QR image size is an integer; output is square with size × size dimensions and dimension units unspecified'},
38:{'airlines':'Input preferred airline is a string; "dontcare" means no preference','departure_date':'Input outbound departure date is a YYYY-MM-DD string','destination_airport':'Input destination is a string accepting IATA code, airport name or city name','number_of_tickets':'Input number of flight tickets is an integer','origin_airport':'Input origin is a string accepting IATA code, airport name or city name','seating_class':'Input cabin seating class is a string'},
41:{'color':'Input product-color variant is a string; Red, Blue and Green are examples, not an exhaustive domain','size':'Input product-size variant is a string; S, M, L and XL are examples, not an exhaustive domain'},
43:{'include':'Input response inclusion is a string selecting "STICKER_PACK" or "CREATOR" information'},
45:{'category':'Input product-category filter is a string','color':'Input product-color filter is a string','size':'Input product-size filter is a string, typically for clothing or shoes'},
49:{'airlines':'Input preferred airline is a string; "dontcare" means no preference','departure_date':'Input outbound departure date is a YYYY-MM-DD string','destination_airport':'Input destination is a string accepting IATA airport code or city name','number_of_tickets':'Input number of flight tickets is an integer','origin_airport':'Input origin is a string accepting IATA airport code or city name','return_date':'Input return date is a YYYY-MM-DD string','seating_class':'Input cabin seating class is a string'},
50:{'lang':'Optional string input selects response language; the allowed domain is unspecified'},
51:{'check_in_date':'Input house-reservation start date is a YYYY-MM-DD string','check_out_date':'Input house-reservation end date is a YYYY-MM-DD string','number_of_adults':'Input reservation occupancy is an integer number of adults','where_to':'Input house location is a City, State string'},
53:{'type':'Input cricket-team type is a string: "international", "league", "domestic" or "women"'},
54:{'color':'Input product-color variant is a string for requesting specific color details','size':'Input product-size selection is a string; "all sizes" requests all size details'},
55:{'date_from':'Optional input analysis-date lower filter is a YYYY-MM-DD string','date_to':'Optional input analysis-date upper filter is a YYYY-MM-DD string','page':'Optional input analysis-results page number is an integer','q':'Optional input partial-host-name filter is a string','size':'Optional input number of results per page is an integer','version':'Input analysis-engine version is a string selecting "v0" or "v1"'},
56:{'day':'Input birth day is an integer','month':'Input birth month is an integer'},
58:{'color':'Input stock-update-check color filter is a string; Red, Blue and Green are examples, not an exhaustive domain','quantity':'Input bulk-availability quantity is an integer number of items being queried','sizes':'Input stock-update-check sizes are an array of strings; S, M and L are examples, not an exhaustive domain'},
}
# Exact finite lists stated in prose retain spelling/case and source quantification.
F[3]['lang']='Input headline-search language is a string; listed allowed values include '+J(re.findall(r"'([^']*)'",packet[2]['contract']['fields'][1]['schema']['description'].split('Defaults')[0]))
F[3]['topic']='Input article-topic filter is a string accepting '+J(re.findall(r"'([^']*)'",packet[2]['contract']['fields'][3]['schema']['description']))+'; experimental and some articles have no topic assigned'
ARITH={1,13,32,44,52}
rows=[];logs=[]
for source in packet:
 cid=source['id'];num=int(cid[-3:]);c=source['contract'];evidence=source['evidence'];sgd=c['schema_kind']=='sgd_intent';prior=O[cid];facts=[];fieldmap={};scope_extra={};notes=[]
 def add(name,role,value,refs,unknown=None):
  fid=f'f{len(facts)+1:03d}'
  facts.append(dict(fact_id=fid,name=name,role=role,value=value,source_refs=list(dict.fromkeys(refs)),quotes=[evidence[r] for r in dict.fromkeys(refs)],unknown_or_conflict=unknown));return fid
 oprefs=['operation']+([f['field_id'] for f in c['fields']] if num in ARITH else [])
 op=add(OPS[num],'operation',OPS[num],oprefs)
 if sgd:
  trans=c['scope_metadata']['intent']['is_transactional']
  sf=add('Transactional operation' if trans else 'Nontransactional operation','scope','This operation is '+('transactional' if trans else 'nontransactional'),['scope'])
  scope_extra['/scope_metadata/intent/is_transactional']=[sf]
  noncat=[f for f in c['fields'] if not f['schema']['is_categorical']]
  if noncat:
   names=[human(f['name']) for f in noncat]
   uf=add('Unspecified slot types and domains','scope','Primitive types and enumerated domains are unspecified for these scoped slots: '+', '.join(names),[f['field_id'] for f in noncat],{'kind':'faithful_unspecified_domains','prevents_semantic_qualification':False,'reason':'Exact affected slots are named; unknown types/domains are preserved rather than asserted unrestricted, while each known semantic role remains explicit'})
 else: uf=None
 # Explicit source uncertainty is either known projection uncertainty or critical operation ambiguity.
 oldunknown=[f for f in prior['facts'] if f.get('unknown_or_conflict')]
 cf=None
 if oldunknown and num not in (12,28,35):
  u=oldunknown[0];critical=num==58
  # Known explicit domains remain usable even when omitted-value defaults conflict.
  cf=add(u['name'],'scope',u['value'],u['source_refs'],{'kind':'source_unknown_or_conflict','prevents_semantic_qualification':critical,'reason':('Stock mutation versus checking changes available action scope' if critical else 'The known selectable capability and its restrictions remain fully represented; this uncertainty concerns key binding or omitted-value execution, not a claimed unrestricted input domain')})
 treatments={x['field_id']:x['treatment'] for x in I[cid]['field_dispositions']}
 for field in c['fields']:
  fieldid=field['field_id'];name=field['name'];schema=field['schema'];routing=treatments[fieldid]=='critical';ids=[]
  if num in ARITH: ids=[op];notes.append({'field_id':fieldid,'decision':'merge_equivalent_operand','reason':'Operation explicitly states both typed inputs and arithmetic relation; per-operand descriptions and identical type add no distinct material restriction'})
  elif sgd:
   roles=field['roles'];inp='required input' if 'required_input' in roles else 'optional input' if 'optional_input' in roles else None
   rel=' and '.join(([inp] if inp else [])+(['output result'] if 'result' in roles else []))
   # Each description contains relation-bearing source meaning; no assumed primitive numeric type.
   subject=human(name)
   desc=schema['description'].rstrip('.')
   val=rel.capitalize()+' '+subject+': '+desc
   if schema['is_categorical']:val+='; exact categorical domain '+J(schema['possible_values'])
   fid=add(subject,'input' if inp else 'output',val,[fieldid]);ids=[fid]
   if not schema['is_categorical']:ids.append(uf)
  elif routing:
   assert name in F.get(num,{}),(num,name)
   val=F[num][name]
   if 'enum' in schema:val+='; exact allowed values '+J(schema['enum'])
   fid=add(val.split(';')[0],'input',val,[fieldid]);ids=[fid]
  else:
   notes.append({'field_id':fieldid,'decision':'readiness_only','reason':('Request-header '+human(name)+' binds transport metadata and does not select competition data' if num==40 else 'Binds the particular '+human(name)+' target/value already identified by the operation, with no integer/float restriction, alternative format, selectable mode or additional output')})
  fieldmap[name]=ids
 # Construct all leaves afresh, preserving exact native values and specific dispositions.
 fa=[]
 for n,field in enumerate(c['fields']):
  fieldid=field['field_id'];name=field['name'];ids=fieldmap[name];pre=f'/fields/{n}';schema=field['schema'];entries=[];pure=not ids
  for ptr,val in leaves(field,pre).items():
   suffix=ptr[len(pre)+1:];disp='fact';links=list(ids)
   meaning=human(name)+' '+human(suffix)+': '+J(val)
   if suffix in ('field_id','name','schema/name'):
    disp='readiness_only';links=[];reason=f'Exact native identifier {J(val)} binds {human(name)}; semantic operation/subject is independently expressed, so wire spelling adds no routing capability'
   elif suffix=='optional_default' or suffix.startswith('schema/default'):
    if cf and num in (45,49):links=[cf];reason=f'Exact default {J(val)} is accounted by explicit default conflict {cf}; domains are not widened and default execution remains uncertain'
    else:disp='readiness_only';links=[];reason=f'Omitted-value default {J(val)} for {human(name)} is native call readiness; all selectable behavior and enablement remain explicit in the semantic facts'
   elif pure:
    disp='readiness_only';links=[]
    reason=next(x['reason'] for x in notes if x['field_id']==fieldid)+f'; this {suffix} leaf adds only binding annotation {J(val)}'
   elif num in ARITH:
    reason=f'The operation {op} merges this {human(name)} operand’s description and type into the explicit two-typed-input arithmetic relation; original field evidence anchor retained'
   elif sgd and suffix in ('schema/is_categorical','schema/possible_values') and not schema['is_categorical']:
    links=[uf];reason=f'This noncategorical marker/empty domain is preserved once in scoped unknown fact {uf}, explicitly listing {human(name)}; no primitive type or unrestricted domain is inferred'
   else:
    reason=f'Material {suffix} for {human(name)} is represented by {", ".join(links)} with its role, relation and restrictions; equivalent narrative/type assertions are merged, illustrative examples add no extra domain and defaults are not restrictions'
   entries.append(dict(pointer=ptr,source_value=val,meaning=meaning,disposition=disp,fact_ids=links,reason=reason))
  fa.append(dict(field_id=fieldid,source_pointer=pre,subclaims=entries))
 sa=[]
 for ptr,val in leaves(c).items():
  if ptr.startswith('/fields/'):continue
  links=[];disp='readiness_only'
  if ptr=='/description':links=[op];disp='fact';reason='Operation/object/output meaning retained once; selectors and their restrictions are represented in field facts rather than repeated in operation'
  elif ptr in scope_extra:links=scope_extra[ptr];disp='fact';reason='Transactional scope is explicitly retained'
  elif ptr=='/scope_metadata/intent/description':links=[op];disp='fact';reason='Exact duplicate of operation meaning merges into the operation fact with scope evidence'
  elif ptr.startswith('/scope_metadata/intent/required_slots/') or ptr.startswith('/scope_metadata/intent/result_slots/'):
   links=fieldmap[val][:1];disp='fact';reason=f'Exact scoped membership retained in the explicit input/output role of {human(val)}'
  elif ptr.startswith('/scope_metadata/intent/optional_slots/'):
   name=ptr.split('/')[-1];links=fieldmap[name][:1];disp='fact';reason=f'Optional input role of {human(name)} retained; overridable native default {J(val)} remains call readiness and does not extend categorical domain'
  elif ptr.startswith('/scope_metadata/required/'):
   reason=f'Required value binding for {human(val)} is call readiness, without a routing distinction; no unspecified requiredness is inferred for other fields'
  elif ptr=='/tool_name':reason='Exact wire operation identifier is provenance only; semantic name/value derive from description and do not imply path, date or version restrictions'
  elif ptr=='/schema_kind':reason='Native dialect selects interpretation only; semantic input/output roles and declared restrictions are explicitly projected; unspecified requiredness/type is never inferred'
  elif ptr.endswith('/optional_slots') and val=={}:reason='Empty map declares no optional slots; all scoped required/result roles are accounted in field facts'
  elif ptr.endswith('/service') or ptr.endswith('/name'):reason='Native service/intent identity is provenance only; no sibling-intent field or capability is imported'
  else:reason=f'Native container/provenance annotation {J(val)} controls packaging only; no action/domain/filter/output is added by this leaf'
  sa.append(dict(pointer=ptr,source_value=val,meaning=f'Source scope {ptr}: {J(val)}',disposition=disp,fact_ids=links,reason=reason))
 # Merge scope operation evidence rather than lose repeated source anchor.
 if sgd:
  facts[0]['source_refs'].append('scope');facts[0]['quotes'].append(evidence['scope'])
 row=dict(id=cid,source_fingerprint=source['fingerprint'],scope_status='unresolved' if num==58 else 'clear',scope_reason=('Whether stock updates is mutation or checking changes action scope and remains unresolved' if num==58 else 'All stated routing capabilities/restrictions are preserved; explicitly unspecified domains are unknown, not unrestricted; key/default execution uncertainty alone does not erase the known capability'),facts=facts,field_audit=fa,scope_audit=sa)
 rows.append(row)
 correspondence=[]
 for f in prior['facts']:
  newids=[nf['fact_id'] for nf in facts if set(f['source_refs']) & set(nf['source_refs'])]
  correspondence.append({'old_fact_id':f['fact_id'],'new_fact_ids':newids,'disposition':'semantic_consolidation' if newids else 'readiness_only','reason':'Material meaning and evidence mapped to common semantic facts; pure binding/default/header details remain in exact native source with leaf-specific justification'})
 accounting=[]
 for k,claim in enumerate(I[cid]['critical_facts'],1):
  ids=[nf['fact_id'] for nf in facts if set(claim['evidence_refs']) & set(nf['source_refs'])]
  assert ids,(cid,k)
  accounting.append({'critical_fact_id':f'critical-{k:03d}','source_claim':claim['text'],'source_refs':claim['evidence_refs'],'fact_ids':ids,'disposition':'preserved_semantic_projection','reason':'Operation, role, restriction and relation retained; equivalent descriptions/types merged; default binding and examples without distinct semantics are native readiness annotations, never exhaustive domains'})
 logs.append({'id':cid,'applied_findings':['D1','D2','D3','D4','CP01','CP02','CP03','CP04','CP05'],'old_to_new_facts':correspondence,'field_decisions':notes,'critical_fact_accounting':accounting,'unknown_qualification_reason':row['scope_reason']})
ledger=dict(packet_sha256=H(P.read_bytes()),contracts=rows)
validate_ledger(ledger,packet,ledger['packet_sha256'])
# Independent inventory counters here are preservation denominators, never lengths.
assert sum(len(x['critical_fact_accounting']) for x in logs)==269
assert sum(len(leaves(s['contract'])) for s in packet)==1919
out=D/'ledger-02.json';out.write_text(json.dumps(ledger,ensure_ascii=False,indent=2)+'\n')
log=dict(status='sole_source_only_correction_complete_pending_independent_reaudit',source_only_attestation='No tokenization, character/token length feedback, queries, occurrences, labels, membership, traces or outcomes accessed; no renderer changed; ledger01 and original generator preserved',input_bindings={str(p.relative_to(ROOT)):H(p.read_bytes()) for p in [P,D/'ledger-01.json',D/'semantic-review-01.json',D/'curation-protocol-review.json']},corrected_ledger_sha256=H(out.read_bytes()),population=dict(contracts=58,fields=221,critical_facts=269,source_leaves=1919),contracts=logs)
(D/'correction-log.json').write_text(json.dumps(log,ensure_ascii=False,indent=2)+'\n')
print(J({'ledger_sha256':H(out.read_bytes()),'correction_log_sha256':H((D/'correction-log.json').read_bytes()),'mechanical_validation':'pass','contracts':58,'fields':221,'source_leaves':1919,'critical_facts':269}))
