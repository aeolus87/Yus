"""Source-first static PayPal invoice contract extraction. Never imports upstream."""
import ast,json,pathlib
P=pathlib.Path(__file__).parent
BASE='python/paypal_agent_toolkit/'
PARAMS=BASE+'shared/invoices/parameters.py';PROMPTS=BASE+'shared/invoices/prompts.py';TOOLS=BASE+'shared/tools.py';HANDLERS=BASE+'shared/invoices/tool_handlers.py';REGEX=BASE+'shared/regex.py'
SELECTED=['list_invoices','get_invoice','send_invoice','send_invoice_reminder','cancel_sent_invoice','delete_invoice','generate_invoice_qr_code','generate_invoice_number']
# This fixed selection and formatting precede requests, semantic labels and scores.
def parse(path):return ast.parse((P/'sources'/path).read_text())
regex={n.targets[0].id:ast.literal_eval(n.value.args[0]) for n in parse(REGEX).body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and isinstance(n.value,ast.Call)}
prompts={n.targets[0].id:ast.literal_eval(n.value).strip() for n in parse(PROMPTS).body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)}
classes={n.name:n for n in parse(PARAMS).body if isinstance(n,ast.ClassDef)}
handlers={n.name:n for n in parse(HANDLERS).body if isinstance(n,ast.FunctionDef)}
tools=next(n.value for n in parse(TOOLS).body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='tools')
regs={next(ast.literal_eval(v) for k,v in zip(n.keys,n.values) if ast.literal_eval(k)=='method'):n for n in tools.elts}
def value(n):
 if isinstance(n,ast.Name) and n.id in regex:return regex[n.id]
 if isinstance(n,ast.Attribute) and n.attr=='pattern' and isinstance(n.value,ast.Name):return regex[n.value.id]
 return ast.literal_eval(n)
records=[]
for method in SELECTED:
 reg={ast.literal_eval(k):v for k,v in zip(regs[method].keys,regs[method].values)}
 schema_name=reg['args_schema'].id; cls=classes[schema_name];desc=prompts[reg['description'].func.value.id]
 fields=[]
 for field in cls.body:
  if not isinstance(field,ast.AnnAssign):continue
  call=field.value;kwargs={k.arg:value(k.value) for k in call.keywords}
  default=value(call.args[0]);required=default is Ellipsis
  fields.append({'name':field.target.id,'type_declaration':ast.unparse(field.annotation),'required':required,'default_present':not required,**({} if required else {'default':default}),**kwargs})
 parts=[method,desc,'Input fields:']
 for field in fields:
  line=field['name']+': '+field['type_declaration']+(' required' if field['required'] else ' default='+json.dumps(field['default'],ensure_ascii=False))
  bounds={k:v for k,v in field.items() if k not in ['name','type_declaration','required','default_present','default','description']}
  if bounds:line+=' '+json.dumps(bounds,ensure_ascii=False,separators=(',',':'))
  line+=' — '+field.get('description','')
  parts.append(line)
 if not fields:parts.append('none')
 fn=handlers[reg['execute'].id]
 # Handler-observable behavior is exposed; remote response fields/formats are not invented.
 if method in ['send_invoice_reminder','cancel_sent_invoice','generate_invoice_qr_code']:
  output='Returns JSON-encoded API response; if the client response is None, returns a success dictionary with invoice_id. Exact API response fields unspecified.'
 elif method=='delete_invoice':
  output='Returns JSON-encoded API response, or JSON-encoded success and invoice_id when the response is empty.'
 else:output='Returns JSON-encoded API response; exact response fields and binary/image encoding, if any, unspecified.'
 if method=='generate_invoice_number':output='Posts fetch_id=false and returns JSON-encoded API response; exact response fields unspecified.'
 parts.append(output)
 if method=='list_invoices':parts.append('Handler fallback for explicit null: page_size=10, page=1, total_required=true. Handler also maps false total_required to true.')
 text='\n'.join(parts)
 records.append({'id':method,'name':ast.literal_eval(reg['name']),'method':method,'source_path':TOOLS,'source_symbol':'tools[] method='+method,'native_description':desc,'parameter_class':schema_name,'fields':fields,'text':text,'characters':len(text),'character_limit_pass':len(text)<=2048,'token_fit':'pending exact pinned tokenizer','source_refs':[{'path':TOOLS,'line':regs[method].lineno},{'path':PROMPTS,'symbol':reg['description'].func.value.id},{'path':PARAMS,'symbol':schema_name,'line':cls.lineno},{'path':HANDLERS,'symbol':fn.name,'line':fn.lineno},{'path':REGEX,'symbol':'INVOICE_ID_REGEX'}],'fidelity_notes':['Complete registered prompt, every Pydantic input field/type/default/bound/description preserved; regex constant resolved literally, upstream code not executed.','Source-first render adds explicitly visible handler behavior, never an invented wrapper or hidden labeling fact.','Generic toolkit source contract; OpenAI adapter additionally forbids extra properties and omits top-level field defaults in serialized input schema, while handler defaults remain as shown.','Remote API response schema not defined in these files; exact remote output shape/QR format remains unknown.','Optional[T] retains nullability; required false means a default exists.'],'provenance':{'repository':'paypal/agent-toolkit','revision':'a3aa963960caf32912691a759879a8ce7a6018b2','license':'Apache-2.0','domain':'support_commerce','partition_candidate':'calibration_only'}})
(P/'contracts.json').write_text(json.dumps(records,indent=2,ensure_ascii=False)+'\n')
print(json.dumps([{'id':r['id'],'characters':r['characters']} for r in records]))
