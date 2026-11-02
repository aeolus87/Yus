"""Static source-first extraction only; never imports or executes upstream code."""
import ast,json,pathlib
P=pathlib.Path(__file__).parent
S=P.parents[1]/'native-contracts-v1/calendar/sources'
SELECTED={
 'caldav_mcp/tools/queries.py':['caldav_list_calendars','caldav_get_events','caldav_get_event_by_uid','caldav_search_events','caldav_get_freebusy'],
 'caldav_mcp/tools/mutations.py':['caldav_create_event','caldav_update_event','caldav_delete_event'],
}
COMMON_CAL='Simple mode: omitted calendar_name selects the first calendar; names match exactly. Pro mode requires a dotted config.remote.calendar path for writes. Read tools fan out over accessible configured scopes when calendar_name is omitted; a nonempty read calendar_name must use config.remote.calendar and restricts the read to that calendar. Write tools are absent in read-only mode.'
DATE='Date/time: accepts ISO dates or date-times with optional seconds and UTC Z or numeric offset; naive values use configured server timezone (UTC fallback).'
BOUNDS={
 'caldav_list_calendars':'',
 'caldav_get_events':DATE+' Omitted start is local midnight today; omitted end is start plus one day. Recurrences are expanded.',
 'caldav_get_event_by_uid':'An existing UID identifies the event.',
 'caldav_search_events':'Query text maximum 512 characters after control-character removal and whitespace stripping. Case-insensitive substring search includes summary, description, location and categories. The public docstring omits categories but the implementation includes them.',
 'caldav_get_freebusy':DATE+' Omitted start is local midnight today; omitted end is start plus one day. Busy events are returned; no events means free.',
 'caldav_create_event':DATE+' Missing end defaults to start plus one hour. Summary<=256, location<=512, description<=4096, categories<=1024 characters after sanitization. Priority is empty or an integer string 0–9. A nonempty supplied RRULE must parse to a nonempty recurrence rule; empty RRULE is accepted. Attendees are comma-separated validated email addresses. Repeated creation produces duplicates.',
 'caldav_update_event':DATE+' Only nonempty supplied fields change. Summary<=256, location<=512, description<=4096 characters after sanitization. Updating end removes any duration field.',
 'caldav_delete_event':'Permanently deletes an existing event by UID.',
}
notes=[];records=[]
for path,names in SELECTED.items():
 tree=ast.parse((S/path).read_text())
 constants={n.targets[0].id:ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name) and n.targets[0].id.endswith('_ANNOTATIONS')}
 for name in names:
  fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
  defaults=[None]*(len(fn.args.args)-len(fn.args.defaults))+fn.args.defaults
  params=[]
  for arg,default in zip(fn.args.args,defaults):
   if arg.arg in ['client','cal']:continue
   item=arg.arg+':'+ast.unparse(arg.annotation)
   if default is not None:item+='='+ast.unparse(default)
   else:item+=' (required)'
   params.append(item)
  decor=fn.decorator_list[0];ann=next(k.value.id for k in decor.keywords if k.arg=='annotations');annotations=constants[ann]
  doc=ast.get_docstring(fn)
  body=[name,doc,'Parameters: '+('; '.join(params) if params else 'none')+'.','Annotations: '+json.dumps(annotations,separators=(',',':'))]
  if name!='caldav_list_calendars':body.append(COMMON_CAL)
  if BOUNDS[name]:body.append(BOUNDS[name])
  body.append('Returns handler ToolResult(status,message,data); native wire output schema not statically declared.')
  text='\n'.join(body)
  records.append({'id':name,'name':name,'source_path':path,'source_symbol':name,'source_line':fn.lineno,'native_docstring':doc,'public_parameter_declaration':params,'annotations':annotations,'text':text,'characters':len(text),'over_2048_characters':len(text)>2048,'token_fit':'not measured','fidelity_notes':['Native complete cleaned docstring and every public declared argument retained. Injected client/cal removed following upstream _filter_public_params.','Source-derived helper constraints are explicitly exposed before any requests; these are not new tool wrappers.','Runtime tools/list JSON Schema not executed or captured; static signature extraction requires independent verification.','Wire output type is not inferred from a Python handler payload.'],'provenance':{'repository':'gelse/caldav-mcp','revision':'d95eaece29dd910abe3b19cd5719eecd4ef5bcc7','url':'https://github.com/gelse/caldav-mcp/blob/d95eaece29dd910abe3b19cd5719eecd4ef5bcc7/'+path+'#L'+str(fn.lineno)}})
(P/'contracts.json').write_text(json.dumps(records,indent=2,ensure_ascii=False)+'\n')
print(json.dumps([{'name':r['name'],'chars':r['characters']} for r in records]))
