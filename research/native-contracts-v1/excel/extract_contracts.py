"""Static source-first rendering, no upstream imports or execution."""
import ast, hashlib, json, pathlib
P=pathlib.Path(__file__).parent
SELECT={
 'src/excel_mcp/server/sheet_tools.py':['create_sheet','rename_sheet','copy_sheet','delete_sheet','insert_rows_or_columns','delete_rows_or_columns'],
 'src/excel_mcp/server/workbook_tools.py':['create_workbook','export_workbook'],
}
# Fixed native aliases; preserve their entire source expression, never summarize bounds.
aliases={}
for path in ['src/excel_mcp/server/params.py','src/excel_mcp/package/lines.py','src/excel_mcp/server/sheet_tools.py']:
 text=(P/'source'/path).read_text()
 for n in ast.parse(text).body:
  if isinstance(n,ast.Assign):
   for t in n.targets:
    if isinstance(t,ast.Name) and t.id in ['WorkbookPath','SheetName','LineIndex','LineCount','Axis','AxisParam','NewSheetName']:
     aliases[t.id]=ast.get_source_segment(text,n)
results=[]
for path,names in SELECT.items():
 text=(P/'source'/path).read_text();tree=ast.parse(text)
 functions={n.name:n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name in names}
 for name in names:
  n=functions[name];desc=ast.get_docstring(n,clean=True);args=ast.unparse(n.args);ret=ast.unparse(n.returns)
  deco=n.decorator_list[0];kind=deco.func.attr
  signature=f'{name}({args}) -> {ret}'
  needed={x.id for x in ast.walk(n.args) if isinstance(x,ast.Name)}
  def expand(k):
   if k not in aliases:return []
   out=[]
   for item in ast.walk(ast.parse(aliases[k])):
    if isinstance(item,ast.Name) and item.id!=k and item.id in aliases:
     for a in expand(item.id):
      if a not in out:out.append(a)
   if aliases[k] not in out:out.append(aliases[k])
   return out
  defs=[]
  for k in sorted(needed):
   for d in expand(k):
    if d not in defs:defs.append(d)
  annotation={'writer':'read_only=false; destructive=false; idempotent=false; open_world=false','destroyer':'read_only=false; destructive=true; idempotent=false; open_world=false','reader':'read_only=true; destructive=false; idempotent=true; open_world=false'}[kind]
  rendered=signature+'\n'+desc+'\nAnnotations: '+annotation
  if defs:rendered+='\nTypes:\n'+'\n'.join(defs)
  if ret=='Changed':
   rendered+='\nReturn: small change receipt; no advertised output schema.'
  results.append({'id':'excel_'+name,'native_name':name,'text':rendered,'source_path':path,'source_symbol':'register.'+name,'source_lines':[n.lineno,n.end_lineno],'source_component':'excel-workbook-sheet','domain':'documents_data','partition':'calibration_candidate_only','characters':len(rendered),'text_sha256':hashlib.sha256(rendered.encode()).hexdigest(),'fidelity':'Full cleaned native docstring, full Python signature and recursively expanded input aliases; native annotations. Static source rendering, not captured tools/list JSON.','holds':(['copy implementation can report skipped objects and has workspace max_copy_cells not in advertised signature; do not label unconditional full-copy guarantees'] if name=='copy_sheet' else [])})
(P/'contracts.json').write_text(json.dumps(results,indent=2)+'\n')
print(json.dumps([{'name':x['native_name'],'characters':x['characters']} for x in results]))
