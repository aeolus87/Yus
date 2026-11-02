import json,urllib.request,hashlib
from pathlib import Path
p=json.loads(Path('research/fresh256-v1/researcher-proposal.json').read_text());a={x['family']:x for x in p['source_allowlist']}
spec={'ruby':['array.rb','doc/bsearch.rdoc'],'dotnet':['src/libraries/System.Private.CoreLib/src/System/Guid.Unix.cs','src/libraries/System.Private.CoreLib/src/System/Guid.Windows.cs'],'go':['src/net/url/encoding.go']}
manifest=[]
for fam,files in spec.items():
 for f in files:
  url=f"https://raw.githubusercontent.com/{a[fam]['repository']}/{a[fam]['commit']}/{f}";q=Path('research/fresh256-v1/source-snapshots')/(fam+'-'+f.rsplit('/',1)[-1]);entry={'family':fam,'upstream_path':f,'url':url,'commit':a[fam]['commit'],'license_sources':a[fam]['license_sources']}
  try:
   b=urllib.request.urlopen(url,timeout=20).read();q.write_bytes(b);entry.update(snapshot=str(q),sha256=hashlib.sha256(b).hexdigest(),bytes=len(b))
  except Exception as e:entry['unresolved']=str(e)
  manifest.append(entry)
Path('research/fresh256-v1/supplement-source-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manifest,indent=2))
