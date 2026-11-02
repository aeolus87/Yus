"""Local Yus dashboard with read-only runs and owner-protected data review."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
import json
import re
from pathlib import Path
import threading
from urllib.parse import urlsplit,parse_qs,unquote

from .run_history import History,REPO,DEFAULT_DB
from .data_review import Reviews,ReviewConflict

def public_project_plan():
    """Read the canonical plan; omit local model paths and scientific inputs."""
    state=json.loads((REPO/'docs/project.json').read_text())
    keys=('updated','experiment_status','product_status','focus_status','working_focus','north_star','current_work','milestones')
    result={key:state[key]for key in keys}
    result['contract_status']=state.get('contract_status','not_finalized')
    if state.get('benchmark_contract_path')=='docs/benchmark-contract.json':
        contract=json.loads((REPO/'docs/benchmark-contract.json').read_text())
        source=contract['source_design'];gates=contract['quality_gates']
        result['benchmark']={'id':contract['id'],'domains':contract['domains'],'core_requests':source['core_requests'],
            'unknown_requests':source['unknown_requests'],'source_components':source['source_components'],
            'collection_status':state.get('benchmark_collection_status','not_started'),
            'targets':{k:gates[k]for k in ['supported_denominator','known_none_denominator','useful_correct_min','wrong_supported_accepted_max','known_none_accepted_max']}}
    result['models']=[{key:m[key]for key in ('id','role','status','parameters')if key in m}for m in state['model_registry']]
    result['latest_result']={key:value for key,value in state['latest_result'].items()if key!='evidence'}
    return result

class Handler(SimpleHTTPRequestHandler):
    def __init__(self,*args,history,reviews=None,**kwargs):self.history=history;self.reviews=reviews;super().__init__(*args,directory=str(REPO/'site'),**kwargs)
    def log_message(self,format,*args):
        # Personal entry links must not put owner credentials in server logs.
        cleaned=tuple(re.sub(r'([?&](?:access|key)=)[^&\s]+',r'\1[redacted]',a) if isinstance(a,str) else a for a in args)
        super().log_message(format,*cleaned)
    def review_authorized(self):
        return self.reviews is not None and self.reviews.authorized(self.headers.get('Authorization'),self.headers.get('Cookie'))
    def set_review_cookie(self):
        self.send_header('Set-Cookie','yus_review='+self.reviews.session_token()+'; Path=/api/review/; HttpOnly; Secure; SameSite=Strict; Max-Age=2592000')
    def end_headers(self):
        self.send_header('X-Content-Type-Options','nosniff');self.send_header('Referrer-Policy','no-referrer')
        self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'self'; style-src 'self'; font-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        super().end_headers()
    def respond(self,value,status=200):
        raw=json.dumps(value,allow_nan=False).encode();self.send_response(status);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
    def do_GET(self):
        parsed=urlsplit(self.path);path=unquote(parsed.path)
        if path=='/review.html' and 'access' in parse_qs(parsed.query):
            access=parse_qs(parsed.query)['access'][0]
            if self.reviews is None or not self.reviews.authorized('Bearer '+access):return self.respond({'error':'This personal review link is invalid.'},401)
            self.send_response(303);self.send_header('Location','/review.html');self.send_header('Cache-Control','no-store');self.set_review_cookie();self.send_header('Content-Length','0');self.end_headers();return
        if path.startswith('/api/review/'):
            if self.reviews is None:return self.respond({'error':'Review service unavailable'},503)
            if not self.review_authorized():return self.respond({'error':'Open your personal review link to unlock this screen.'},401)
            try:
                if path=='/api/review/session':return self.respond({'unlocked':True})
                if path=='/api/review/cases':return self.respond(self.reviews.listing())
                if path=='/api/review/export':return self.respond(self.reviews.export())
                if path.startswith('/api/review/cases/'):return self.respond(self.reviews.detail(path.removeprefix('/api/review/cases/')))
            except KeyError:return self.respond({'error':'Example not found'},404)
            except (OSError,ValueError):return self.respond({'error':'Review dataset unavailable'},503)
            return self.respond({'error':'Not found'},404)
        if path.startswith('/api/'):
            if path=='/api/project-plan':
                try:return self.respond(public_project_plan())
                except (OSError,ValueError,KeyError,TypeError):return self.respond({'error':'Project plan unavailable'},503)
            self.history.sync()
            if path=='/api/runs':
                params=parse_qs(parsed.query)
                try:
                    value=self.history.list(q=params.get('q',[''])[0],status=params.get('status',[''])[0],kind=params.get('kind',[''])[0],limit=int(params.get('limit',['50'])[0]),offset=int(params.get('offset',['0'])[0]))
                except ValueError:return self.respond({'error':'Invalid paging parameters'},400)
                return self.respond(value)
            if path.startswith('/api/runs/'):
                rid=path.removeprefix('/api/runs/')
                if len(rid)!=20 or any(c not in '0123456789abcdef' for c in rid):return self.respond({'error':'Run not found'},404)
                value=self.history.detail(rid);return self.respond(value if value else {'error':'Run not found'},200 if value else 404)
            return self.respond({'error':'Not found'},404)
        if path=='/runs':path='/runs.html';self.path='/runs.html'
        target=(REPO/'site'/path.lstrip('/')).resolve()
        if path=='/':target=REPO/'site/index.html'
        if not target.is_relative_to((REPO/'site').resolve()) or not target.is_file() or target.suffix not in ('.html','.css','.js','.ttf','.woff','.woff2','.svg','.png','.ico'):
            return self.send_error(404)
        return super().do_GET()
    def do_POST(self):
        path=unquote(urlsplit(self.path).path)
        if path=='/api/review/session':
            if not self.review_authorized():return self.respond({'error':'Review access required'},401)
            self.send_response(200);self.send_header('Cache-Control','no-store');self.set_review_cookie();self.send_header('Content-Length','0');self.end_headers();return
        if not path.startswith('/api/review/cases/') or self.reviews is None:return self.respond({'error':'Read-only endpoint'},405)
        if not self.review_authorized():return self.respond({'error':'Review access required'},401)
        if not self.reviews.authorized(self.headers.get('Authorization')):
            origin=urlsplit(self.headers.get('Origin',''))
            if origin.scheme not in ('https','http') or origin.netloc!=self.headers.get('Host'):return self.respond({'error':'Same-site review request required'},403)
        if self.headers.get('Content-Type','').split(';')[0]!='application/json':return self.respond({'error':'JSON required'},415)
        try:
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<=12000:return self.respond({'error':'Invalid request size'},413)
            value=json.loads(self.rfile.read(size))
            if not isinstance(value,dict):raise ValueError('Expected an object')
            return self.respond(self.reviews.save(path.removeprefix('/api/review/cases/'),value))
        except ReviewConflict as exc:return self.respond({'error':str(exc)},409)
        except KeyError:return self.respond({'error':'Example not found'},404)
        except (ValueError,TypeError) as exc:return self.respond({'error':str(exc)},400)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--port',type=int,default=8788);parser.add_argument('--db',default=str(DEFAULT_DB));args=parser.parse_args()
    history=History(args.db);history.sync(force=True);reviews=Reviews(history)
    server=ThreadingHTTPServer(('127.0.0.1',args.port),partial(Handler,history=history,reviews=reviews))
    stop=threading.Event()
    def index_loop():
        while not stop.wait(2):history.sync()
    indexer=threading.Thread(target=index_loop,daemon=True,name='history-indexer');indexer.start()
    print(f'Yus dashboard http://127.0.0.1:{args.port}/runs.html',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:stop.set();server.server_close();indexer.join(timeout=3)

if __name__=='__main__':main()
