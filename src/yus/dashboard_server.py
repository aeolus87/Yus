"""Local read-only Yus journey/dashboard server backed by SQLite."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
import threading
from urllib.parse import urlsplit,parse_qs,unquote

from .run_history import History,REPO,DEFAULT_DB

class Handler(SimpleHTTPRequestHandler):
    def __init__(self,*args,history,**kwargs):self.history=history;super().__init__(*args,directory=str(REPO/'site'),**kwargs)
    def end_headers(self):
        self.send_header('X-Content-Type-Options','nosniff');self.send_header('Referrer-Policy','no-referrer')
        self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'self'; style-src 'self'; font-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        super().end_headers()
    def respond(self,value,status=200):
        raw=json.dumps(value,allow_nan=False).encode();self.send_response(status);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
    def do_GET(self):
        parsed=urlsplit(self.path);path=unquote(parsed.path)
        if path.startswith('/api/'):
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
    def do_POST(self):return self.respond({'error':'Read-only dashboard'},405)

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--port',type=int,default=8788);parser.add_argument('--db',default=str(DEFAULT_DB));args=parser.parse_args()
    history=History(args.db);history.sync(force=True)
    server=ThreadingHTTPServer(('127.0.0.1',args.port),partial(Handler,history=history))
    stop=threading.Event()
    def index_loop():
        while not stop.wait(2):history.sync()
    indexer=threading.Thread(target=index_loop,daemon=True,name='history-indexer');indexer.start()
    print(f'Yus dashboard http://127.0.0.1:{args.port}/runs.html',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:stop.set();server.server_close();indexer.join(timeout=3)

if __name__=='__main__':main()
