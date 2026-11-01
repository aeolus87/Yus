import json
import shutil
import threading
from functools import partial
from http.server import ThreadingHTTPServer
from urllib.request import urlopen,Request
from urllib.error import HTTPError

import pytest
from yus.run_history import History,REPO
from yus.seed_repair import DATASET
from yus.data_review import Reviews,ReviewConflict
from yus.dashboard_server import Handler


def fixture(tmp_path):
    target=tmp_path/DATASET;target.parent.mkdir(parents=True);shutil.copyfile(REPO/DATASET,target)
    history=History(tmp_path/'records.sqlite3',repo=tmp_path)
    return Reviews(history)


def payload(detail,**extra):
    return {'dataset_sha256':detail['dataset_sha256'],'expected_revision':detail['revision'],'decision':'reviewed',
            'selected_ids':[detail['options'][0]['id']],'none_valid':False,'note':'Owner test note','ai_label_seen':False,**extra}


def test_annotations_are_append_only_durable_and_do_not_rewrite_labels(tmp_path):
    reviews=fixture(tmp_path);before=reviews.path.read_bytes();case=reviews.listing()['cases'][0];d=reviews.detail(case['id'])
    reviews.save(case['id'],payload(d));saved=reviews.detail(case['id']);assert len(saved['history'])==1
    reviews.save(case['id'],payload(saved,selected_ids=[],none_valid=True));reopened=Reviews(reviews.history)
    assert reopened.detail(case['id'])['review']['selected_ids']==[]
    assert len(reopened.detail(case['id'])['history'])==2
    assert reopened.listing()['reviewed']==1 and reviews.path.read_bytes()==before
    assert reviews.key==reopened.key and reviews.authorized('Bearer '+reviews.key)
    assert not reviews.authorized('Bearer wrong')


@pytest.mark.parametrize('changes',[{'selected_ids':[]},{'selected_ids':['missing']},{'none_valid':True},{'selected_ids':'wrong'}, {'ai_label_seen':'false'},{'note':'x'*2001}])
def test_invalid_or_implicit_empty_reviews_are_rejected(tmp_path,changes):
    reviews=fixture(tmp_path);d=reviews.detail(reviews.listing()['cases'][0]['id'])
    with pytest.raises(ValueError):reviews.save(d['id'],payload(d,**changes))
    assert reviews.listing()['reviewed']==0


def test_stale_tab_and_changed_dataset_are_rejected_and_unsure_is_not_reviewed(tmp_path):
    reviews=fixture(tmp_path);d=reviews.detail(reviews.listing()['cases'][0]['id'])
    reviews.save(d['id'],payload(d,decision='unsure',selected_ids=[]))
    assert reviews.listing()['unsure']==1 and reviews.listing()['reviewed']==0
    with pytest.raises(ReviewConflict):reviews.save(d['id'],payload(d))
    saved=reviews.detail(d['id'])
    with pytest.raises(ReviewConflict):reviews.save(d['id'],payload(saved,dataset_sha256='old'))
    assert reviews.export()['latest_reviews'][0]['decision']=='unsure'


def test_http_requires_key_for_read_save_and_export_and_rejects_cross_site_form(tmp_path):
    reviews=fixture(tmp_path);server=ThreadingHTTPServer(('127.0.0.1',0),partial(Handler,history=reviews.history,reviews=reviews))
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start();base=f'http://127.0.0.1:{server.server_port}'
    headers={'Authorization':'Bearer '+reviews.key,'Content-Type':'application/json'}
    try:
        for path in ['cases','export']:
            with pytest.raises(HTTPError) as exc:urlopen(base+'/api/review/'+path)
            assert exc.value.code==401
        with urlopen(Request(base+'/api/review/cases',headers=headers)) as r:listing=json.load(r)
        d=reviews.detail(listing['cases'][0]['id']);url=base+'/api/review/cases/'+d['id'];body=json.dumps(payload(d)).encode()
        with pytest.raises(HTTPError) as exc:urlopen(Request(url,data=body,headers={'Content-Type':'application/json'}))
        assert exc.value.code==401
        with pytest.raises(HTTPError) as exc:urlopen(Request(url,data=body,headers={**headers,'Content-Type':'text/plain'}))
        assert exc.value.code==415
        with urlopen(Request(url,data=body,headers=headers)) as r:assert json.load(r)['saved']
        with pytest.raises(HTTPError) as exc:urlopen(Request(url,data=body,headers=headers))
        assert exc.value.code==409
        with urlopen(Request(base+'/api/review/export',headers=headers)) as r:assert len(json.load(r)['history'])==1
    finally:server.shutdown();server.server_close();thread.join(timeout=2)


def test_personal_entry_link_sets_durable_cookie_and_cookie_saves_need_same_origin(tmp_path):
    import http.client
    reviews=fixture(tmp_path);server=ThreadingHTTPServer(('127.0.0.1',0),partial(Handler,history=reviews.history,reviews=reviews))
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    host=f'127.0.0.1:{server.server_port}'
    conn=http.client.HTTPConnection(host)
    try:
        conn.request('GET','/review.html?access='+reviews.key);response=conn.getresponse()
        assert response.status==303 and response.getheader('Location')=='/review.html'
        cookie=response.getheader('Set-Cookie');response.read()
        assert all(flag in cookie for flag in ['HttpOnly','Secure','SameSite=Strict','Max-Age=2592000'])
        cookie=cookie.split(';')[0]
        # A fresh tab can read using only the browser cookie, without sessionStorage.
        conn.request('GET','/api/review/cases',headers={'Cookie':cookie});response=conn.getresponse();listing=json.loads(response.read());assert response.status==200
        d=reviews.detail(listing['cases'][0]['id']);body=json.dumps(payload(d))
        conn.request('POST','/api/review/cases/'+d['id'],body,{'Cookie':cookie,'Content-Type':'application/json','Origin':'https://unrelated.example'})
        response=conn.getresponse();assert response.status==403;response.read()
        conn.request('POST','/api/review/cases/'+d['id'],body,{'Cookie':cookie,'Content-Type':'application/json','Origin':'https://'+host})
        response=conn.getresponse();assert response.status==200;assert json.loads(response.read())['saved']
        conn.request('GET','/review.html?access=wrong');response=conn.getresponse();assert response.status==401;response.read()
    finally:conn.close();server.shutdown();server.server_close();thread.join(timeout=2)
