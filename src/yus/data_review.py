"""Owner annotation records, kept apart from provisional AI labels."""
import hashlib
import hmac
from http.cookies import SimpleCookie
import json
from pathlib import Path
import secrets
import os

from .seed_repair import DATASET
from .run_history import now


class ReviewConflict(ValueError):
    pass


class Reviews:
    def __init__(self, history):
        self.history = history
        self.path = history.repo / DATASET
        self.key_path = Path(str(history.db) + '.review-key')
        try:
            fd = os.open(self.key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            pass
        else:
            with os.fdopen(fd, 'w') as f:
                f.write(secrets.token_urlsafe(32))
        self.key = self.key_path.read_text().strip()
        if len(self.key) < 32:
            raise ValueError('Invalid owner review key')
        with history.connect() as c:
            c.execute('''CREATE TABLE IF NOT EXISTS data_reviews(
                revision INTEGER PRIMARY KEY AUTOINCREMENT, dataset_sha256 TEXT NOT NULL,
                case_id TEXT NOT NULL, recorded_at TEXT NOT NULL, decision TEXT NOT NULL,
                selected_ids TEXT NOT NULL, note TEXT NOT NULL, ai_label_seen INTEGER NOT NULL,
                reviewer TEXT NOT NULL)''')
            c.execute('CREATE INDEX IF NOT EXISTS review_case ON data_reviews(dataset_sha256,case_id,revision)')

    def session_token(self):
        return hmac.new(self.key.encode(), b'yus-owner-review-session-v1', hashlib.sha256).hexdigest()

    def authorized(self, header, cookie=None):
        if secrets.compare_digest(header or '', 'Bearer ' + self.key):return True
        try:
            cookies=SimpleCookie();cookies.load(cookie or '')
            value=cookies.get('yus_review')
            return value is not None and secrets.compare_digest(value.value,self.session_token())
        except (ValueError,TypeError):return False

    def dataset(self):
        blob = self.path.read_bytes()
        return hashlib.sha256(blob).hexdigest(), json.loads(blob)

    def snapshot(self):
        digest, data = self.dataset()
        with self.history.connect() as c:
            rows = c.execute('''SELECT * FROM data_reviews WHERE dataset_sha256=? ORDER BY revision''', (digest,)).fetchall()
        latest = {r['case_id']: self.record(r) for r in rows}
        return digest, data, latest

    @staticmethod
    def record(row):
        result = dict(row)
        result['selected_ids'] = json.loads(result['selected_ids'])
        result['ai_label_seen'] = bool(result['ai_label_seen'])
        return result

    def listing(self):
        digest, data, latest = self.snapshot()
        return {'dataset_sha256': digest, 'total': len(data['cases']),
                'reviewed': sum(r['decision'] == 'reviewed' for r in latest.values()),
                'unsure': sum(r['decision'] == 'unsure' for r in latest.values()),
                'cases': [{'id': r['id'], 'request': r['request'], 'decision': latest.get(r['id'], {}).get('decision', 'unreviewed')}
                          for r in data['cases']]}

    def detail(self, case_id):
        digest, data, latest = self.snapshot()
        case = next((r for r in data['cases'] if r['id'] == case_id), None)
        if case is None:
            raise KeyError(case_id)
        review = latest.get(case_id)
        with self.history.connect() as c:
            history = [self.record(r) for r in c.execute('SELECT * FROM data_reviews WHERE dataset_sha256=? AND case_id=? ORDER BY revision DESC', (digest, case_id))]
        return {'dataset_sha256': digest, 'id': case_id, 'request': case['request'], 'options': case['options'],
                'ai_valid_ids': case['valid_option_ids'], 'ai_reason': case.get('review_evidence', {}).get('reason', ''),
                'source': case['provenance']['source'], 'review': review, 'revision': review['revision'] if review else 0,
                'history': history}

    def save(self, case_id, value):
        digest, data = self.dataset()
        case = next((r for r in data['cases'] if r['id'] == case_id), None)
        if case is None:
            raise KeyError(case_id)
        if value.get('dataset_sha256') != digest:
            raise ReviewConflict('The dataset changed. Reload this example before saving.')
        decision, ids, note = value.get('decision'), value.get('selected_ids'), value.get('note', '')
        if decision not in ('reviewed', 'unsure') or not isinstance(ids, list) or any(not isinstance(i, str) for i in ids) or len(ids) != len(set(ids)) or not set(ids) <= {o['id'] for o in case['options']}:
            raise ValueError('Choose valid actions or mark the example unsure.')
        if type(value.get('none_valid')) is not bool or type(value.get('ai_label_seen')) is not bool or type(value.get('expected_revision')) is not int:
            raise ValueError('Explicit selection and revision fields are required.')
        if decision == 'reviewed' and (bool(ids) == value['none_valid']):
            raise ValueError('Select actions OR explicitly select None of these actions.')
        if not isinstance(note, str) or len(note) > 2000:
            raise ValueError('Notes must be text of at most 2000 characters.')
        with self.history.connect() as c:
            c.execute('BEGIN IMMEDIATE')
            current = c.execute('SELECT max(revision) FROM data_reviews WHERE dataset_sha256=? AND case_id=?', (digest, case_id)).fetchone()[0] or 0
            if current != value['expected_revision']:
                raise ReviewConflict('A newer review was saved. Reload before changing it.')
            cursor = c.execute('INSERT INTO data_reviews(dataset_sha256,case_id,recorded_at,decision,selected_ids,note,ai_label_seen,reviewer) VALUES(?,?,?,?,?,?,?,?)',
                               (digest, case_id, now(), decision, json.dumps(ids), note, int(value['ai_label_seen']), 'owner'))
            revision = cursor.lastrowid
        return {'saved': True, 'revision': revision}

    def export(self):
        digest, data, latest = self.snapshot()
        with self.history.connect() as c:
            history = [self.record(r) for r in c.execute('SELECT * FROM data_reviews WHERE dataset_sha256=? ORDER BY revision', (digest,))]
        return {'dataset_sha256': digest, 'scope': 'Owner annotations; not automatic corpus qualification or training authorization.',
                'total_cases': len(data['cases']), 'latest_reviews': list(latest.values()), 'history': history}
