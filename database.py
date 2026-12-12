import sqlite3
import json
from pathlib import Path
from contextlib import contextmanager
from datetime import datetime

DB_PATH = Path(__file__).resolve().parent / 'database' / 'newsai.db'

@contextmanager
def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=15)
    conn.row_factory = sqlite3.Row
    try:
        with conn:
            yield conn
    finally:
        conn.close()

def init_db():
    with connect() as conn:
        conn.execute('''CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL, original_text TEXT NOT NULL,
            processed_text TEXT NOT NULL, category TEXT NOT NULL,
            confidence REAL NOT NULL, probabilities TEXT NOT NULL,
            word_count INTEGER NOT NULL, input_type TEXT NOT NULL,
            created_at TEXT NOT NULL)''')

def save_history(filename, text, cleaned, category, confidence, probabilities, input_type):
    with connect() as conn:
        conn.execute('''INSERT INTO history (filename, original_text, processed_text,
            category, confidence, probabilities, word_count, input_type, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)''',
            (filename, text, cleaned, category, float(confidence),
             json.dumps(probabilities, ensure_ascii=False), len(text.split()),
             input_type, datetime.now().isoformat(sep=' ', timespec='seconds')))

def stats():
    with connect() as conn:
        return dict(conn.execute('''SELECT COUNT(*) AS total,
            COUNT(CASE WHEN substr(created_at,1,10)=? THEN 1 END) AS today,
            COUNT(DISTINCT category) AS categories FROM history''',
            (datetime.now().date().isoformat(),)).fetchone())

def list_history(query='', category='', start='', end=''):
    with connect() as conn:
        return [dict(row) for row in conn.execute('''SELECT id, filename, category,
            confidence, word_count, input_type, created_at FROM history
            WHERE (instr(lower(filename),lower(?))>0 OR instr(lower(original_text),lower(?))>0)
            AND (?='' OR category=?) AND (?='' OR substr(created_at,1,10)>=?)
            AND (?='' OR substr(created_at,1,10)<=?) ORDER BY id DESC''',
            (query, query, category, category, start, start, end, end))]

def get_history(record_id):
    with connect() as conn:
        row = conn.execute('SELECT * FROM history WHERE id=?', (record_id,)).fetchone()
        return dict(row) if row else None

def delete_history(record_id):
    with connect() as conn:
        conn.execute('DELETE FROM history WHERE id=?', (record_id,))

def clear_history():
    with connect() as conn:
        conn.execute('DELETE FROM history')
