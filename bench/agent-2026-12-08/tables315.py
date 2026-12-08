# STATUS 315 step 5: tables + name columns in copy310 sqlite
import sqlite3
db = sqlite3.connect(r'J:\ShadowZero\bench\nsys-copy310.sqlite')
tabs = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()]
print('\n'.join(tabs))
for t in tabs:
    cols = [c[1] for c in db.execute(f'PRAGMA table_info({t})').fetchall()]
    if any('value' in c.lower() or 'string' in c.lower() or 'name' in c.lower() for c in cols):
        try:
            n = db.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
        except sqlite3.OperationalError:
            n = '?'
        print(f'>>> {t} cols={cols} rows={n}')
