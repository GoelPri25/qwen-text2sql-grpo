"""Spider, prepared by scripts/sql/00_prepare.py into data_root:

    data_root/train.jsonl, dev.jsonl        {id, db_id, question, gold}
    data_root/schemas.json                  db_id -> schema text shown in the prompt
    data_root/database/<db>/<db>.sqlite     original databases
    data_root/variants/<db>/v<i>.sqlite     altered copies (random rows removed) for test-suite checks
"""
import json
import os
import sqlite3

from kwa.io import read_jsonl


def db_paths(root: str, db_id: str, n_variants: int) -> list[str]:
    """The original database first, then up to n_variants altered copies."""
    paths = [os.path.join(root, "database", db_id, f"{db_id}.sqlite")]
    for i in range(n_variants):
        p = os.path.join(root, "variants", db_id, f"v{i}.sqlite")
        if os.path.exists(p):
            paths.append(p)
    return paths


def load_split(root: str, split: str) -> list[dict]:
    return read_jsonl(os.path.join(root, f"{split}.jsonl"))


def load_schemas(root: str) -> dict[str, str]:
    with open(os.path.join(root, "schemas.json")) as f:
        return json.load(f)


def _short(v, n=40):
    s = repr(v) if not isinstance(v, str) else repr(v if len(v) <= n else v[:n] + "...")
    return s


def schema_text(db_path: str, sample_rows: int = 3) -> str:
    """CREATE TABLE statements (as stored in the database, with keys) plus a few example rows each."""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.text_factory = lambda b: b.decode("utf-8", errors="replace")
    parts = []
    tables = con.execute("SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' "
                         "ORDER BY name").fetchall()
    for name, ddl in tables:
        ddl = " ".join((ddl or f"CREATE TABLE {name} (...)").split())
        parts.append(ddl + ";")
        if sample_rows:
            try:
                cur = con.execute(f'SELECT * FROM "{name}" LIMIT {sample_rows}')
                cols = [d[0] for d in cur.description]
                rows = cur.fetchall()
            except sqlite3.Error:
                rows = []
            if rows:
                parts.append(f"/* {len(rows)} example rows from {name}: {', '.join(cols)}")
                parts += ["   " + ", ".join(_short(v) for v in r) for r in rows]
                parts.append("*/")
    con.close()
    return "\n".join(parts)


def schema_catalog(db_path: str) -> dict[str, set[str]]:
    """table name (lowercase) -> its column names (lowercase), for the reasoning-step checks."""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    out = {}
    for (name,) in con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"):
        cols = con.execute(f'PRAGMA table_info("{name}")').fetchall()
        out[name.lower()] = {c[1].lower() for c in cols}
    con.close()
    return out
