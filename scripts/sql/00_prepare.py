"""Prepare Spider for training: copy the needed databases, make altered copies for test-suite checks,
render each database's schema, and drop training questions whose reference query fails or returns nothing.

    python scripts/sql/00_prepare.py --config configs/sql/spider.yaml
"""
import argparse
import json
import os
import random
import shutil
import sqlite3
import zlib
from collections import Counter

from kwa.config import load_config
from kwa.io import write_jsonl
from t2s.data import schema_text
from t2s.sqlexec import run_gold


def make_variant(src: str, dst: str, drop: float, seed: int) -> None:
    """Copy a database and delete a random share of the rows of every table, keeping foreign keys
    consistent: rows that point at a deleted row are deleted too (repeated until nothing changes).
    Without this, a correct query that joins through a foreign key would see orphaned rows in the copy
    and look wrong."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copyfile(src, dst)
    rng = random.Random(seed)
    con = sqlite3.connect(dst)
    tables = [t for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
    lower = {t.lower(): t for t in tables}
    fks = []   # (child table, child column, parent table, parent column)
    for t in tables:
        for row in con.execute(f'PRAGMA foreign_key_list("{t}")'):
            parent, child_col, parent_col = lower.get(row[2].lower()), row[3], row[4]
            if parent:
                fks.append((t, child_col, parent, parent_col))
    for t in tables:
        try:
            ids = [r for (r,) in con.execute(f'SELECT rowid FROM "{t}"')]
        except sqlite3.Error:
            continue   # WITHOUT ROWID table: leave it as it is
        gone = [(i,) for i in ids if rng.random() < drop]
        con.executemany(f'DELETE FROM "{t}" WHERE rowid = ?', gone)
    # Cascade: remove rows whose foreign key now points at a missing row (only rows that pointed at
    # an existing row in the original, so the original's own orphans are left as they are).
    orig = sqlite3.connect(f"file:{src}?mode=ro", uri=True)
    for _ in range(20):
        changed = 0
        for child, ccol, parent, pcol in fks:
            if pcol is None:
                continue
            try:
                had = {v for (v,) in orig.execute(f'SELECT DISTINCT "{pcol}" FROM "{parent}"')}
                have = {v for (v,) in con.execute(f'SELECT DISTINCT "{pcol}" FROM "{parent}"')}
                missing = [(v,) for v in had - have]
                for chunk in range(0, len(missing), 500):
                    part = missing[chunk:chunk + 500]
                    q = f'DELETE FROM "{child}" WHERE "{ccol}" IN ({",".join("?" * len(part))})'
                    changed += con.execute(q, [v for (v,) in part]).rowcount
            except sqlite3.Error:
                continue
        if not changed:
            break
    orig.close()
    con.commit()
    con.execute("VACUUM")
    con.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    d = cfg["data"]
    raw, root = d["raw"], d["root"]
    exclude = set(d.get("exclude_dbs") or [])

    splits = {"train": [], "dev": []}
    for name, files in (("train", ["train_spider.json"]), ("dev", ["dev.json"])):
        for fname in files:
            with open(os.path.join(raw, fname)) as f:
                splits[name] += [e for e in json.load(f) if e["db_id"] not in exclude]
    if d.get("n_train"):
        splits["train"] = splits["train"][: d["n_train"]]
    if d.get("n_dev"):
        splits["dev"] = splits["dev"][: d["n_dev"]]

    dbs = sorted({e["db_id"] for s in splits.values() for e in s})
    print(f"{len(dbs)} databases")
    schemas = {}
    for i, db in enumerate(dbs):
        src = os.path.join(raw, "database", db, f"{db}.sqlite")
        dst = os.path.join(root, "database", db, f"{db}.sqlite")
        if not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(src, dst)
        for v in range(d["n_variants"]):
            vdst = os.path.join(root, "variants", db, f"v{v}.sqlite")
            if not os.path.exists(vdst):
                make_variant(src, vdst, d["variant_drop"], seed=zlib.crc32(f"{cfg['seed']}:{db}:{v}".encode()))
        schemas[db] = schema_text(dst, d["sample_rows"])
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(dbs)}")
    with open(os.path.join(root, "schemas.json"), "w") as f:
        json.dump(schemas, f)

    for name, rows in splits.items():
        out, why = [], Counter()
        for i, e in enumerate(rows):
            gold = e["query"].strip().rstrip(";")
            res = run_gold(os.path.join(root, "database", e["db_id"], f"{e['db_id']}.sqlite"), gold)
            if not res.ok:
                why["reference query fails"] += 1
                if name == "train":
                    continue
            elif not res.rows:
                why["empty result"] += 1
                if name == "train":   # any query returning nothing would count as correct
                    continue
            out.append({"id": f"{name}-{i}", "db_id": e["db_id"], "question": e["question"], "gold": gold})
        write_jsonl(os.path.join(root, f"{name}.jsonl"), out)
        print(f"{name}: kept {len(out)} of {len(rows)} ({dict(why) or 'all fine'}{', kept for comparability' if name == 'dev' and why else ''})")


if __name__ == "__main__":
    main()
