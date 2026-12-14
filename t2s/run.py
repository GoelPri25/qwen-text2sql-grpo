"""Shared helpers for the Text-to-SQL scripts: build prompts for a split and score generated answers."""
from concurrent.futures import ThreadPoolExecutor

from .data import db_paths, load_schemas, load_split
from .prompts import parse, render
from .rewards import score
from .sqlexec import check_query


def prompts_for(cfg: dict, tokenizer, split: str, limit: int | None = None, max_tokens: int | None = None):
    """(rows, prompts) for a split; rows whose prompt is longer than max_tokens are left out."""
    root = cfg["data"]["root"]
    schemas = load_schemas(root)
    rows = load_split(root, split)[:limit]
    out_rows, prompts = [], []
    for r in rows:
        p = render(tokenizer, schemas[r["db_id"]], r["question"])
        if max_tokens and len(tokenizer.encode(p)) > max_tokens:
            continue
        out_rows.append(r)
        prompts.append(p)
    return out_rows, prompts


def score_many(cfg: dict, rows: list[dict], texts: list[str], n_variants: int, workers: int = 16) -> list[dict]:
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(lambda a: score(a[1], a[0]["db_id"], a[0]["gold"], cfg, n_variants), zip(rows, texts)))


def eval_one(cfg: dict, row: dict, text: str, n_variants: int) -> dict:
    """Execution accuracy on the original database only, and on the original plus altered copies."""
    p = parse(text)
    root, timeout = cfg["data"]["root"], cfg["reward"]["timeout_s"]
    paths = db_paths(root, row["db_id"], n_variants)
    if p["sql"] is None:
        return {"outcome": "malformed", "exec_correct": False, "suite_correct": False, "well_formed": False}
    orig = check_query(p["sql"], row["gold"], paths[:1], timeout)
    suite = check_query(p["sql"], row["gold"], paths, timeout) if orig == "correct" else orig
    return {"outcome": suite, "exec_correct": orig == "correct", "suite_correct": suite == "correct",
            "well_formed": p["well_formed"], "sql": p["sql"]}
