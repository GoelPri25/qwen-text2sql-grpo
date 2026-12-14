"""Rewards for Text-to-SQL GRPO.

Outcome (always): the query is run on the original database and its altered copies and compared with
the reference query's results.
    correct +1 | runs but wrong 0 | SQL error or timeout -0.5 | no <sql> block -0.5 | exact format +0.1
Reasoning steps (optional, `reward.steps: true`), small enough that a correct answer always beats a
wrong one:
    every table and column in the query exists in the schema   +0.05
    the "Tables:" line of the reasoning matches the query's tables +0.05
    wrong answers only: overlap (F1) of its tables with the reference query's tables, x0.1
"""
import functools
from concurrent.futures import ThreadPoolExecutor

import sqlglot
from sqlglot import exp

from .data import db_paths, schema_catalog
from .prompts import parse
from .sqlexec import check_query

OUTCOMES = ("correct", "wrong", "error", "timeout", "malformed")


@functools.lru_cache(maxsize=1000)
def _catalog(db_path: str) -> dict:
    return schema_catalog(db_path)


def query_tables(sql: str) -> set[str] | None:
    """Base tables a query reads (lowercase), or None if it does not parse."""
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except (sqlglot.errors.ParseError, sqlglot.errors.TokenError, ValueError):
        return None
    if tree is None:
        return None
    ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    return {t.name.lower() for t in tree.find_all(exp.Table) if t.name and t.name.lower() not in ctes}


def schema_valid(sql: str, catalog: dict) -> bool:
    """Every table exists, and every column exists in some table the query reads (output aliases allowed)."""
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except (sqlglot.errors.ParseError, sqlglot.errors.TokenError, ValueError):
        return False
    if tree is None:
        return False
    ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    alias_to_table, used = {}, set()
    for t in tree.find_all(exp.Table):
        name = t.name.lower()
        if not name or name in ctes:
            continue
        if name not in catalog:
            return False
        used.add(name)
        alias_to_table[(t.alias or name).lower()] = name
        alias_to_table[name] = name
    out_aliases = {a.alias.lower() for a in tree.find_all(exp.Alias) if a.alias}
    sub_aliases = {s.alias.lower() for s in tree.find_all(exp.Subquery) if s.alias}
    all_cols = set().union(*(catalog[t] for t in used)) if used else set()
    for c in tree.find_all(exp.Column):
        col, qual = c.name.lower(), (c.table or "").lower()
        if not col or col == "*":
            continue
        if qual:
            if qual in sub_aliases or qual in ctes:
                continue
            table = alias_to_table.get(qual)
            if table is None or col not in catalog[table]:
                return False
        elif col not in all_cols and col not in out_aliases and not ctes and not sub_aliases:
            return False
    return True


def _f1(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return 0.0 if inter == 0 else 2 * inter / (len(a) + len(b))


def score(text: str, db_id: str, gold: str, cfg: dict, n_variants: int) -> dict:
    """{outcome, reward, well_formed, step}: the full breakdown for one completion."""
    r = cfg["reward"]
    root = cfg["data"]["root"]
    p = parse(text)
    fmt = r["format_bonus"] if p["well_formed"] else 0.0
    if p["sql"] is None:
        return {"outcome": "malformed", "reward": r["malformed"], "well_formed": False, "step": 0.0}
    paths = db_paths(root, db_id, n_variants)
    outcome = check_query(p["sql"], gold, paths, timeout=r["timeout_s"])
    base = {"correct": r["correct"], "wrong": r["wrong"], "error": r["error"], "timeout": r["error"]}[outcome]
    step = 0.0
    if r.get("steps"):
        catalog = _catalog(paths[0])
        tables = query_tables(p["sql"])
        if schema_valid(p["sql"], catalog):
            step += r["step_schema"]
        if tables is not None and p["stated_tables"] is not None and tables == p["stated_tables"]:
            step += r["step_consistent"]
        if outcome == "wrong":
            gold_tables = query_tables(gold) or set()
            step += r["step_tables_f1"] * _f1(tables or set(), gold_tables)
    return {"outcome": outcome, "reward": base + fmt + step, "well_formed": p["well_formed"], "step": step}


def _text(completion) -> str:
    if isinstance(completion, list):
        return completion[-1]["content"] if completion else ""
    return completion


def make_reward_funcs(cfg: dict):
    """(funcs, weights) for TRL's GRPOTrainer. The first carries the whole reward; the rest are monitors
    (weight 0) that show up in the training logs."""
    n_var = cfg["reward"]["variants"]
    pool = ThreadPoolExecutor(cfg["reward"].get("workers", 16))
    cache = {}

    def _scores(completions, db_id, gold):
        key = tuple(map(_text, completions)), tuple(db_id)
        if key not in cache:
            cache.clear()
            cache[key] = list(pool.map(lambda a: score(_text(a[0]), a[1], a[2], cfg, n_var),
                                       zip(completions, db_id, gold)))
        return cache[key]

    def sql_reward(prompts, completions, db_id, gold, **_):
        return [s["reward"] for s in _scores(completions, db_id, gold)]

    def _monitor(name, fn):
        def f(prompts, completions, db_id, gold, **_):
            return [fn(s) for s in _scores(completions, db_id, gold)]
        f.__name__ = name
        return f

    monitors = [_monitor(f"{o}_rate", lambda s, o=o: float(s["outcome"] == o)) for o in OUTCOMES]
    monitors.append(_monitor("well_formed_rate", lambda s: float(s["well_formed"])))
    monitors.append(_monitor("step_reward", lambda s: s["step"]))
    return [sql_reward, *monitors], [1.0] + [0.0] * len(monitors)
