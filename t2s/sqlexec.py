"""Run SQL safely on SQLite and compare query results.

Queries run on a read-only connection with an authorizer that allows only reading, and a time limit.
Two results match when they hold the same rows, ignoring row order (unless the reference query has
ORDER BY), column names and column order, with numbers compared after rounding."""
import functools
import itertools
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass

_ALLOWED = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}
if hasattr(sqlite3, "SQLITE_RECURSIVE"):
    _ALLOWED.add(sqlite3.SQLITE_RECURSIVE)


@dataclass(frozen=True)
class ExecResult:
    ok: bool
    rows: tuple = ()
    error: str = ""
    timed_out: bool = False


def _authorizer(action, *_):
    return sqlite3.SQLITE_OK if action in _ALLOWED else sqlite3.SQLITE_DENY


def run_sql(db_path: str, sql: str, timeout: float = 5.0, max_rows: int = 100000) -> ExecResult:
    """Run one query read-only. More than `max_rows` rows counts as an error (a runaway query)."""
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)
    except sqlite3.Error as e:
        return ExecResult(False, error=f"connect: {e}")
    con.text_factory = lambda b: b.decode("utf-8", errors="replace")
    con.set_authorizer(_authorizer)
    deadline = time.monotonic() + timeout
    con.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 5000)
    try:
        rows = con.execute(sql).fetchmany(max_rows + 1)
        if len(rows) > max_rows:
            return ExecResult(False, error=f"more than {max_rows} rows")
        return ExecResult(True, tuple(tuple(r) for r in rows))
    except sqlite3.OperationalError as e:
        timed_out = "interrupted" in str(e)
        return ExecResult(False, error="timeout" if timed_out else str(e), timed_out=timed_out)
    except (sqlite3.Error, ValueError, OverflowError) as e:   # ValueError: e.g. several statements
        return ExecResult(False, error=str(e))
    finally:
        con.close()


@functools.lru_cache(maxsize=50000)
def run_gold(db_path: str, sql: str, timeout: float = 30.0) -> ExecResult:
    """Reference queries are run once per database and cached."""
    return run_sql(db_path, sql, timeout=timeout, max_rows=1000000)


def _norm(v):
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, float)):
        return round(float(v), 4)
    if isinstance(v, bytes):
        return v.hex()
    if isinstance(v, str):
        return v.strip()
    return v


def is_ordered(gold_sql: str) -> bool:
    return "order by" in " ".join(gold_sql.lower().split())


def results_match(pred: tuple, gold: tuple, ordered: bool = False, max_perms: int = 2000) -> bool:
    """Same rows, allowing the columns to come in a different order."""
    if len(pred) != len(gold):
        return False
    if not gold:
        return True
    ncol = len(gold[0])
    if any(len(r) != ncol for r in pred) or any(len(r) != ncol for r in gold):
        return False
    P = [tuple(_norm(v) for v in r) for r in pred]
    G = [tuple(_norm(v) for v in r) for r in gold]
    gcols = [Counter(r[i] for r in G) for i in range(ncol)]
    pcols = [Counter(r[j] for r in P) for j in range(ncol)]
    # Candidate source columns for each gold column: those holding the same multiset of values.
    cands = [[j for j in range(ncol) if pcols[j] == gcols[i]] for i in range(ncol)]
    if any(not c for c in cands):
        return False
    target = G if ordered else Counter(G)
    for n, perm in enumerate(itertools.product(*cands)):
        if n >= max_perms:
            break
        if len(set(perm)) < ncol:
            continue
        P2 = [tuple(r[j] for j in perm) for r in P]
        if (P2 if ordered else Counter(P2)) == target:
            return True
    return False


def check_query(sql: str, gold_sql: str, db_paths: list[str], timeout: float = 5.0) -> str:
    """'correct' if the query matches the reference on every database in db_paths (the original first,
    then its altered copies), else 'wrong', 'error' or 'timeout' (judged on the original database)."""
    ordered = is_ordered(gold_sql)
    for i, db in enumerate(db_paths):
        res = run_sql(db, sql, timeout=timeout)
        if not res.ok:
            if i == 0:
                return "timeout" if res.timed_out else "error"
            return "wrong"
        gold = run_gold(db, gold_sql)
        if not gold.ok or not results_match(res.rows, gold.rows, ordered):
            return "wrong"
    return "correct"
