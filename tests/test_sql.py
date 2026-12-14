import sqlite3

import pytest

from t2s.prompts import format_completion, parse
from t2s.rewards import query_tables, schema_valid, score
from t2s.sqlexec import check_query, results_match, run_sql


@pytest.fixture()
def db(tmp_path):
    """A tiny database, an altered copy, and the config the reward needs."""
    root = tmp_path / "data"
    paths = []
    for name, extra in (("database/shop/shop.sqlite", True), ("variants/shop/v0.sqlite", False)):
        p = root / name
        p.parent.mkdir(parents=True)
        con = sqlite3.connect(p)
        con.executescript("""
            CREATE TABLE customer (id INTEGER PRIMARY KEY, name TEXT, age INTEGER);
            CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, total REAL);
            INSERT INTO customer VALUES (1, 'Ann', 30), (2, 'Bob', 17), (3, 'Cy', 25);
            INSERT INTO orders VALUES (1, 1, 10.0), (2, 1, 5.5), (3, 3, 7.25);
        """)
        if not extra:   # the altered copy has a 19-year-old, which tells "> 18" and "> 21" apart
            con.execute("INSERT INTO customer VALUES (4, 'Di', 19)")
        con.commit()
        con.close()
        paths.append(str(p))
    cfg = {"data": {"root": str(root)},
           "reward": {"correct": 1.0, "wrong": 0.0, "error": -0.5, "malformed": -0.5, "format_bonus": 0.1,
                      "timeout_s": 2.0, "steps": True, "step_schema": 0.05, "step_consistent": 0.05,
                      "step_tables_f1": 0.1}}
    return paths, cfg


def test_results_match():
    assert results_match(((1, "a"), (2, "b")), ((2, "b"), (1, "a")))            # row order ignored
    assert not results_match(((1, "a"), (2, "b")), ((2, "b"), (1, "a")), ordered=True)
    assert results_match((("a", 1),), ((1, "a"),))                               # column order ignored
    assert results_match(((5,),), ((5.0,),))                                     # 5 == 5.0
    assert not results_match(((1,), (1,)), ((1,),))                              # duplicates count
    assert not results_match(((1, 2),), ((1,),))
    assert results_match((), ())


def test_run_sql_is_read_only_and_safe(db):
    paths, _ = db
    assert run_sql(paths[0], "SELECT count(*) FROM customer").rows == ((3,),)
    assert not run_sql(paths[0], "DELETE FROM customer").ok
    assert not run_sql(paths[0], "DROP TABLE customer").ok
    assert not run_sql(paths[0], "SELECT 1; SELECT 2").ok
    assert not run_sql(paths[0], "SELEC nonsense").ok
    slow = run_sql(paths[0], "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT max(x) FROM c",
                   timeout=0.5)
    assert slow.timed_out
    assert run_sql(paths[0], "SELECT count(*) FROM customer").rows == ((3,),)   # nothing was deleted


def test_check_query_uses_altered_copies(db):
    paths, _ = db
    gold = "SELECT name FROM customer WHERE age > 18"
    assert check_query("SELECT name FROM customer WHERE age >= 19", gold, paths) == "correct"
    # Same rows as the reference on the original database, but not on the copy with a 19-year-old.
    assert check_query("SELECT name FROM customer WHERE age > 21", gold, paths[:1]) == "correct"
    assert check_query("SELECT name FROM customer WHERE age > 21", gold, paths) == "wrong"
    assert check_query("SELECT nam FROM customer", gold, paths) == "error"


def test_parse():
    text = format_completion("Tables: customer, orders\njoin on customer_id", "SELECT 1;")
    p = parse(text)
    assert p == {"sql": "SELECT 1", "well_formed": True, "stated_tables": {"customer", "orders"}}
    fenced = parse("<reasoning>\nTables: x\nplan\n</reasoning>\n<sql>\n```sql\nSELECT 2\n```\n</sql>")
    assert fenced["sql"] == "SELECT 2" and fenced["well_formed"]
    assert parse("SELECT 1")["sql"] is None
    assert not parse("<sql>SELECT 1</sql>")["well_formed"]                    # no reasoning
    assert not parse(text + "\nthanks")["well_formed"]


def test_schema_checks(db):
    paths, _ = db
    from t2s.data import schema_catalog
    cat = schema_catalog(paths[0])
    assert schema_valid("SELECT T1.name FROM customer AS T1 JOIN orders AS T2 ON T1.id = T2.customer_id", cat)
    assert schema_valid("SELECT name, count(*) AS n FROM customer GROUP BY name ORDER BY n", cat)
    assert not schema_valid("SELECT email FROM customer", cat)
    assert not schema_valid("SELECT * FROM users", cat)
    assert not schema_valid("SELECT T1.total FROM customer AS T1", cat)
    assert query_tables("SELECT a FROM customer JOIN orders ON 1") == {"customer", "orders"}
    assert query_tables("WITH t AS (SELECT 1 AS a) SELECT a FROM t") == set()


def test_score(db):
    _, cfg = db
    gold = "SELECT name FROM customer WHERE age > 18"
    right = format_completion("Tables: customer\nfilter adults", "SELECT name FROM customer WHERE age >= 19")
    lucky = format_completion("Tables: customer\nfilter", "SELECT name FROM customer WHERE age > 21")
    broken = format_completion("Tables: customer\nfilter", "SELECT nam FROM customer")
    s = lambda t: score(t, "shop", gold, cfg, n_variants=1)
    assert s(right)["outcome"] == "correct" and s(right)["reward"] == pytest.approx(1.0 + 0.1 + 0.05 + 0.05)
    assert s(lucky)["outcome"] == "wrong"
    assert s(lucky)["reward"] == pytest.approx(0.0 + 0.1 + 0.05 + 0.05 + 0.1)   # tables match the reference
    assert s(broken)["outcome"] == "error" and s(broken)["reward"] == pytest.approx(-0.5 + 0.1 + 0.05)
    assert s("no sql here")["reward"] == -0.5
    # A correct answer always beats every wrong one.
    assert s(right)["reward"] > s(lucky)["reward"] + 0.5
    cfg["reward"]["steps"] = False
    assert s(lucky)["reward"] == pytest.approx(0.1)
