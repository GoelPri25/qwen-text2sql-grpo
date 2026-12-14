"""Re-score saved evaluation answers (results/<name>.jsonl) without generating again, e.g. after the
altered database copies change. Rewrites results/<name>.summary.json and .jsonl."""
import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from kwa.config import load_config, run_path
from kwa.io import read_jsonl, write_jsonl
from t2s.run import eval_one


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    rows = read_jsonl(run_path(cfg, "results", f"{args.name}.jsonl"))
    with open(run_path(cfg, "results", f"{args.name}.summary.json")) as f:
        old = json.load(f)
    with ThreadPoolExecutor(8) as pool:
        res = list(pool.map(lambda r: eval_one(cfg, r, r["text"], cfg["eval"]["variants"]), rows))
    n = len(rows)
    outcomes = Counter(r["outcome"] for r in res)
    summary = {**old, "execution_accuracy": sum(r["exec_correct"] for r in res) / n,
               "test_suite_accuracy": sum(r["suite_correct"] for r in res) / n,
               "error_rate": (outcomes["error"] + outcomes["timeout"]) / n,
               "malformed_rate": outcomes["malformed"] / n, "outcomes": dict(outcomes)}
    keep = ("id", "db_id", "question", "gold", "text")
    write_jsonl(run_path(cfg, "results", f"{args.name}.jsonl"), [{**{k: r[k] for k in keep}, **x} for r, x in zip(rows, res)])
    with open(run_path(cfg, "results", f"{args.name}.summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
