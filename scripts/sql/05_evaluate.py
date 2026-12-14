"""Evaluate a model on the Spider dev set (greedy decoding): execution accuracy on the original
databases, and test-suite accuracy (original plus altered copies).

    python scripts/sql/05_evaluate.py --config configs/sql/spider.yaml --stage base
    python scripts/sql/05_evaluate.py --config configs/sql/spider.yaml --model runs/.../grpo --name grpo
"""
import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from kwa.config import load_config, run_path
from kwa.generate import LocalModel
from kwa.io import write_jsonl
from t2s.run import eval_one, prompts_for

STAGES = {"base": None, "sft": "sft-merged", "grpo": "grpo", "grpo_steps": "grpo_steps", "grpo_nosft": "grpo_nosft"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", choices=list(STAGES))
    ap.add_argument("--model", help="or a model / adapter path")
    ap.add_argument("--name")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    cfg = load_config(args.config)
    path = args.model or (cfg["model"]["local"] if STAGES[args.stage] is None else run_path(cfg, STAGES[args.stage]))
    name = args.name or args.stage
    g = cfg["generation"]

    model = LocalModel(path, g["backend"], g["batch_size"], cfg["seed"])
    rows, prompts = prompts_for(cfg, model.tokenizer, "dev", args.limit)
    texts = [o[0] for o in model.generate(prompts, max_new_tokens=g["max_new_tokens"])]
    n_var = cfg["eval"]["variants"]
    with ThreadPoolExecutor(16) as pool:
        res = list(pool.map(lambda a: eval_one(cfg, a[0], a[1], n_var), zip(rows, texts)))

    n = len(rows)
    outcomes = Counter(r["outcome"] for r in res)
    summary = {
        "model": path, "n": n,
        "execution_accuracy": sum(r["exec_correct"] for r in res) / n,
        "test_suite_accuracy": sum(r["suite_correct"] for r in res) / n,
        "error_rate": (outcomes["error"] + outcomes["timeout"]) / n,
        "malformed_rate": outcomes["malformed"] / n,
        "well_formed_rate": sum(r["well_formed"] for r in res) / n,
        "mean_tokens": sum(model.count_tokens(t) for t in texts) / n,
        "outcomes": dict(outcomes),
    }
    write_jsonl(run_path(cfg, "results", f"{name}.jsonl"),
                [{**row, **r, "text": t} for row, r, t in zip(rows, res, texts)])
    with open(run_path(cfg, "results", f"{name}.summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
