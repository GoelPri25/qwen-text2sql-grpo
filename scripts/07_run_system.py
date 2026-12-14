"""Run the real two-agent system: the local model routes each question (fast / think / escalate) and
escalations are sent to the cloud model (config `cloud`). Unlike 05_evaluate.py, nothing is simulated.

    # one question
    python scripts/07_run_system.py --config configs/gsm8k.yaml --stage grpo -q "A shop sells 3 pens for $2..."
    # chat in the terminal
    python scripts/07_run_system.py --config configs/gsm8k.yaml --stage grpo --interactive
    # end-to-end evaluation on the test questions, with real cloud calls and timings
    python scripts/07_run_system.py --config configs/gsm8k.yaml --stage grpo --eval --limit 200
"""
import argparse
import json

from kwa.config import load_config, run_path
from kwa.data import splits
from kwa.generate import LocalModel
from kwa.io import write_jsonl
from kwa.parsing import answers_match, format_number
from kwa.system import AskSystem, CloudAgent

STAGES = {"base": None, "sft": "sft-merged", "grpo": "grpo"}


def show(tr: dict) -> None:
    ans = "no answer" if tr["final_answer"] is None else format_number(tr["final_answer"])
    print(f"\nmode: {tr['mode'] or 'malformed'}  |  local tokens: {tr['local_tokens']}  |  "
          f"answered by: {tr['answered_by']}  |  answer: {ans}")
    print(f"--- local ({tr['local_seconds']:.1f}s)\n{tr['local_text'].strip()}")
    if tr["escalated"]:
        print(f"--- cloud ({tr['cloud_seconds']:.1f}s)\n{tr['cloud_text'].strip()}")


def evaluate(system: AskSystem, cfg: dict, limit: int | None, name: str) -> None:
    rows = splits(cfg)["test"][:limit]
    traces = system.run([r["question"] for r in rows], verbose=True)
    for row, tr in zip(rows, traces):
        tr.update(id=row["id"], gold=row["gold"], correct=answers_match(tr["final_answer"], row["gold"]))
    n = len(traces)
    esc = [t for t in traces if t["escalated"]]
    local = [t for t in traces if not t["escalated"]]
    summary = {
        "n": n, "cost": system.cost, "token_cost": system.token_cost,
        "accuracy": sum(t["correct"] for t in traces) / n,
        "mode_rates": {m: sum(t["mode"] == m for t in traces) / n for m in (*cfg["modes"], None)},
        "escalation_rate": len(esc) / n,
        "local_accuracy": sum(t["correct"] for t in local) / len(local) if local else None,
        "cloud_accuracy_on_escalated": sum(t["correct"] for t in esc) / len(esc) if esc else None,
        "mean_local_tokens": sum(t["local_tokens"] for t in traces) / n,
        "mean_seconds": sum(t["local_seconds"] + t.get("cloud_seconds", 0.0) for t in traces) / n,
        "cloud_cost_per_1k_usd": 1000 * cfg["oracle"]["price_per_query_usd"] * len(esc) / n,
    }
    write_jsonl(run_path(cfg, "results", f"system_{name}.jsonl"), traces)
    with open(run_path(cfg, "results", f"system_{name}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", choices=list(STAGES), default="grpo")
    ap.add_argument("--model", help="or a model / adapter path")
    ap.add_argument("--cost", type=float, help="escalation cost in the prompt (default: costs.escalate.sft)")
    ap.add_argument("--token-cost", type=float, help="token cost in the prompt (default: costs.token.sft)")
    ap.add_argument("-q", "--question")
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--eval", action="store_true", help="run on the test questions")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    cfg = load_config(args.config)
    path = args.model or (cfg["model"]["local"] if args.stage == "base" else run_path(cfg, STAGES[args.stage]))
    g = cfg["generation"]
    cost = cfg["costs"]["escalate"]["sft"] if args.cost is None else args.cost
    token_cost = cfg["costs"]["token"]["sft"] if args.token_cost is None else args.token_cost

    system = AskSystem(LocalModel(path, g["backend"], g["batch_size"], cfg["seed"]), CloudAgent(cfg), cfg,
                       cost, token_cost)
    if args.eval:
        evaluate(system, cfg, args.limit, args.stage if not args.model else "custom")
    elif args.question:
        show(system.run([args.question])[0])
    elif args.interactive:
        print("Ask a question (empty line to quit).")
        while q := input("\n> ").strip():
            show(system.run([q])[0])
    else:
        ap.error("give --question, --interactive or --eval")


if __name__ == "__main__":
    main()
