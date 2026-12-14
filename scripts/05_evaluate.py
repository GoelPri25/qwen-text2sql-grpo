"""Evaluate a model on the test questions: forced fast and forced think (would it have been right?),
then decide mode for each (escalation cost, token cost) pair. Greedy decoding. Escalations are scored with
the oracle; scripts/07_run_system.py runs the real cloud model instead."""
import argparse
import itertools
import json

from kwa.config import load_config, run_path
from kwa.data import splits
from kwa.generate import LocalModel
from kwa.io import write_jsonl
from kwa.metrics import summarize
from kwa.oracle import oracle_map
from kwa.parsing import answers_match, parse_completion
from kwa.prompts import decide_prompt, forced_prompt
from kwa.rewards import decision_reward

# fewshot: the base model with worked examples of each mode in the prompt (the prompting-only baseline).
STAGES = {"base": None, "fewshot": None, "sft": "sft-merged", "grpo": "grpo"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", choices=list(STAGES), help="base | fewshot | sft | grpo")
    ap.add_argument("--fewshot", action="store_true", help="add the worked examples to the prompt (implied by --stage fewshot)")
    ap.add_argument("--model", help="or a model / adapter path")
    ap.add_argument("--name", help="name for the results (default: the stage)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    model_path = args.model or (cfg["model"]["local"] if STAGES.get(args.stage, "") is None else run_path(cfg, STAGES[args.stage]))
    name = args.name or args.stage or "custom"
    g, r = cfg["generation"], cfg["reward"]

    rows = splits(cfg)["test"]
    n = len(rows)
    oracle = oracle_map(cfg, rows, "test")
    model = LocalModel(model_path, g["backend"], g["batch_size"], cfg["seed"])
    tok = model.tokenizer

    def run(prompts, max_new):
        return [o[0] for o in model.generate(prompts, max_new_tokens=max_new)]

    forced = {}
    for mode, max_new in (("think", g["max_new_tokens"]), ("fast", g["fast_max_new_tokens"])):
        outs = run([forced_prompt(tok, q["question"], mode) for q in rows], max_new)
        forced[mode] = [answers_match(parse_completion(t, default_mode=mode).answer, q["gold"])
                        for t, q in zip(outs, rows)]

    settings = list(itertools.product(cfg["costs"]["escalate"]["eval"], cfg["costs"]["token"]["eval"]))
    fewshot = args.fewshot or args.stage == "fewshot"
    outs = run([decide_prompt(tok, q["question"], cfg, c, t, fewshot) for c, t in settings for q in rows],
               g["max_new_tokens"])

    summary = {"model": model_path, "fewshot": fewshot, "forced_think_accuracy": sum(forced["think"]) / n,
               "forced_fast_accuracy": sum(forced["fast"]) / n, "settings": {}}
    records = []
    for si, (cost, token_cost) in enumerate(settings):
        recs = []
        for qi, q in enumerate(rows):
            text = outs[n * si + qi]
            p = parse_completion(text)
            mode = p.mode if p.mode in cfg["modes"] else None
            tokens = model.count_tokens(text)
            recs.append({
                "id": q["id"], "cost": cost, "token_cost": token_cost, "mode": mode, "pred": p.answer,
                "local_correct": p.answered and answers_match(p.answer, q["gold"]), "tokens": tokens,
                "forced_think_correct": forced["think"][qi], "forced_fast_correct": forced["fast"][qi],
                "oracle_correct": oracle[q["id"]],
                "reward": decision_reward(text, q["gold"], cost, oracle[q["id"]], r, token_cost=token_cost,
                                          n_tokens=tokens, modes=cfg["modes"]),
                "text": text,
            })
        summary["settings"][f"{cost}/{token_cost}"] = {
            "cost": cost, "token_cost": token_cost, **summarize(recs, cfg["oracle"]["price_per_query_usd"])}
        records += recs

    write_jsonl(run_path(cfg, "results", f"{name}.jsonl"), records)
    with open(run_path(cfg, "results", f"{name}.summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
