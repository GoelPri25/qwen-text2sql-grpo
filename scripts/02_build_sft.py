"""Build SFT data: each labelled question becomes an example of the mode with the best expected reward,
given how often the base model was right in fast and think mode (rewards.best_mode):
fast -> the answer only; think -> one of its correct reasoning samples; escalate -> the escalate tag.
Teaches the format and that all modes exist; GRPO then learns *when* to use each."""
import argparse
import random
from collections import Counter

from kwa.config import load_config, run_path
from kwa.generate import load_tokenizer
from kwa.io import read_jsonl, write_jsonl
from kwa.parsing import ESCALATE, canonical_fast, canonical_think, parse_completion
from kwa.prompts import decide_prompt
from kwa.rewards import best_mode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    s, costs = cfg["sft"], cfg["costs"]
    cost, token_cost = costs["escalate"]["sft"], costs["token"]["sft"]
    oracle_acc = cfg["oracle"].get("accuracy", 0.95)
    rng = random.Random(cfg["seed"])
    tok = load_tokenizer(cfg["model"]["local"])
    labels = read_jsonl(run_path(cfg, "labels_train.jsonl"))

    data = []
    for row in labels:
        correct = [(c, wf, n) for c, ok, wf, n in zip(row["completions"], row["correct"], row["well_formed"],
                                                       row["tokens"]) if ok]
        think_tokens = sum(n for *_, n in correct) / len(correct) if correct else sum(row["tokens"]) / len(row["tokens"])
        mode = best_mode(row["fast"]["p_correct"], row["p_correct"], think_tokens, cost, token_cost,
                         cfg["reward"], oracle_acc, cfg["modes"])
        if mode == "fast":
            completion = canonical_fast(row["gold"])
        elif mode == "think":
            if not correct:
                continue
            best = [c for c, wf, _ in correct if wf] or [c for c, *_ in correct]
            text = rng.choice(best).strip()
            completion = f"<mode>think</mode>\n{text}"
            if not parse_completion(completion).well_formed:
                completion = canonical_think(text, row["gold"])
        else:
            completion = ESCALATE
        data.append({"prompt": decide_prompt(tok, row["question"], cfg, cost, token_cost),
                     "completion": completion, "kind": mode})

    answer = [d for d in data if d["kind"] != "escalate"]
    escalate = [d for d in data if d["kind"] == "escalate"]
    frac = s["max_escalate_frac"]
    cap = int(frac / (1 - frac) * len(answer)) if frac < 1 else len(escalate)
    rng.shuffle(escalate)
    data = answer + escalate[:max(cap, 1 if escalate else 0)]
    rng.shuffle(data)
    write_jsonl(run_path(cfg, "sft.jsonl"), data)
    print(f"SFT examples: {dict(Counter(d['kind'] for d in data))} = {len(data)}")


if __name__ == "__main__":
    main()
