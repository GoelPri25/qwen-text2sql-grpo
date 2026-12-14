"""Sample the base model k times per question in forced fast mode (answer only) and forced think mode
(reasoning, then answer) to estimate how often each is right, and how many tokens thinking takes.
Used for SFT targets (train) and for the baselines (test)."""
import argparse
from collections import Counter

from kwa.config import load_config, run_path
from kwa.data import splits
from kwa.generate import LocalModel
from kwa.io import write_jsonl
from kwa.parsing import answers_match, parse_completion
from kwa.prompts import forced_prompt


def score(row, comps, mode, count_tokens):
    parsed = [parse_completion(c, default_mode=mode) for c in comps]
    preds = [p.answer for p in parsed]
    correct = [answers_match(p, row["gold"]) for p in preds]
    votes = Counter(round(p, 6) for p in preds if p is not None)
    majority, count = votes.most_common(1)[0] if votes else (None, 0)
    return {
        "completions": comps,
        "correct": correct,
        "well_formed": [p.well_formed for p in parsed],
        "tokens": [count_tokens(c) for c in comps],
        "p_correct": sum(correct) / len(correct),
        "majority": majority,
        "majority_correct": answers_match(majority, row["gold"]),
        "agreement": count / len(comps),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    g = cfg["generation"]
    model = LocalModel(cfg["model"]["local"], g["backend"], g["batch_size"], cfg["seed"])
    data = splits(cfg)
    rows = data["label"] + data["test"]
    samples = {}
    for mode, max_new in (("think", g["max_new_tokens"]), ("fast", g["fast_max_new_tokens"])):
        print(f"labelling: forced {mode} mode")
        samples[mode] = model.generate([forced_prompt(model.tokenizer, r["question"], mode) for r in rows],
                                       n=g["label_samples"], temperature=g["label_temperature"], top_p=0.95,
                                       max_new_tokens=max_new)

    labelled = []
    for i, row in enumerate(rows):
        think = score(row, samples["think"][i], "think", model.count_tokens)
        fast = score(row, samples["fast"][i], "fast", model.count_tokens)
        # Top-level keys describe think mode (the router baseline uses them); fast mode is nested.
        labelled.append({**row, **think, "fast": fast})

    n = len(data["label"])
    for name, part in (("train", labelled[:n]), ("test", labelled[n:])):
        write_jsonl(run_path(cfg, f"labels_{name}.jsonl"), part)
        acc = sum(r["p_correct"] for r in part) / len(part)
        fast = sum(r["fast"]["p_correct"] for r in part) / len(part)
        fmt = sum(sum(r["well_formed"]) for r in part) / sum(len(r["well_formed"]) for r in part)
        toks = sum(sum(r["tokens"]) / len(r["tokens"]) for r in part) / len(part)
        print(f"{name}: {len(part)} questions, think accuracy {acc:.3f} ({toks:.0f} tokens), "
              f"fast accuracy {fast:.3f}, think well-formed {fmt:.3f}")


if __name__ == "__main__":
    main()
