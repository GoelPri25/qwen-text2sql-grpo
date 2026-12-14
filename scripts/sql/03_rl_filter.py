"""Pick the GRPO questions: sample k answers per training question from the starting model and keep
the questions it gets right sometimes but not always (all-right or all-wrong groups give GRPO no signal).
Writes <run_dir>/<out>.jsonl.

    python scripts/sql/03_rl_filter.py --config configs/sql/spider.yaml                # from the SFT model
    python scripts/sql/03_rl_filter.py --config configs/sql/spider.yaml --init Qwen/Qwen3-4B --out rl_nosft
"""
import argparse
import json
import random
from collections import Counter

from kwa.config import load_config, run_path
from kwa.generate import LocalModel
from kwa.io import write_jsonl
from t2s.run import prompts_for, score_many


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--init", help="model to sample from (default: <run_dir>/sft-merged)")
    ap.add_argument("--out", default="rl")
    args = ap.parse_args()
    cfg = load_config(args.config)
    f, g = cfg["rl_filter"], cfg["generation"]
    init = args.init or run_path(cfg, "sft-merged")

    model = LocalModel(init, g["backend"], g["batch_size"], cfg["seed"])
    rows, prompts = prompts_for(cfg, model.tokenizer, "train", max_tokens=cfg["data"]["max_prompt_tokens"])
    order = list(range(len(rows)))
    random.Random(cfg["seed"]).shuffle(order)
    order = order[: f["max_questions"]]
    rows, prompts = [rows[i] for i in order], [prompts[i] for i in order]
    samples = model.generate(prompts, n=f["k"], temperature=f["temperature"], top_p=1.0,
                             max_new_tokens=g["max_new_tokens"])

    flat_rows = [r for r, s in zip(rows, samples) for _ in s]
    scores = score_many(cfg, flat_rows, [t for s in samples for t in s], cfg["reward"]["variants"])
    kept, hist = [], Counter()
    for i, (row, prompt) in enumerate(zip(rows, prompts)):
        right = sum(s["outcome"] == "correct" for s in scores[i * f["k"]:(i + 1) * f["k"]])
        hist[right] += 1
        if 0 < right < f["k"]:
            kept.append({"prompt": prompt, "db_id": row["db_id"], "gold": row["gold"], "id": row["id"],
                         "pass_rate": right / f["k"]})
    write_jsonl(run_path(cfg, f"{args.out}.jsonl"), kept)
    summary = {"init": init, "questions": len(rows), "kept": len(kept),
               "right_out_of_k": {str(k): hist[k] for k in sorted(hist)},
               "mean_pass_rate": sum(scores[i]["outcome"] == "correct" for i in range(len(scores))) / len(scores)}
    with open(run_path(cfg, f"{args.out}.summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
