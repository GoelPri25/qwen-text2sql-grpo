"""Optional: ask the real cloud model (config `cloud`) every question once and cache whether it was right.
Then set `oracle.mode: cached` in the config.

    vllm serve Qwen/Qwen4-35B-A3B --port 8000      # on a big GPU box, or any OpenAI-compatible API
    python scripts/00_cache_oracle.py --config configs/gsm8k.yaml
"""
import argparse
import json
import os

from kwa.config import load_config, run_path
from kwa.data import splits
from kwa.parsing import answers_match
from kwa.system import CloudAgent

CHUNK = 200


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "test"])
    args = ap.parse_args()
    cfg = load_config(args.config)
    cloud = CloudAgent(cfg)
    data = splits(cfg)
    groups = {"train": data["label"] + data["rl"], "test": data["test"]}

    for split in args.splits:
        path = run_path(cfg, f"oracle_{split}.jsonl")
        done = set()
        if os.path.exists(path):
            with open(path) as f:
                done = {json.loads(line)["id"] for line in f}
        todo = [r for r in groups[split] if r["id"] not in done]
        print(f"{split}: {len(done)} cached, {len(todo)} to ask")
        with open(path, "a") as f:
            for start in range(0, len(todo), CHUNK):   # resumable: results are appended chunk by chunk
                rows = todo[start:start + CHUNK]
                for row, res in zip(rows, cloud.solve([r["question"] for r in rows])):
                    f.write(json.dumps({"id": row["id"], "pred": res["answer"],
                                        "correct": answers_match(res["answer"], row["gold"])}) + "\n")
                f.flush()
                print(f"  {min(start + CHUNK, len(todo))}/{len(todo)}")
        with open(path) as f:
            recs = [json.loads(line) for line in f]
        print(f"{split}: cloud accuracy {sum(r['correct'] for r in recs) / len(recs):.3f} on {len(recs)}")


if __name__ == "__main__":
    main()
