"""Claude writes reasoning + SQL for Spider questions through the Message Batches API (half price).
Each answer is run on the original database and its altered copies; only correct, well-formed answers
become SFT examples (<run_dir>/sft.jsonl). With --split dev it scores Claude on the dev set instead
(the upper bound in the report).

    python scripts/sql/01_teacher.py --config configs/sql/spider.yaml --limit 200    # pilot
    python scripts/sql/01_teacher.py --config configs/sql/spider.yaml                # everything
    python scripts/sql/01_teacher.py --config configs/sql/spider.yaml --split dev

The batch id is saved, so rerunning the same command picks up the batch instead of submitting again.
"""
import argparse
import json
import os
import time
from collections import Counter

import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

from kwa.config import load_config, run_path
from kwa.generate import load_tokenizer
from kwa.io import read_jsonl, write_jsonl
from t2s.data import db_paths, load_schemas, load_split
from t2s.prompts import SYSTEM, parse, render, user_message
from t2s.sqlexec import check_query

# Approximate Message Batches prices (half the standard rates), USD per million tokens.
PRICES = {"claude-opus-5-5": (2.0, 10.0), "claude-sonnet-5-5": (1.0, 5.0), "claude-haiku-5-5": (0.05, 0.25)}


def submit(client, cfg, rows, schemas):
    t = cfg["teacher"]
    requests = [Request(custom_id=r["id"], params=MessageCreateParamsNonStreaming(
        model=t["model"], max_tokens=t["max_tokens"], output_config={"effort": t["effort"]},
        system=SYSTEM, messages=[{"role": "user", "content": user_message(schemas[r["db_id"]], r["question"])}],
    )) for r in rows]
    batch = client.messages.batches.create(requests=requests)
    print(f"submitted batch {batch.id} with {len(requests)} requests")
    return batch.id


def wait(client, batch_id):
    while True:
        b = client.messages.batches.retrieve(batch_id)
        c = b.request_counts
        print(f"[{time.strftime('%H:%M:%S')}] {b.processing_status}: {c.processing} processing, "
              f"{c.succeeded} succeeded, {c.errored} errored", flush=True)
        if b.processing_status == "ended":
            return
        time.sleep(60)


def collect(client, batch_id, path):
    out = []
    for res in client.messages.batches.results(batch_id):
        rec = {"id": res.custom_id, "type": res.result.type}
        if res.result.type == "succeeded":
            msg = res.result.message
            rec.update(text="".join(b.text for b in msg.content if b.type == "text"), stop_reason=msg.stop_reason,
                       input_tokens=msg.usage.input_tokens, output_tokens=msg.usage.output_tokens)
        out.append(rec)
    write_jsonl(path, out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="train", choices=["train", "dev"])
    ap.add_argument("--limit", type=int, help="only the first N questions (a pilot)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    t, root = cfg["teacher"], cfg["data"]["root"]
    rows = load_split(root, args.split)
    if args.split == "train" and t.get("n_questions"):
        rows = rows[: t["n_questions"]]
    rows = rows[: args.limit] if args.limit else rows
    schemas = load_schemas(root)
    tag = f"{args.split}_{len(rows)}"
    state_path = run_path(cfg, "teacher", f"{tag}.batch.json")
    raw_path = run_path(cfg, "teacher", f"{tag}.raw.jsonl")

    client = anthropic.Anthropic()
    if not os.path.exists(raw_path):
        if os.path.exists(state_path):
            with open(state_path) as f:
                batch_id = json.load(f)["batch_id"]
            print(f"resuming batch {batch_id}")
        else:
            batch_id = submit(client, cfg, rows, schemas)
            with open(state_path, "w") as f:
                json.dump({"batch_id": batch_id, "model": t["model"], "n": len(rows)}, f)
        wait(client, batch_id)
        collect(client, batch_id, raw_path)
    raw = {r["id"]: r for r in read_jsonl(raw_path)}

    # Verify every answer by running it.
    outcomes, kept = Counter(), []
    tok = load_tokenizer(cfg["model"]["local"])
    in_tok = out_tok = 0
    for r in rows:
        res = raw.get(r["id"], {"type": "missing"})
        if res["type"] != "succeeded" or res.get("stop_reason") == "refusal":
            outcomes[f"api {res['type'] if res['type'] != 'succeeded' else 'refusal'}"] += 1
            continue
        in_tok += res["input_tokens"]
        out_tok += res["output_tokens"]
        p = parse(res["text"])
        if p["sql"] is None:
            outcomes["malformed"] += 1
            continue
        outcome = check_query(p["sql"], r["gold"], db_paths(root, r["db_id"], t["variants"]),
                              timeout=cfg["reward"]["timeout_s"])
        outcomes[outcome] += 1
        if args.split == "train" and outcome == "correct" and p["well_formed"]:
            prompt = render(tok, schemas[r["db_id"]], r["question"])
            if len(tok.encode(prompt)) <= cfg["data"]["max_prompt_tokens"]:
                kept.append({"prompt": prompt, "completion": res["text"].strip(), "id": r["id"]})

    pin, pout = PRICES.get(t["model"], (0, 0))
    cost = (in_tok * pin + out_tok * pout) / 1e6
    n = len(rows)
    summary = {"split": args.split, "model": t["model"], "n": n, "outcomes": dict(outcomes),
               "execution_accuracy_all_copies": outcomes["correct"] / n, "input_tokens": in_tok,
               "output_tokens": out_tok, "approx_cost_usd": round(cost, 2)}
    if args.split == "train":
        write_jsonl(run_path(cfg, "sft.jsonl"), kept)
        summary["sft_examples"] = len(kept)
    with open(run_path(cfg, "teacher", f"{tag}.summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
