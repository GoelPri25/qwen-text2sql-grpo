"""Whether the cloud model gets each question right.
simulated: right with probability `accuracy`, fixed per question id (no API needed).
cached:    read from oracle_<split>.jsonl written by scripts/00_cache_oracle.py."""
import hashlib
import json
import os


def _simulated(qid: str, accuracy: float, seed: int) -> bool:
    h = int(hashlib.sha256(f"{seed}:{qid}".encode()).hexdigest()[:8], 16)
    return h / 0xFFFFFFFF < accuracy


def oracle_map(cfg: dict, rows: list[dict], split: str) -> dict[str, bool]:
    ocfg = cfg["oracle"]
    if ocfg["mode"] == "simulated":
        return {r["id"]: _simulated(r["id"], ocfg["accuracy"], cfg["seed"]) for r in rows}
    if ocfg["mode"] == "cached":
        path = os.path.join(cfg["run_dir"], f"oracle_{split}.jsonl")
        with open(path) as f:
            cached = {rec["id"]: bool(rec["correct"]) for rec in map(json.loads, f)}
        missing = [r["id"] for r in rows if r["id"] not in cached]
        if missing:
            raise KeyError(f"{len(missing)} questions missing from {path}; run scripts/00_cache_oracle.py")
        return {r["id"]: cached[r["id"]] for r in rows}
    raise ValueError(f"unknown oracle mode {ocfg['mode']!r}")
