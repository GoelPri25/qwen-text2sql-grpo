import random

from datasets import load_dataset

from .parsing import gsm8k_gold


def _rows(cfg: dict, split: str) -> list[dict]:
    ds = load_dataset(cfg["data"]["dataset"], cfg["data"]["subset"], split=split)
    return [
        {"id": f"{split}-{i}", "question": ex["question"], "gold": gsm8k_gold(ex["answer"])}
        for i, ex in enumerate(ds)
    ]


def splits(cfg: dict) -> dict[str, list[dict]]:
    """label: train questions for difficulty labelling + SFT; rl: the rest of train, for GRPO;
    test: evaluation questions. Fixed by the config seed."""
    train = _rows(cfg, "train")
    random.Random(cfg["seed"]).shuffle(train)
    n = cfg["data"]["n_label"]
    test = _rows(cfg, "test")[: cfg["data"]["n_eval"]]
    return {"label": train[:n], "rl": train[n:], "test": test}
