"""GRPO: the model picks fast / think / escalate; reward from the table in the config, minus the token cost.
Each training question gets a random escalation cost and token cost, written into its prompt."""
import argparse
import os
import random

import torch
from datasets import Dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer

from kwa.config import load_config, run_path
from kwa.data import splits
from kwa.generate import load_tokenizer, trainer_precision
from kwa.oracle import oracle_map
from kwa.prompts import decide_prompt
from kwa.rewards import make_reward_funcs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--init", default=None, help="model to start from (default: <run_dir>/sft-merged)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    g = cfg["grpo"]
    init = args.init or run_path(cfg, "sft-merged")
    cuda = torch.cuda.is_available()
    rng = random.Random(cfg["seed"])

    tok = load_tokenizer(init)
    rows = splits(cfg)["rl"]
    oracle = oracle_map(cfg, rows, "train")
    records = []
    costs = cfg["costs"]
    for r in rows:
        cost, token_cost = rng.choice(costs["escalate"]["train"]), rng.choice(costs["token"]["train"])
        records.append({"prompt": decide_prompt(tok, r["question"], cfg, cost, token_cost), "gold": r["gold"],
                        "cost": cost, "token_cost": token_cost, "oracle_correct": oracle[r["id"]]})
    funcs, weights = make_reward_funcs(cfg["reward"], cfg["modes"])

    trainer = GRPOTrainer(
        model=init,
        reward_funcs=funcs,
        args=GRPOConfig(
            output_dir=run_path(cfg, "grpo"), learning_rate=g["lr"], max_steps=g["max_steps"],
            per_device_train_batch_size=g["batch_size"], gradient_accumulation_steps=g["grad_accum"],
            num_generations=g["num_generations"], max_completion_length=g["max_completion_length"],
            temperature=g["temperature"], beta=g["beta"], reward_weights=weights,
            use_vllm=g["use_vllm"], vllm_mode="colocate", gradient_checkpointing=cuda,
            logging_steps=g["logging_steps"], save_steps=g["save_steps"], report_to=g["report_to"],
            log_completions=True, num_completions_to_print=2, seed=cfg["seed"], **trainer_precision(),
        ),
        train_dataset=Dataset.from_list(records),
        processing_class=tok,
        peft_config=LoraConfig(r=g["lora_r"], lora_alpha=g["lora_alpha"], lora_dropout=0.0,
                               target_modules="all-linear", task_type="CAUSAL_LM"),
    )
    out = run_path(cfg, "grpo")
    resume = any(d.startswith("checkpoint-") for d in os.listdir(out)) if os.path.isdir(out) else False
    if resume:
        print(f"resuming from the latest checkpoint in {out}")
    trainer.train(resume_from_checkpoint=resume or None)
    trainer.save_model(run_path(cfg, "grpo"))


if __name__ == "__main__":
    main()
