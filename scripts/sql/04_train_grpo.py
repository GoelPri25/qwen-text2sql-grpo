"""GRPO for Text-to-SQL: the model writes reasoning + SQL, the reward comes from running the SQL
(t2s/rewards.py). Starts from the SFT model by default and trains a new LoRA on top.

    python scripts/sql/04_train_grpo.py --config configs/sql/spider.yaml                       # -> grpo
    python scripts/sql/04_train_grpo.py --config configs/sql/spider.yaml --steps --name grpo_steps
    python scripts/sql/04_train_grpo.py --config configs/sql/spider.yaml --init Qwen/Qwen3-4B \\
        --data rl_nosft --name grpo_nosft                                                    # no Claude
"""
import argparse
import os

from datasets import Dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer

from kwa.config import load_config, run_path
from kwa.generate import load_tokenizer, trainer_precision
from kwa.io import read_jsonl
from t2s.rewards import make_reward_funcs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--init", help="model to start from (default: <run_dir>/sft-merged)")
    ap.add_argument("--data", default="rl", help="question file in run_dir written by 03_rl_filter.py")
    ap.add_argument("--name", default="grpo")
    ap.add_argument("--steps", action="store_true", help="add the reasoning-step rewards")
    ap.add_argument("--max-steps", type=int)
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.steps:
        cfg["reward"]["steps"] = True
    g = cfg["grpo"]
    import torch

    cuda = torch.cuda.is_available()
    init = args.init or run_path(cfg, "sft-merged")
    out = run_path(cfg, args.name)
    rows = read_jsonl(run_path(cfg, f"{args.data}.jsonl"))
    ds = Dataset.from_list([{"prompt": r["prompt"], "db_id": r["db_id"], "gold": r["gold"]} for r in rows])
    funcs, weights = make_reward_funcs(cfg)

    vllm = {}
    if g["use_vllm"] and cuda:
        vllm = dict(use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=g["vllm_gpu_memory_utilization"],
                    vllm_max_model_length=g["vllm_max_model_length"])
    trainer = GRPOTrainer(
        model=init,
        reward_funcs=funcs,
        args=GRPOConfig(
            output_dir=out, learning_rate=g["lr"], max_steps=args.max_steps or g["max_steps"],
            per_device_train_batch_size=g["batch_size"], gradient_accumulation_steps=g["grad_accum"],
            num_generations=g["num_generations"], max_completion_length=g["max_completion_length"],
            temperature=g["temperature"], beta=g["beta"], reward_weights=weights, gradient_checkpointing=cuda,
            logging_steps=g["logging_steps"], save_steps=g["save_steps"], save_total_limit=2,
            report_to=g["report_to"], log_completions=True, num_completions_to_print=1, seed=cfg["seed"],
            **vllm, **trainer_precision(),
        ),
        train_dataset=ds.shuffle(seed=cfg["seed"]),
        processing_class=load_tokenizer(init),
        peft_config=LoraConfig(r=g["lora_r"], lora_alpha=g["lora_alpha"], lora_dropout=0.0,
                               target_modules="all-linear", task_type="CAUSAL_LM"),
    )
    resume = os.path.isdir(out) and any(d.startswith("checkpoint-") for d in os.listdir(out))
    if resume:
        print(f"resuming from the latest checkpoint in {out}")
    trainer.train(resume_from_checkpoint=resume or None)
    trainer.save_model(out)


if __name__ == "__main__":
    main()
