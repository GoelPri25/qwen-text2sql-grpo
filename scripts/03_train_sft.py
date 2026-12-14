"""LoRA SFT on the answer/escalate examples, then merge the adapter into <run_dir>/sft-merged."""
import argparse

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM
from trl import SFTConfig, SFTTrainer

from kwa.config import load_config, run_path
from kwa.generate import load_tokenizer, model_dtype, trainer_precision
from kwa.io import read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--merge-only", action="store_true", help="only merge an existing <run_dir>/sft adapter")
    args = ap.parse_args()
    cfg = load_config(args.config)
    s = cfg["sft"]
    base = cfg["model"]["local"]
    out_dir, merged_dir = run_path(cfg, "sft"), run_path(cfg, "sft-merged")
    cuda = torch.cuda.is_available()

    if args.merge_only:
        return merge(base, out_dir, merged_dir, cuda)

    rows = read_jsonl(run_path(cfg, "sft.jsonl"))
    ds = Dataset.from_list([{"prompt": r["prompt"], "completion": r["completion"]} for r in rows])
    trainer = SFTTrainer(
        model=base,
        args=SFTConfig(
            output_dir=out_dir, learning_rate=s["lr"], num_train_epochs=s["epochs"], max_steps=s["max_steps"],
            per_device_train_batch_size=s["batch_size"], gradient_accumulation_steps=s["grad_accum"],
            max_length=s["max_length"], completion_only_loss=True, gradient_checkpointing=cuda, logging_steps=5,
            save_strategy="no", report_to="none", seed=cfg["seed"], **trainer_precision(),
        ),
        train_dataset=ds,
        processing_class=load_tokenizer(base),
        peft_config=LoraConfig(r=s["lora_r"], lora_alpha=s["lora_alpha"], lora_dropout=0.05,
                               target_modules="all-linear", task_type="CAUSAL_LM"),
    )
    trainer.train()
    trainer.save_model(out_dir)
    merge(base, out_dir, merged_dir, cuda)


def merge(base, out_dir, merged_dir, cuda):
    print(f"merging adapter into {merged_dir}")
    model = AutoModelForCausalLM.from_pretrained(base, dtype=model_dtype() if cuda else torch.bfloat16)
    model = PeftModel.from_pretrained(model, out_dir).merge_and_unload()
    model.save_pretrained(merged_dir)
    load_tokenizer(base).save_pretrained(merged_dir)


if __name__ == "__main__":
    main()
