"""Batch generation with vLLM (CUDA) or Hugging Face transformers (CUDA, Apple MPS or CPU).
`model_path` may be a full model or a LoRA adapter directory."""
import importlib.util
import json
import os

import torch


def is_adapter(path: str) -> bool:
    return os.path.isdir(path) and os.path.exists(os.path.join(path, "adapter_config.json"))


def base_of(path: str) -> str:
    if not is_adapter(path):
        return path
    with open(os.path.join(path, "adapter_config.json")) as f:
        return json.load(f)["base_model_name_or_path"]


def load_tokenizer(path: str):
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(path)
    except (OSError, ValueError):
        return AutoTokenizer.from_pretrained(base_of(path))


def device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def model_dtype() -> torch.dtype:
    """bfloat16 where the hardware supports it (Ampere+ GPUs, Apple MPS), float16 on older GPUs
    such as the Colab T4, float32 on CPU."""
    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.bfloat16 if torch.backends.mps.is_available() else torch.float32


def trainer_precision() -> dict:
    """Mixed-precision flags for TRL / transformers training arguments."""
    cuda = torch.cuda.is_available()
    dtype = model_dtype()
    return {"bf16": cuda and dtype == torch.bfloat16, "fp16": cuda and dtype == torch.float16,
            "model_init_kwargs": {"dtype": dtype if cuda else torch.float32}}


def pick_backend(backend: str) -> str:
    if backend != "auto":
        return backend
    return "vllm" if torch.cuda.is_available() and importlib.util.find_spec("vllm") else "hf"


class LocalModel:
    """A model loaded once and kept in memory, for repeated generate() calls (the runtime system)."""

    def __init__(self, model_path: str, backend: str = "auto", batch_size: int = 16, seed: int = 0):
        self.path, self.backend, self.batch_size, self.seed = model_path, pick_backend(backend), batch_size, seed
        self.tokenizer = load_tokenizer(model_path)
        print(f"[generate] loading {model_path} with {self.backend}")
        if self.backend == "vllm":
            from vllm import LLM
            from vllm.lora.request import LoRARequest

            adapter = is_adapter(model_path)
            self.llm = LLM(model=base_of(model_path), enable_lora=adapter, max_lora_rank=64, seed=seed,
                           gpu_memory_utilization=0.85)
            self.lora = LoRARequest("adapter", 1, model_path) if adapter else None
        else:
            from transformers import AutoModelForCausalLM

            self.device = device()
            dtype = model_dtype()
            self.tokenizer.padding_side = "left"
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            model = AutoModelForCausalLM.from_pretrained(base_of(model_path), dtype=dtype).to(self.device)
            if is_adapter(model_path):
                from peft import PeftModel

                model = PeftModel.from_pretrained(model, model_path)
            self.model = model.eval()

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def generate(self, prompts: list[str], *, n: int = 1, temperature: float = 0.0, top_p: float = 1.0,
                 max_new_tokens: int = 512, verbose: bool = True) -> list[list[str]]:
        """Return n completions for each prompt (greedy when temperature == 0)."""
        if self.backend == "vllm":
            from vllm import SamplingParams

            params = SamplingParams(n=n, temperature=temperature, top_p=top_p, max_tokens=max_new_tokens,
                                    seed=self.seed)
            outputs = self.llm.generate(prompts, params, lora_request=self.lora, use_tqdm=verbose)
            return [[o.text for o in out.outputs] for out in outputs]

        tok = self.tokenizer
        torch.manual_seed(self.seed)
        gen_kwargs = dict(max_new_tokens=max_new_tokens, num_return_sequences=n, pad_token_id=tok.pad_token_id)
        if temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=temperature, top_p=top_p)
        else:
            gen_kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        step = max(1, self.batch_size // n)
        results: list[list[str]] = []
        for start in range(0, len(prompts), step):
            batch = prompts[start:start + step]
            enc = tok(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
            with torch.no_grad():
                out = self.model.generate(**enc, **gen_kwargs)
            texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            results.extend(texts[i:i + n] for i in range(0, len(texts), n))
            if verbose:
                print(f"[generate] {min(start + step, len(prompts))}/{len(prompts)}", flush=True)
        return results


def generate(model_path: str, prompts: list[str], *, n: int = 1, temperature: float = 0.0,
             top_p: float = 1.0, max_new_tokens: int = 512, backend: str = "auto",
             batch_size: int = 16, seed: int = 0) -> list[list[str]]:
    """One-off: load the model, return n completions for each prompt (greedy when temperature == 0)."""
    print(f"[generate] {len(prompts)} prompts x {n}")
    return LocalModel(model_path, backend, batch_size, seed).generate(
        prompts, n=n, temperature=temperature, top_p=top_p, max_new_tokens=max_new_tokens)
