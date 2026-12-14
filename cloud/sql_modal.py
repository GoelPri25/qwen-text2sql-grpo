"""Run the Text-to-SQL training stages on a Modal GPU.

    modal run cloud/sql_modal.py --stages base,rl_nosft --gpu H100 --extra "--max-steps 200"

Code is mounted fresh on every run; the prepared Spider data, the run outputs and the Hugging Face
cache live on the Modal volume "qwen-sql", so they are uploaded or downloaded once and kept between
runs. Each stage runs in its own container (billed per second only while it runs), and its outputs are
copied back into the local runs/sql_spider before the next stage starts. A stage whose outputs already
exist locally is skipped.
"""
import os
import subprocess
import sys
import time

import modal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = "configs/sql/spider.yaml"
RUN = "runs/sql_spider"
APP_DIR = "/root/qwen-train"
VOL_DIR = "/vol"
VOLUME = "qwen-sql"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    # The versions verified on Colab; vllm brings its own matching torch.
    .pip_install("vllm==0.35.0", "trl==1.20.0", "transformers==5.24.1", "peft==0.22.0", "accelerate",
                 "datasets", "pyyaml", "matplotlib", "sqlglot", "pytest")
    .env({"HF_HOME": f"{VOL_DIR}/hf", "VLLM_WORKER_MULTIPROC_METHOD": "spawn", "TOKENIZERS_PARALLELISM": "false",
          "PYTHONPATH": APP_DIR, "PYTHONUNBUFFERED": "1"})
)
for d in ("kwa", "t2s", "scripts", "configs", "tests"):
    image = image.add_local_dir(os.path.join(ROOT, d), f"{APP_DIR}/{d}", ignore=["**/__pycache__/**"])
image = image.add_local_file(os.path.join(ROOT, "pyproject.toml"), f"{APP_DIR}/pyproject.toml")

app = modal.App("qwen-sql", image=image)
vol = modal.Volume.from_name(VOLUME, create_if_missing=True)


def _run(cmd: str) -> None:
    for sub in ("data", "runs"):   # data/ and runs/ in the code tree point at the volume
        os.makedirs(f"{VOL_DIR}/{sub}", exist_ok=True)
        link = f"{APP_DIR}/{sub}"
        if not os.path.exists(link):
            os.symlink(f"{VOL_DIR}/{sub}", link)
    os.makedirs(f"{APP_DIR}/{RUN}", exist_ok=True)
    print(f"$ {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True, cwd=APP_DIR)
    vol.commit()
    if r.returncode:
        raise RuntimeError(f"stage command failed ({r.returncode}): {cmd}")


GPU_KW = dict(volumes={VOL_DIR: vol}, timeout=24 * 3600, cpu=8, memory=65536)


@app.function(gpu="H100", **GPU_KW)
def stage_h100(cmd: str):
    _run(cmd)


@app.function(gpu="A100-80GB", **GPU_KW)
def stage_a100(cmd: str):
    _run(cmd)


@app.function(gpu="L4", **GPU_KW)
def stage_l4(cmd: str):
    _run(cmd)


@app.function(timeout=1800, volumes={VOL_DIR: vol})
def stage_cpu(cmd: str):
    _run(cmd)


RUNNERS = {"H100": stage_h100, "A100": stage_a100, "L4": stage_l4, "CPU": stage_cpu}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def upload_missing() -> None:
    """Put the prepared Spider data and any local stage outputs on the volume, once."""
    try:
        have = {e.path.strip("/") for e in vol.listdir("/")}
    except Exception:
        have = set()
    if "data" not in have:
        log("uploading the Spider data to the volume (once)")
        with vol.batch_upload() as b:
            b.put_directory(os.path.join(ROOT, "data", "spider"), "/data/spider")
    local_run = os.path.join(ROOT, RUN)
    carry = [p for p in ("sft.jsonl", "rl.jsonl", "rl_nosft.jsonl", "sft", "results")
             if os.path.exists(os.path.join(local_run, p))]
    if carry:
        with vol.batch_upload(force=True) as b:
            for p in carry:
                src = os.path.join(local_run, p)
                (b.put_directory if os.path.isdir(src) else b.put_file)(src, f"/{RUN}/{p}")


def download(outputs) -> None:
    """Copy stage outputs from the volume, without training checkpoints (optimizer state, GBs)."""
    local_run = os.path.join(ROOT, RUN)
    for p in outputs:
        entries = vol.listdir(f"/{RUN}/{p}", recursive=True)
        for e in entries:
            if e.type != modal.volume.FileEntryType.FILE or "/checkpoint-" in e.path:
                continue
            rel = os.path.relpath("/" + e.path.lstrip("/"), f"/{RUN}")
            dst = os.path.join(local_run, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst, "wb") as f:
                for chunk in vol.read_file(e.path):
                    f.write(chunk)


@app.local_entrypoint()
def main(stages: str, gpu: str = "H100", extra: str = ""):
    sys.path.insert(0, os.path.join(ROOT, "colab"))
    from sql_remote import STAGES   # same stage list as the Colab runner
    names = [s.strip() for s in stages.split(",") if s.strip()]
    for s in names:
        if s not in STAGES:
            raise SystemExit(f"unknown stage {s}; known: {list(STAGES)}")
    run = RUNNERS[gpu]
    upload_missing()
    sft_dir = os.path.join(ROOT, RUN, "sft")
    for s in names:
        cmd, done, outputs = STAGES[s]
        if all(os.path.exists(os.path.join(ROOT, RUN, d)) for d in done):
            log(f"skip {s}: already done")
            continue
        cmd = cmd.format(cfg=CONFIG, extra=extra)
        if os.path.isdir(sft_dir):   # later stages start from the merged SFT model; rebuild it if needed
            cmd = (f"if [ ! -d {RUN}/sft-merged ]; then python scripts/03_train_sft.py --config {CONFIG} "
                   f"--merge-only; fi && {cmd}")
        log(f"=== stage {s} on {gpu}")
        t0 = time.time()
        run.remote(cmd)
        log(f"stage {s} took {(time.time() - t0) / 60:.1f} min; downloading results")
        if outputs:
            download(outputs)
            log(f"saved {outputs} in {RUN}")
    log("all stages done")
