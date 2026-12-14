"""Drive the Text-to-SQL training on a Colab GPU from this machine, with the Colab CLI.

    caffeinate -i python colab/sql_remote.py --stages base rl_nosft grpo_nosft eval_grpo_nosft

What it does: waits for a GPU (retrying while Colab has none free), uploads the code and the prepared
Spider data, installs the packages, then runs each stage and downloads its results into the local
run_dir before starting the next. A stage whose results are already here is skipped. The session is
always stopped at the end, including on errors, so it does not keep using compute units.
"""
import argparse
import os
import subprocess
import sys
import tarfile
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COLAB = os.path.expanduser("~/.colab-cli-venv/bin/colab")
REMOTE = "/content/qwen-train"
CONFIG = "configs/sql/spider.yaml"
RUN = "runs/sql_spider"

# name -> (command run in REMOTE, files it produces inside RUN, paths in RUN to download afterwards)
STAGES = {
    "check": ("python -m pytest -q 2>&1 | tail -2 && ls {cfg}", ["__never__"], []),
    "base": ("python scripts/sql/05_evaluate.py --config {cfg} --stage base",
             ["results/base.summary.json"], ["results/base.summary.json", "results/base.jsonl"]),
    "rl_nosft": ("python scripts/sql/03_rl_filter.py --config {cfg} --init Qwen/Qwen3-4B --out rl_nosft",
                 ["rl_nosft.jsonl"], ["rl_nosft.jsonl", "rl_nosft.summary.json"]),
    "grpo_nosft": ("python scripts/sql/04_train_grpo.py --config {cfg} --init Qwen/Qwen3-4B --data rl_nosft "
                   "--name grpo_nosft {extra}",
                   ["grpo_nosft/adapter_config.json"], ["grpo_nosft"]),
    "eval_grpo_nosft": ("python scripts/sql/05_evaluate.py --config {cfg} --stage grpo_nosft",
                        ["results/grpo_nosft.summary.json"],
                        ["results/grpo_nosft.summary.json", "results/grpo_nosft.jsonl"]),
    "sft": ("python scripts/03_train_sft.py --config {cfg}", ["sft/adapter_config.json"], ["sft"]),
    "eval_sft": ("python scripts/sql/05_evaluate.py --config {cfg} --stage sft",
                 ["results/sft.summary.json"], ["results/sft.summary.json", "results/sft.jsonl"]),
    "rl": ("python scripts/sql/03_rl_filter.py --config {cfg}", ["rl.jsonl"], ["rl.jsonl", "rl.summary.json"]),
    "grpo": ("python scripts/sql/04_train_grpo.py --config {cfg} {extra}", ["grpo/adapter_config.json"], ["grpo"]),
    "eval_grpo": ("python scripts/sql/05_evaluate.py --config {cfg} --stage grpo",
                  ["results/grpo.summary.json"], ["results/grpo.summary.json", "results/grpo.jsonl"]),
    "grpo_steps": ("python scripts/sql/04_train_grpo.py --config {cfg} --steps --name grpo_steps {extra}",
                   ["grpo_steps/adapter_config.json"], ["grpo_steps"]),
    "eval_grpo_steps": ("python scripts/sql/05_evaluate.py --config {cfg} --stage grpo_steps",
                        ["results/grpo_steps.summary.json"],
                        ["results/grpo_steps.summary.json", "results/grpo_steps.jsonl"]),
}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# Uploads and downloads of large files take longer than the CLI's default 120 s request timeout.
ENV = {**os.environ, "COLAB_CLI_REQUEST_TIMEOUT": "1800"}


def colab(*args, timeout=None, check=True, retries=1):
    cmd = [COLAB, *args]
    for attempt in range(retries):
        r = subprocess.run(cmd, stdin=subprocess.DEVNULL, text=True, capture_output=True, timeout=timeout, env=ENV)
        if r.returncode == 0 or attempt == retries - 1:
            break
        log(f"{args[0]} failed, retrying ({(r.stdout + r.stderr).strip()[-200:]})")
        time.sleep(20)
    out = (r.stdout + r.stderr).strip()
    if check and r.returncode != 0:
        raise RuntimeError(f"{' '.join(args[:3])} failed ({r.returncode}): {out[-2000:]}")
    return out


def run_remote(session, shell_cmd, timeout_s=0):
    """Run a shell command on the session, streaming its output here (keeps the idle timer alive)."""
    code = (
        "import subprocess, sys\n"
        f"p = subprocess.Popen({('export VLLM_WORKER_MULTIPROC_METHOD=spawn TOKENIZERS_PARALLELISM=false; mkdir -p ' + REMOTE + ' && cd ' + REMOTE + ' && ' + shell_cmd)!r}, shell=True, "
        "cwd='/content', stdout=subprocess.PIPE, "
        "stderr=subprocess.STDOUT, text=True, bufsize=1)\n"
        "for line in p.stdout:\n    print(line, end='', flush=True)\n"
        "rc = p.wait()\nprint(f'__EXIT__ {rc}', flush=True)\nsys.exit(rc)\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code)
    cmd = [COLAB, "exec", "-s", session, "-f", f.name, "--timeout", str(timeout_s or 0)]
    p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         env=ENV)
    last = ""
    for line in p.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        last = line
    rc = p.wait()
    os.unlink(f.name)
    if rc != 0 or "__EXIT__ 0" not in last:
        raise RuntimeError(f"remote command failed: {shell_cmd}")


def pack(paths, dest, base):
    with tarfile.open(dest, "w:gz") as tar:
        for p in paths:
            tar.add(os.path.join(base, p), p)


TAKEOVER = os.path.join(ROOT, "runs", ".colab_takeover")


def session_alive(session):
    r = subprocess.run([COLAB, "status", "-s", session], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                       timeout=120, env=ENV)
    return r.returncode == 0 and "not found" not in (r.stdout + r.stderr)


def allocate(session, gpus, wait_hours):
    if session_alive(session):
        log(f"reusing the running session {session}")
        return "reused"
    deadline = time.time() + wait_hours * 3600
    while True:
        for gpu in gpus:
            gpu_args = [] if gpu == "CPU" else ["--gpu", gpu]   # CPU: a cheap machine for testing the runner
            out = colab("new", "-s", session, *gpu_args, timeout=900, check=False)
            if "READY" in out:
                log(f"got a {gpu}")
                return gpu
            log(f"no {gpu}: {out.splitlines()[-1][:160] if out else '?'}")
        if time.time() > deadline:
            raise RuntimeError(f"no GPU from {gpus} within {wait_hours} h")
        time.sleep(300)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="+", required=True, choices=list(STAGES))
    ap.add_argument("--gpus", nargs="+", default=["A100"])
    ap.add_argument("--session", default="sql")
    ap.add_argument("--wait-hours", type=float, default=6)
    ap.add_argument("--extra", default="", help="extra arguments for the GRPO stages, e.g. '--max-steps 200'")
    ap.add_argument("--keep", action="store_true", help="leave the session running at the end")
    ap.add_argument("--linger", type=float, default=15,
                    help="after a failure, keep the session this many minutes so a fixed rerun can reuse it")
    args = ap.parse_args()

    todo = [s for s in args.stages if not all(os.path.exists(os.path.join(ROOT, RUN, f)) for f in STAGES[s][1])]
    if not todo:
        log("every stage is already done")
        return
    log(f"stages to run: {todo}")
    tmp = tempfile.mkdtemp()
    code_tgz, data_tgz, run_tgz = (os.path.join(tmp, n) for n in ("code.tgz", "spider.tgz", "run.tgz"))
    subprocess.run(["tar", "czf", code_tgz, "--exclude=__pycache__", "pyproject.toml", "kwa", "t2s", "scripts",
                    "configs", "tests"], cwd=ROOT, check=True, env={**os.environ, "COPYFILE_DISABLE": "1"})
    subprocess.run(["tar", "czf", data_tgz, "spider"], cwd=os.path.join(ROOT, "data"), check=True,
                   env={**os.environ, "COPYFILE_DISABLE": "1"})
    # Earlier stage outputs that later stages need (small files and adapters, not merged models).
    local_run = os.path.join(ROOT, RUN)
    carry = [p for p in ("sft.jsonl", "rl.jsonl", "rl_nosft.jsonl", "sft", "results") if os.path.exists(os.path.join(local_run, p))]
    if carry:
        pack(carry, run_tgz, local_run)

    with open(TAKEOVER, "w") as f:   # tells a lingering earlier runner not to stop the session
        f.write(str(time.time()))
    reused = allocate(args.session, args.gpus, args.wait_hours) == "reused"
    failed = False
    try:
        log("uploading")
        colab("upload", "-s", args.session, code_tgz, "/content/code.tgz", timeout=1800, retries=4)
        colab("upload", "-s", args.session, data_tgz, "/content/spider.tgz", timeout=3600, retries=4)
        if carry:
            colab("upload", "-s", args.session, run_tgz, "/content/run.tgz", timeout=3600, retries=4)
        setup = (f"if [ -f /content/.setup_done ]; then (pkill -f 'python scripts/[s]ql/|python scripts/[0]3_train' || true) && sleep 5 && "
                 "tar xzf /content/code.tgz && rm -rf data/spider && tar xzf /content/spider.tgz -C data && "
                 + (f"tar xzf /content/run.tgz -C {RUN}; " if carry else "true; ")
                 + "echo reused setup; exit 0; fi; "
                 f"mkdir -p {REMOTE}/data {REMOTE}/{RUN} && tar xzf /content/code.tgz && "
                 f"tar xzf /content/spider.tgz -C data && "
                 + (f"tar xzf /content/run.tgz -C {RUN} && " if carry else "")
                 + "(nvidia-smi --query-gpu=name,memory.total --format=csv || true) && "
                 "pip install -q -e '.[dev]' vllm 2>&1 | grep -v 'dependency resolver\\|requires\\|^$' | tail -5; "
                 "python -c 'import torch, vllm, trl; print(torch.__version__, vllm.__version__, trl.__version__, "
                 "torch.cuda.is_available() and torch.cuda.get_device_name())' && python -m pytest -q 2>&1 | tail -1 && "
                 "touch /content/.setup_done")
        run_remote(args.session, f"mkdir -p {REMOTE} && cd {REMOTE} && {setup}")
        # The merged SFT model (8 GB) is not downloaded; rebuild it from the adapter on a new session.
        run_remote(args.session, f"cd {REMOTE} && if [ -d {RUN}/sft ] && [ ! -d {RUN}/sft-merged ]; then "
                                 f"python scripts/03_train_sft.py --config {CONFIG} --merge-only; fi")
        for stage in todo:
            cmd, _, outputs = STAGES[stage]
            log(f"=== stage {stage}")
            t0 = time.time()
            run_remote(args.session, cmd.format(cfg=CONFIG, extra=args.extra))
            log(f"stage {stage} took {(time.time() - t0) / 60:.1f} min; downloading results")
            if not outputs:
                continue
            remote_tgz = f"/content/out_{stage}.tgz"
            run_remote(args.session, f"cd {RUN} && tar czf {remote_tgz} --exclude='checkpoint-*' "
                                     + " ".join(outputs))
            local_tgz = os.path.join(tmp, f"out_{stage}.tgz")
            colab("download", "-s", args.session, remote_tgz, local_tgz, timeout=3600, retries=4)
            os.makedirs(local_run, exist_ok=True)
            with tarfile.open(local_tgz) as tar:
                tar.extractall(local_run, filter="data")
            log(f"saved {outputs} in {RUN}")
        log("all stages done")
    except BaseException:
        failed = True
        raise
    finally:
        if failed and args.linger and not args.keep:
            start = os.path.getmtime(TAKEOVER)
            log(f"failed; keeping the session {args.linger:.0f} min for a rerun to reuse")
            end = time.time() + args.linger * 60
            while time.time() < end:
                time.sleep(15)
                if os.path.getmtime(TAKEOVER) != start:
                    log("a new run took over the session")
                    return
        if not args.keep:
            log("stopping the session")
            colab("stop", "-s", args.session, timeout=300, check=False)


if __name__ == "__main__":
    main()
