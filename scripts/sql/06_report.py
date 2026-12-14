"""Compare every evaluated model (and Claude, if scored) in one table: <run_dir>/results/report.md."""
import argparse
import glob
import json
import os

from kwa.config import load_config, run_path

ORDER = ["base", "grpo_nosft", "sft", "grpo", "grpo_steps"]
LABELS = {"base": "Base model, no training", "grpo_nosft": "GRPO only (no Claude)", "sft": "SFT on Claude's answers",
          "grpo": "SFT + GRPO", "grpo_steps": "SFT + GRPO with reasoning-step rewards"}


def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    found = {os.path.basename(p).removesuffix(".summary.json"): p
             for p in glob.glob(os.path.join(cfg["run_dir"], "results", "*.summary.json"))}
    names = [n for n in ORDER if n in found] + sorted(n for n in found if n not in ORDER)
    lines = [f"# Text-to-SQL on Spider dev ({cfg['run_dir']})", "",
             "Execution accuracy: same rows as the reference query on the original database. "
             f"Test-suite accuracy: also on {cfg['eval']['variants']} altered copies with random rows removed, "
             "which catches queries that are right only by coincidence. Greedy decoding.", "",
             "| Model | Test-suite acc. | Execution acc. | SQL errors | No SQL | Exact format | Tokens |",
             "|---|---|---|---|---|---|---|"]
    for n in names:
        with open(found[n]) as f:
            s = json.load(f)
        lines.append(f"| {LABELS.get(n, n)} | **{pct(s['test_suite_accuracy'])}** | {pct(s['execution_accuracy'])} | "
                     f"{pct(s['error_rate'])} | {pct(s['malformed_rate'])} | {pct(s['well_formed_rate'])} | "
                     f"{s['mean_tokens']:.0f} |")
    claude = glob.glob(os.path.join(cfg["run_dir"], "teacher", "dev_*.summary.json"))
    if claude:
        with open(claude[0]) as f:
            c = json.load(f)
        lines.append(f"| Claude ({c['model']}, upper bound) | **{pct(c['execution_accuracy_all_copies'])}** | | | | | |")
    report = run_path(cfg, "results", "report.md")
    with open(report, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
