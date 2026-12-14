"""Compare all evaluated stages with the baselines and draw the accuracy-vs-escalation chart."""
import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from kwa.config import load_config, run_path  # noqa: E402
from kwa.io import read_jsonl  # noqa: E402
from kwa.metrics import router_curve  # noqa: E402
from kwa.oracle import oracle_map  # noqa: E402


def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    price = cfg["oracle"]["price_per_query_usd"]

    labels = read_jsonl(run_path(cfg, "labels_test.jsonl"))
    oracle = oracle_map(cfg, labels, "test")
    items = [{**l, "oracle_correct": oracle[l["id"]]} for l in labels]
    n = len(items)
    cloud_acc = sum(i["oracle_correct"] for i in items) / n
    local_acc = sum(i["p_correct"] for i in items) / n
    fast_acc = sum(i["fast"]["p_correct"] for i in items) / n
    think_tokens = sum(sum(i["tokens"]) / len(i["tokens"]) for i in items) / n
    fast_tokens = sum(sum(i["fast"]["tokens"]) / len(i["fast"]["tokens"]) for i in items) / n
    curve = router_curve(items, [i / 20 for i in range(21)])
    k = len(items[0]["correct"])

    lines = [f"# Know When to Ask: results ({cfg['run_dir']})", "",
             f"Test questions: {n}. Local model: `{cfg['model']['local']}`. Cloud model: `{cfg['cloud']['model']}` "
             f"(oracle mode: {cfg['oracle']['mode']}). Cloud price: ${price}/query. Modes: {', '.join(cfg['modes'])}.", "",
             "## Baselines (base model, sampled)", "",
             "| System | Accuracy | Escalated | Confidently wrong | Local tokens | Cloud $ / 1k |", "|---|---|---|---|---|---|",
             f"| Always fast | {pct(fast_acc)} | 0.0% | {pct(1 - fast_acc)} | {fast_tokens:.0f} | $0.00 |",
             f"| Always think | {pct(local_acc)} | 0.0% | {pct(1 - local_acc)} | {think_tokens:.0f} | $0.00 |",
             f"| Always cloud | {pct(cloud_acc)} | 100.0% | 0.0% | 0 | ${1000 * price:.2f} |"]
    for p in curve:
        if p["threshold"] in (0.5, 0.75, 1.0):
            lines.append(f"| Self-consistency router (think x{k}, agree < {p['threshold']:.2f} → escalate) "
                         f"| {pct(p['system_accuracy'])} | {pct(p['escalation_rate'])} | {pct(p['confidently_wrong_rate'])} "
                         f"| {k * think_tokens:.0f} | ${1000 * price * p['escalation_rate']:.2f} |")

    lines += ["", "## Trained models (greedy decoding)", "",
              "Overthink: of the questions it would get right answering fast, the share where it thought or escalated. "
              "Escalate recall / precision are measured against forced think mode.", "",
              "| Stage | Esc. cost | Token cost | Accuracy | Fast | Think | Escalated | Confidently wrong | Malformed "
              "| Local tokens | Overthink | Esc. recall | Esc. precision | Mean reward |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    ax1.plot([p["escalation_rate"] for p in curve], [p["system_accuracy"] for p in curve], "--",
             color="gray", label="Self-consistency router (base)")
    for x, y, label in ((0, fast_acc, "always fast"), (0, local_acc, "always think"), (1, cloud_acc, "always cloud")):
        ax1.scatter([x], [y], color="black", zorder=3)
        ax1.annotate(label, (x, y), textcoords="offset points", xytext=(5 if x == 0 else -70, 6))
    for x, y, label in ((fast_tokens, fast_acc, "always fast"), (think_tokens, local_acc, "always think")):
        ax2.scatter([x], [y], color="black", zorder=3)
        ax2.annotate(label, (x, y), textcoords="offset points", xytext=(5, 6))

    for path in sorted(glob.glob(os.path.join(cfg["run_dir"], "results", "*.summary.json"))):
        stage = os.path.basename(path).removesuffix(".summary.json")
        with open(path) as f:
            s = json.load(f)
        if "settings" not in s:
            continue   # results from the older answer-or-escalate format
        xs, ys, ts = [], [], []
        for m in sorted(s["settings"].values(), key=lambda m: (m["token_cost"], m["cost"])):
            lines.append(f"| {stage} | {m['cost']} | {m['token_cost']} | {pct(m['system_accuracy'])} | {pct(m['fast_rate'])} | "
                         f"{pct(m['think_rate'])} | {pct(m['escalation_rate'])} | {pct(m['confidently_wrong_rate'])} | "
                         f"{pct(m['malformed_rate'])} | {m['mean_local_tokens']:.0f} | {pct(m['overthink_rate'])} | "
                         f"{pct(m['escalate_recall'])} | {pct(m['escalate_precision'])} | {m['mean_reward']:.3f} |")
            xs.append(m["escalation_rate"])
            ys.append(m["system_accuracy"])
            ts.append(m["mean_local_tokens"])
        lines.append(f"| {stage} | forced fast | | {pct(s['forced_fast_accuracy'])} | 100.0% | | | | | | | | | |")
        lines.append(f"| {stage} | forced think | | {pct(s['forced_think_accuracy'])} | | 100.0% | | | | | | | | |")
        line, = ax1.plot(xs, ys, "o-", label=stage)
        ax2.plot(ts, ys, "o", color=line.get_color(), label=stage)

    ax1.set(xlabel="Share of questions sent to the cloud model", ylabel="System accuracy",
            title="Accuracy vs escalation (up and left is better)")
    ax2.set(xlabel="Local tokens per question", ylabel="System accuracy",
            title="Accuracy vs local compute (up and left is better)")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.legend()
    chart = run_path(cfg, "results", "pareto.png")
    plt.savefig(chart, dpi=150, bbox_inches="tight")
    lines += ["", "![accuracy vs escalation](pareto.png)", ""]
    report = run_path(cfg, "results", "report.md")
    with open(report, "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print(f"\nwrote {report} and {chart}")


if __name__ == "__main__":
    main()
