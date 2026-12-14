"""Metrics for the fast / think / escalate system."""
from .parsing import MODES


def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def summarize(records: list[dict], price_per_query: float = 0.0) -> dict:
    """records: one per question with keys
    mode ('fast' | 'think' | 'escalate' | None), local_correct (bool), oracle_correct (bool), reward (float),
    tokens (int, local tokens generated), and optionally forced_fast_correct / forced_think_correct (bool):
    whether the model would have been right if made to answer fast / with reasoning."""
    n = len(records)
    if n == 0:
        return {}
    by = {m: [r for r in records if r["mode"] == m] for m in MODES}
    answered = by["fast"] + by["think"]
    esc = by["escalate"]
    system_correct = sum(r["oracle_correct"] for r in esc) + sum(r["local_correct"] for r in answered)
    wrong_local = sum(not r["local_correct"] for r in answered)

    out = {
        "n": n,
        "system_accuracy": system_correct / n,
        **{f"{m}_rate": len(by[m]) / n for m in MODES},
        "escalation_rate": len(esc) / n,
        "confidently_wrong_rate": wrong_local / n,   # answered locally and wrong
        "malformed_rate": (n - len(answered) - len(esc)) / n,
        "fast_accuracy": _mean(r["local_correct"] for r in by["fast"]),
        "think_accuracy": _mean(r["local_correct"] for r in by["think"]),
        "mean_local_tokens": _mean(r.get("tokens", 0) for r in records),
        "mean_reward": sum(r["reward"] for r in records) / n,
        "cloud_cost_per_1k_usd": 1000 * price_per_query * len(esc) / n,
    }

    # Calibration against what the model would have done if forced to answer.
    known = [r for r in records if r.get("forced_think_correct") is not None]
    hard = [r for r in known if not r["forced_think_correct"]]   # wrong even with reasoning
    esc_known = [r for r in known if r["mode"] == "escalate"]
    out["escalate_recall"] = _mean(r["mode"] == "escalate" for r in hard)   # hard ones it escalated
    out["escalate_precision"] = _mean(not r["forced_think_correct"] for r in esc_known)  # escalations that were needed
    easy = [r for r in records if r.get("forced_fast_correct")]          # right even without reasoning
    out["overthink_rate"] = _mean(r["mode"] != "fast" for r in easy)   # spent tokens or cloud $ it did not need
    return out


def router_curve(items: list[dict], thresholds: list[float]) -> list[dict]:
    """Self-consistency router baseline. items: {agreement, majority_correct, oracle_correct}.
    Escalate when agreement < threshold."""
    points = []
    for t in thresholds:
        esc = [i for i in items if i["agreement"] < t]
        ans = [i for i in items if i["agreement"] >= t]
        acc = (sum(i["oracle_correct"] for i in esc) + sum(i["majority_correct"] for i in ans)) / len(items)
        wrong = sum(not i["majority_correct"] for i in ans) / len(items)
        points.append({"threshold": t, "escalation_rate": len(esc) / len(items),
                       "system_accuracy": acc, "confidently_wrong_rate": wrong})
    return points
