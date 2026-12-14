"""Reward functions. Each TRL reward function gets (prompts, completions, completion_ids, **dataset_columns)."""
from .parsing import answers_match, parse_completion


def decision_reward(text: str, gold: float, cost: float, oracle_correct: bool, r: dict, *,
                    token_cost: float = 0.0, n_tokens: int = 0, modes=("fast", "think", "escalate")) -> float:
    """Outcome reward minus token_cost per 100 generated tokens. A mode that is not enabled counts as malformed."""
    p = parse_completion(text)
    if p.mode not in modes:
        outcome = r["malformed"]
    elif p.mode == "escalate":
        outcome = (r["correct"] if oracle_correct else r["oracle_wrong"]) - cost
    elif p.answer is None:
        outcome = r["malformed"]
    else:
        outcome = r["correct"] if answers_match(p.answer, gold) else r["wrong"]
    return outcome - token_cost * n_tokens / 100


def answer_threshold(cost: float, r: dict, oracle_accuracy: float) -> float:
    """Confidence above which answering beats escalating in expectation (ignoring token cost).
    Answer iff p*correct + (1-p)*wrong > E[escalate]  <=>  p > (E[esc] - wrong) / (correct - wrong)."""
    e_esc = oracle_accuracy * r["correct"] + (1 - oracle_accuracy) * r["oracle_wrong"] - cost
    return (e_esc - r["wrong"]) / (r["correct"] - r["wrong"])


def best_mode(p_fast: float, p_think: float, think_tokens: float, cost: float, token_cost: float,
              r: dict, oracle_accuracy: float, modes=("fast", "think", "escalate")) -> str:
    """The mode with the highest expected reward, given how often fast / think are right.
    Used to label SFT data and to score routing decisions against hindsight."""
    def ev(p):
        return p * r["correct"] + (1 - p) * r["wrong"]
    values = {
        "fast": ev(p_fast),
        "think": ev(p_think) - token_cost * think_tokens / 100,
        "escalate": oracle_accuracy * r["correct"] + (1 - oracle_accuracy) * r["oracle_wrong"] - cost,
    }
    return max((m for m in modes), key=lambda m: values[m])


def _text(completion) -> str:
    # TRL passes strings for plain prompts and message lists for conversational ones.
    if isinstance(completion, list):
        return completion[-1]["content"] if completion else ""
    return completion


def make_reward_funcs(r: dict, modes):
    """Returns (funcs, weights). Functions with weight 0 are monitors: they only show up in the logs."""
    modes = tuple(modes)

    def decision(prompts, completions, gold, cost, token_cost, oracle_correct, completion_ids=None, **_):
        ids = completion_ids or [[]] * len(completions)
        return [
            decision_reward(_text(c), g, k, o, r, token_cost=t, n_tokens=len(i), modes=modes)
            for c, g, k, t, o, i in zip(completions, gold, cost, token_cost, oracle_correct, ids)
        ]

    def format_bonus(prompts, completions, **_):
        out = []
        for c in completions:
            p = parse_completion(_text(c))
            out.append(r["format_bonus"] if p.well_formed and p.mode in modes else 0.0)
        return out

    def _rate(mode):
        def f(prompts, completions, **_):
            return [1.0 if parse_completion(_text(c)).mode == mode else 0.0 for c in completions]
        f.__name__ = f"{mode}_rate"
        return f

    def wrong_answer_rate(prompts, completions, gold, **_):
        out = []
        for c, g in zip(completions, gold):
            p = parse_completion(_text(c))
            out.append(1.0 if p.answered and not answers_match(p.answer, g) else 0.0)
        return out

    monitors = [_rate(m) for m in modes] + [wrong_answer_rate]
    return [decision, format_bonus, *monitors], [1.0, 1.0] + [0.0] * len(monitors)
