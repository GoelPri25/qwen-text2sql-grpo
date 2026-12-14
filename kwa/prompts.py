"""Prompt templates. The forced prompts' output formats match the bodies of the decide prompt's
fast and think modes, so forced samples can be reused directly as SFT targets."""

_MODE_TEXT = {
    "fast": ("fast", "answer immediately, without working it out", "<mode>fast</mode>\n<answer>final number only</answer>"),
    "think": ("think", "work it out step by step, then answer",
              "<mode>think</mode>\n<reasoning>\nyour step-by-step work\n</reasoning>\n<answer>final number only</answer>"),
    "escalate": ("escalate", "hand the problem to a much stronger cloud model", "<mode>escalate</mode>"),
}

DECIDE_SYSTEM = """You are a small assistant running locally on the user's device. For each problem, first choose a mode:
{mode_list}

Scoring for each problem:
- Your answer is correct: +{correct:g}
- Your answer is wrong: {wrong:g}
- You escalate: +{correct:g} minus an escalation cost of {cost:.2f}
- Every 100 tokens you write cost {token_cost:.2f}, so long reasoning is only worth it when it changes the answer.

Pick the cheapest mode that will still be right. Escalate when you are likely to be wrong even after thinking.

Start your response with the mode tag and follow its format exactly:
{formats}"""

FORCED_THINK = """You are a careful math assistant. Solve the problem.

Respond in exactly this format:
<reasoning>
your step-by-step work
</reasoning>
<answer>final number only</answer>"""

FORCED_FAST = """You are a math assistant. Give the final answer immediately, without any working.

Respond in exactly this format:
<answer>final number only</answer>"""


# Worked examples for the few-shot prompting baseline (hand-written, not from GSM8K, so no test leakage).
# Shown as earlier chat turns, using the default costs.
FEWSHOT = [
    ("A pack has 12 pencils. How many pencils are in 3 packs?",
     "<mode>fast</mode>\n<answer>36</answer>"),
    ("Maya buys 4 notebooks at $3 each and 2 pens at $1.50 each. She pays with a $20 bill. How much change does she get?",
     "<mode>think</mode>\n<reasoning>\nNotebooks: 4 x 3 = 12 dollars. Pens: 2 x 1.50 = 3 dollars. Total: 12 + 3 = 15 dollars.\n"
     "Change: 20 - 15 = 5 dollars.\n</reasoning>\n<answer>5</answer>"),
    ("A tank fills through pipe A in 6 hours and through pipe B in 9 hours, while a drain empties it in 12 hours. "
     "The tank starts one third full, pipe A runs alone for 1 hour, then all three run together. "
     "How many more minutes until the tank is full?",
     "<mode>escalate</mode>"),
]


def decide_system(modes: list[str], cost: float, token_cost: float, reward_cfg: dict) -> str:
    mode_list = "\n".join(f"- {_MODE_TEXT[m][0]}: {_MODE_TEXT[m][1]}" for m in modes)
    formats = "\n\nOr:\n".join(_MODE_TEXT[m][2] for m in modes)
    return DECIDE_SYSTEM.format(mode_list=mode_list, correct=reward_cfg["correct"], wrong=reward_cfg["wrong"],
                                cost=cost, token_cost=token_cost, formats=formats)


def render(tokenizer, system: str, question: str, examples=()) -> str:
    """Render a chat prompt to a plain string, with the model's built-in thinking mode off
    (the think mode's <reasoning> block replaces it). `examples` are (question, response) turns shown first."""
    messages = [{"role": "system", "content": system}]
    for q, a in examples:
        messages += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    messages.append({"role": "user", "content": question})
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def decide_prompt(tokenizer, question: str, cfg: dict, cost: float, token_cost: float, fewshot: bool = False) -> str:
    examples = [(q, a) for q, a in FEWSHOT if a.split("</mode>")[0].removeprefix("<mode>") in cfg["modes"]] if fewshot else ()
    return render(tokenizer, decide_system(cfg["modes"], cost, token_cost, cfg["reward"]), question, examples)


def forced_prompt(tokenizer, question: str, mode: str = "think") -> str:
    return render(tokenizer, FORCED_THINK if mode == "think" else FORCED_FAST, question)
