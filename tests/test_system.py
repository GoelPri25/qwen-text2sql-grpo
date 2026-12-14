"""AskSystem routing with stand-in local and cloud models (no weights loaded)."""
from kwa.system import AskSystem

CFG = {"modes": ["fast", "think", "escalate"], "reward": {"correct": 1.0, "wrong": -2.0},
       "generation": {"max_new_tokens": 64}}


class FakeTokenizer:
    def apply_chat_template(self, messages, **_):
        return messages[-1]["content"]


class FakeLocal:
    tokenizer = FakeTokenizer()

    def __init__(self, replies):
        self.replies = replies

    def generate(self, prompts, **_):
        return [[self.replies[p]] for p in prompts]

    def count_tokens(self, text):
        return len(text.split())


class FakeCloud:
    def __init__(self):
        self.asked = []

    def solve(self, questions, verbose=False):
        self.asked += questions
        return [{"text": "<answer>99</answer>", "answer": 99.0, "seconds": 0.5} for _ in questions]


def test_routing():
    local = FakeLocal({
        "easy": "<mode>fast</mode>\n<answer>4</answer>",
        "medium": "<mode>think</mode>\n<reasoning>2*3</reasoning>\n<answer>6</answer>",
        "hard": "<mode>escalate</mode>",
        "garbled": "I think it is 5",
    })
    cloud = FakeCloud()
    traces = AskSystem(local, cloud, CFG, cost=0.3, token_cost=0.05).run(["easy", "medium", "hard", "garbled"])
    assert [t["mode"] for t in traces] == ["fast", "think", "escalate", None]
    assert [t["answered_by"] for t in traces] == ["local", "local", "cloud", "cloud"]
    assert [t["final_answer"] for t in traces] == [4.0, 6.0, 99.0, 99.0]
    assert cloud.asked == ["hard", "garbled"]   # malformed output falls back to the cloud


def test_disabled_mode_and_no_fallback():
    local = FakeLocal({"q": "<mode>fast</mode>\n<answer>4</answer>"})
    cfg = {**CFG, "modes": ["think", "escalate"]}
    cloud = FakeCloud()
    tr = AskSystem(local, cloud, cfg, 0.3, 0.05, fallback="none").run(["q"])[0]
    assert tr["mode"] is None and tr["final_answer"] is None and cloud.asked == []
