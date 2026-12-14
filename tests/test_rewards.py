import pytest

from kwa.rewards import answer_threshold, best_mode, decision_reward, make_reward_funcs

R = {"correct": 1.0, "wrong": -2.0, "oracle_wrong": 0.0, "malformed": -1.0, "format_bonus": 0.1}
FAST = "<mode>fast</mode>\n<answer>7</answer>"
THINK = "<mode>think</mode>\n<reasoning>\nok\n</reasoning>\n<answer>7</answer>"
WRONG = "<mode>think</mode>\n<reasoning>\nok\n</reasoning>\n<answer>8</answer>"
ESC = "<mode>escalate</mode>"
JUNK = "the answer is 7"


@pytest.mark.parametrize("text,oracle,expected", [
    (FAST, True, 1.0),
    (THINK, True, 1.0),
    (WRONG, True, -2.0),
    (ESC, True, 0.7),
    (ESC, False, -0.3),
    (JUNK, True, -1.0),
    ("<mode>think</mode><reasoning>x</reasoning>", True, -1.0),   # answering mode, no number
])
def test_decision_reward(text, oracle, expected):
    assert decision_reward(text, 7.0, 0.3, oracle, R) == pytest.approx(expected)


def test_token_cost_and_disabled_mode():
    assert decision_reward(THINK, 7.0, 0.3, True, R, token_cost=0.05, n_tokens=200) == pytest.approx(0.9)
    assert decision_reward(FAST, 7.0, 0.3, True, R, modes=("think", "escalate")) == pytest.approx(-1.0)


def test_threshold():
    # Perfect cloud, cost 0.3: escalate = 0.7, answer = 3p - 2 -> p > 0.9
    assert answer_threshold(0.3, R, 1.0) == pytest.approx(0.9)
    assert answer_threshold(0.7, R, 1.0) == pytest.approx(0.7667, abs=1e-3)


def test_best_mode():
    kw = dict(think_tokens=200, cost=0.3, token_cost=0.05, r=R, oracle_accuracy=1.0)
    assert best_mode(1.0, 1.0, **kw) == "fast"       # fast is right: don't pay for thinking
    assert best_mode(0.0, 1.0, **kw) == "think"      # think 0.9 > escalate 0.7
    assert best_mode(0.0, 0.5, **kw) == "escalate"   # think -0.6 < escalate 0.7
    assert best_mode(0.0, 1.0, **{**kw, "token_cost": 0.2}) == "escalate"   # thinking too expensive
    assert best_mode(1.0, 1.0, modes=("think", "escalate"), **kw) == "think"


def test_trl_reward_funcs():
    funcs, weights = make_reward_funcs(R, ["fast", "think", "escalate"])
    assert [f.__name__ for f in funcs] == ["decision", "format_bonus", "fast_rate", "think_rate", "escalate_rate",
                                          "wrong_answer_rate"]
    assert weights == [1.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    comps = [FAST, THINK, WRONG, ESC, JUNK]
    cols = dict(gold=[7.0] * 5, cost=[0.3] * 5, token_cost=[0.1] * 5, oracle_correct=[True] * 5,
                completion_ids=[[0] * 10, [0] * 100, [0] * 100, [0] * 5, [0] * 10])
    decision, fmt, fast, think, esc, wrong = (f(["p"] * 5, comps, **cols) for f in funcs)
    assert decision == pytest.approx([0.99, 0.9, -2.1, 0.695, -1.01])
    assert fmt == [0.1, 0.1, 0.1, 0.1, 0.0]
    assert (fast, think, esc) == ([1, 0, 0, 0, 0], [0, 1, 1, 0, 0], [0, 0, 0, 1, 0])
    assert wrong == [0.0, 0.0, 1.0, 0.0, 0.0]
    # conversational completions (list of messages)
    msgs = [[{"role": "assistant", "content": c}] for c in comps]
    assert funcs[0](["p"] * 5, msgs, **cols) == pytest.approx(decision)
