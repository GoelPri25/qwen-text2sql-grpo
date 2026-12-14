import pytest

from kwa.metrics import router_curve, summarize


def rec(mode, local_correct, fast_ok, think_ok, oracle_correct=True, tokens=10):
    return dict(mode=mode, local_correct=local_correct, forced_fast_correct=fast_ok, forced_think_correct=think_ok,
                oracle_correct=oracle_correct, reward=0.0, tokens=tokens)


def test_summarize():
    records = [
        rec("fast", True, True, True),          # right, cheap
        rec("think", True, True, True),         # right, but overthought
        rec("think", False, False, False),      # confidently wrong
        rec("escalate", False, False, False),   # good escalation
        rec("escalate", False, False, True),    # unnecessary escalation
        rec(None, False, False, True),          # malformed
    ]
    m = summarize(records, price_per_query=0.01)
    assert m["system_accuracy"] == pytest.approx(4 / 6)
    assert (m["fast_rate"], m["think_rate"], m["escalation_rate"]) == pytest.approx((1 / 6, 2 / 6, 2 / 6))
    assert m["confidently_wrong_rate"] == pytest.approx(1 / 6)
    assert m["malformed_rate"] == pytest.approx(1 / 6)
    assert (m["fast_accuracy"], m["think_accuracy"]) == pytest.approx((1.0, 0.5))
    assert m["escalate_recall"] == pytest.approx(1 / 2)
    assert m["escalate_precision"] == pytest.approx(1 / 2)
    assert m["overthink_rate"] == pytest.approx(1 / 2)
    assert m["cloud_cost_per_1k_usd"] == pytest.approx(1000 * 0.01 * 2 / 6)
    assert m["mean_local_tokens"] == 10


def test_router_curve():
    items = [
        {"agreement": 1.0, "majority_correct": True, "oracle_correct": True},
        {"agreement": 0.5, "majority_correct": False, "oracle_correct": True},
    ]
    never, some, always = router_curve(items, [0.0, 0.75, 1.01])
    assert (never["escalation_rate"], never["system_accuracy"]) == (0.0, 0.5)
    assert (some["escalation_rate"], some["system_accuracy"]) == (0.5, 1.0)
    assert always["escalation_rate"] == 1.0
