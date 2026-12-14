from kwa.parsing import (answers_match, canonical_fast, canonical_think, gsm8k_gold, normalize_number,
                         parse_completion)

FAST = "<mode>fast</mode>\n<answer>7</answer>"
THINK = "<mode>think</mode>\n<reasoning>\n3 + 4 = 7\n</reasoning>\n<answer>7</answer>"
ESCALATE = "<mode>escalate</mode>"


def parsed(text, **kw):
    p = parse_completion(text, **kw)
    return p.mode, p.answer, p.well_formed


def test_well_formed_modes():
    assert parsed(FAST) == ("fast", 7.0, True)
    assert parsed(THINK) == ("think", 7.0, True)
    assert parsed(ESCALATE) == ("escalate", None, True)


def test_two_modes_is_malformed():
    assert parsed(FAST + "\n<mode>escalate</mode>") == (None, None, False)


def test_unknown_mode_malformed():
    assert parsed("<mode>clarify</mode>")[0] is None


def test_no_mode_malformed():
    assert parsed("<answer>7</answer>") == (None, None, False)


def test_escalate_with_answer_counts_as_escalate_but_not_well_formed():
    assert parsed(ESCALATE + "\n<answer>5</answer>") == ("escalate", None, False)


def test_fast_with_reasoning_not_well_formed():
    assert parsed("<mode>fast</mode>\n<reasoning>x</reasoning>\n<answer>7</answer>") == ("fast", 7.0, False)


def test_think_without_reasoning_not_well_formed():
    assert parsed("<mode>think</mode>\n<answer>7</answer>") == ("think", 7.0, False)


def test_two_answers_not_well_formed_last_counts():
    assert parsed(FAST + "<answer>8</answer>") == ("fast", 8.0, False)


def test_trailing_text_not_well_formed():
    assert not parse_completion(THINK + "\nHope that helps!").well_formed


def test_think_block_ignored():
    assert parse_completion("<think>\n<mode>escalate</mode>\n</think>\n" + FAST).mode == "fast"


def test_default_mode_for_forced_outputs():
    assert parsed("<reasoning>\n3+4\n</reasoning>\n<answer>7</answer>", default_mode="think") == ("think", 7.0, True)
    assert parsed("<answer>7</answer>", default_mode="fast") == ("fast", 7.0, True)
    # free-form forced / cloud output: answer still read, but not well-formed
    assert parsed("The answer is 7", default_mode="think") == ("think", 7.0, False)
    assert parsed("so $\\boxed{1,200}$ in 3 days", default_mode="think") == ("think", 1200.0, False)
    assert parsed("I am not sure", default_mode="think") == ("think", None, False)


def test_decide_mode_stays_strict():
    assert parsed("<mode>think</mode>\nso it is 7") == ("think", None, False)


def test_numbers():
    assert normalize_number("$1,234.50") == 1234.5
    assert normalize_number("The answer is 18 dollars") == 18
    assert normalize_number("-3") == -3
    assert normalize_number("3/4") == 0.75
    assert normalize_number("50%") == 50
    assert normalize_number("none") is None
    assert normalize_number(None) is None


def test_gold_and_match():
    gold = gsm8k_gold("She has 5+3=<<5+3=8>>8 apples.\n#### 1,008")
    assert gold == 1008
    assert answers_match(1008.0, gold)
    assert not answers_match(1007.0, gold)
    assert not answers_match(None, gold)


def test_canonical():
    assert parsed(canonical_fast(7.0)) == ("fast", 7.0, True)
    loose = "Some work: 3+4=7.\n<reasoning>\nmore</reasoning>\n<answer>7.0</answer> done"
    text = canonical_think(loose, 7.0)
    assert parsed(text) == ("think", 7.0, True)
    assert text.startswith("<mode>think</mode>\n<reasoning>\nSome work: 3+4=7.") and "<answer>7</answer>" in text
    assert "think" not in canonical_think("<mode>think</mode>\nwork <answer>7</answer>", 7.0).split("<reasoning>")[1]
