"""Parse model outputs and compare numeric answers.

The model picks a mode first, then (if it answers) gives its answer:

    <mode>fast</mode>
    <answer>42</answer>

    <mode>think</mode>
    <reasoning>step-by-step work</reasoning>
    <answer>42</answer>

    <mode>escalate</mode>

Deciding first means an escalation or a fast answer spends almost no local tokens."""
import re
from dataclasses import dataclass
from fractions import Fraction

MODES = ("fast", "think", "escalate")

_THINK_RE = re.compile(r"<think>.*?</think>", re.S)
_MODE_RE = re.compile(r"<mode>\s*([A-Za-z_]+)\s*</mode>")
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.S)
_STRICT = {
    "fast": re.compile(r"^\s*<mode>fast</mode>\s*<answer>(.*?)</answer>\s*$", re.S),
    "think": re.compile(r"^\s*<mode>think</mode>\s*<reasoning>.+?</reasoning>\s*<answer>(.*?)</answer>\s*$", re.S),
    "escalate": re.compile(r"^\s*<mode>escalate</mode>\s*$", re.S),
}
_BOXED_RE = re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?(?:\s*/\s*\d+)?")
_TAG_RE = re.compile(r"</?(?:mode|reasoning|answer)>")


@dataclass
class Parsed:
    mode: str | None        # "fast", "think", "escalate" or None (malformed)
    answer: float | None    # parsed number for fast / think
    well_formed: bool       # exact format for its mode

    @property
    def answered(self) -> bool:
        return self.mode in ("fast", "think")


def normalize_number(text: str | None) -> float | None:
    """Return the last number in `text` (commas, $ and % ignored), or None."""
    if text is None:
        return None
    cleaned = text.replace(",", "").replace("$", "").replace("%", "")
    matches = _NUMBER_RE.findall(cleaned)
    if not matches:
        return None
    token = matches[-1].replace(" ", "")
    try:
        return float(Fraction(token)) if "/" in token else float(token)
    except (ValueError, ZeroDivisionError):
        return None


def gsm8k_gold(answer_field: str) -> float:
    """GSM8K reference solutions end with '#### <number>'."""
    value = normalize_number(answer_field.split("####")[-1])
    if value is None:
        raise ValueError(f"no number in GSM8K answer: {answer_field!r}")
    return value


def answers_match(pred: float | None, gold: float) -> bool:
    if pred is None:
        return False
    return abs(pred - float(gold)) <= 1e-6 * max(1.0, abs(float(gold)))


def loose_answer(text: str) -> float | None:
    """The answer of free-form text: the last \\boxed{} if any, else the last number."""
    boxed = _BOXED_RE.findall(text)
    return normalize_number(boxed[-1] if boxed else text)


def parse_completion(text: str, default_mode: str | None = None) -> Parsed:
    """Parse a decide-mode completion. `default_mode` parses forced and cloud outputs, which have no mode tag
    (forced think: reasoning + answer; forced fast: answer only), as if they started with that tag; for those,
    an answer without <answer> tags is still read (\\boxed{} or the last number) but is not well-formed."""
    text = _THINK_RE.sub("", text)
    modes = [m.lower() for m in _MODE_RE.findall(text)]
    if not modes and default_mode:
        text = f"<mode>{default_mode}</mode>\n{text}"
        modes = [default_mode]
        if not _ANSWER_RE.search(text):
            return Parsed(default_mode, loose_answer(text.split("</mode>", 1)[1]), False)
    # Exactly one valid mode tag, otherwise malformed (stops hedging with several modes).
    if len(modes) != 1 or modes[0] not in MODES:
        return Parsed(None, None, False)
    mode = modes[0]
    if mode == "escalate":
        return Parsed(mode, None, bool(_STRICT["escalate"].match(text)))
    answers = _ANSWER_RE.findall(text)
    answer = normalize_number(answers[-1]) if answers else None
    well_formed = bool(_STRICT[mode].match(text)) and answer is not None and len(answers) == 1
    return Parsed(mode, answer, well_formed)


def format_number(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else f"{x:g}"


def canonical_fast(answer: float) -> str:
    return f"<mode>fast</mode>\n<answer>{format_number(answer)}</answer>"


def canonical_think(text: str, answer: float) -> str:
    """Rewrite a correct but loosely formatted reasoning completion into the exact think format:
    everything before the answer tag becomes the reasoning."""
    body = _THINK_RE.sub("", text).split("<answer>")[0]
    body = _TAG_RE.sub("", _MODE_RE.sub("", body)).strip()
    return f"<mode>think</mode>\n<reasoning>\n{body}\n</reasoning>\n<answer>{format_number(answer)}</answer>"


ESCALATE = "<mode>escalate</mode>"
