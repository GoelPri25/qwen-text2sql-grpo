"""The runtime two-agent system: a small local model decides fast / think / escalate, and escalations
are actually sent to a cloud model, whose answer is returned.

    local = LocalModel("runs/gsm8k/grpo")
    system = AskSystem(local, CloudAgent(cfg), cfg, cost=0.3, token_cost=0.05)
    trace = system.run(["A farmer has 3 cows..."])[0]
    trace["final_answer"], trace["answered_by"]
"""
import os
import time
from concurrent.futures import ThreadPoolExecutor

from .generate import LocalModel
from .parsing import parse_completion
from .prompts import FORCED_THINK, decide_prompt, render


class CloudAgent:
    """The strong model. backend `api`: any OpenAI-compatible endpoint (vLLM serve, a hosted API).
    backend `hf`: load the model locally (for tests and demos without a server)."""

    def __init__(self, cfg: dict):
        self.cfg = c = cfg["cloud"]
        self.backend = c["backend"]
        if self.backend == "api":
            from openai import OpenAI

            self.client = OpenAI(base_url=c["base_url"], api_key=os.environ.get(c["api_key_env"], "EMPTY"))
        elif self.backend == "hf":
            self.model = LocalModel(c["model"], cfg["generation"]["backend"], cfg["generation"]["batch_size"],
                                    cfg["seed"])
        else:
            raise ValueError(f"unknown cloud backend {self.backend!r}")

    def _ask_api(self, question: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.cfg["model"], max_tokens=self.cfg.get("max_tokens"),
            messages=[{"role": "system", "content": FORCED_THINK}, {"role": "user", "content": question}],
            extra_body=self.cfg.get("extra_body") or None,
        )
        return resp.choices[0].message.content or ""

    def solve(self, questions: list[str], verbose: bool = False) -> list[dict]:
        """Returns {text, answer, seconds} per question. `seconds` is per question for the API backend and
        the batch time split evenly for the hf backend."""
        if not questions:
            return []
        if self.backend == "api":
            def timed(q):
                t = time.perf_counter()
                text = self._ask_api(q)
                return text, time.perf_counter() - t
            with ThreadPoolExecutor(self.cfg.get("concurrency", 16)) as pool:
                outs = list(pool.map(timed, questions))
        else:
            t = time.perf_counter()
            prompts = [render(self.model.tokenizer, FORCED_THINK, q) for q in questions]
            texts = [o[0] for o in self.model.generate(prompts, max_new_tokens=self.cfg.get("max_tokens") or 512,
                                                       verbose=verbose)]
            per = (time.perf_counter() - t) / len(questions)
            outs = [(text, per) for text in texts]
        return [{"text": text, "answer": parse_completion(text, default_mode="think").answer, "seconds": s}
                for text, s in outs]


class AskSystem:
    """Local model routes; the cloud agent handles escalations. A malformed local output is escalated
    (the safe fallback) unless fallback is set to "none"."""

    def __init__(self, local: LocalModel, cloud: CloudAgent | None, cfg: dict, cost: float, token_cost: float,
                 fallback: str = "escalate"):
        self.local, self.cloud, self.cfg = local, cloud, cfg
        self.cost, self.token_cost, self.fallback = cost, token_cost, fallback

    def run(self, questions: list[str], verbose: bool = False) -> list[dict]:
        tok = self.local.tokenizer
        t = time.perf_counter()
        prompts = [decide_prompt(tok, q, self.cfg, self.cost, self.token_cost) for q in questions]
        texts = [o[0] for o in self.local.generate(prompts, max_new_tokens=self.cfg["generation"]["max_new_tokens"],
                                                   verbose=verbose)]
        local_s = (time.perf_counter() - t) / max(1, len(questions))

        traces = []
        for q, text in zip(questions, texts):
            p = parse_completion(text)
            mode = p.mode if p.mode in self.cfg["modes"] else None
            usable = mode is not None and (mode == "escalate" or p.answer is not None)
            send = mode == "escalate" or (not usable and self.fallback == "escalate")
            traces.append({
                "question": q, "mode": mode, "local_text": text, "local_tokens": self.local.count_tokens(text),
                "local_answer": p.answer, "local_seconds": local_s, "escalated": send,
                "final_answer": p.answer if usable and not send else None,
                "answered_by": "cloud" if send else ("local" if usable else "none"),
            })

        todo = [tr for tr in traces if tr["escalated"]]
        if todo and self.cloud is None:
            raise RuntimeError("an escalation happened but no cloud agent is configured")
        for tr, res in zip(todo, self.cloud.solve([tr["question"] for tr in todo], verbose) if todo else []):
            tr.update(cloud_text=res["text"], cloud_seconds=res["seconds"], final_answer=res["answer"])
        return traces
