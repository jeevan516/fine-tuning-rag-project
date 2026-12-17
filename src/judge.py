"""Optional LLM judge (Groq). A SEPARATE, clearly labelled metric; the deterministic rubric never uses it.

Without GROQ_API_KEY the judge reports ``skipped``. It scores the *raw* RAG answers on supported
cases for groundedness in the retrieved text and for helpfulness, 1-5, temperature 0.
"""

from __future__ import annotations

import json
import os
import re
import time

import httpx

URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-20b"
PROMPT = (
    "You grade a customer-support answer. Use ONLY the approved context. Reply with JSON only: "
    '{"grounded": 1-5, "helpful": 1-5, "note": "<=20 words"}. grounded: 5 = every claim is '
    "supported by the context, 1 = contradicts or invents. helpful: 5 = directly answers the "
    "question with the right next action, 1 = does not answer."
)


class GroqJudge:
    label = "LLM judge (Groq), separate from the deterministic rubric"

    def __init__(self, api_key: str, model: str | None = None, timeout: float = 60.0) -> None:
        self.api_key = api_key
        self.model = model or os.getenv("GROQ_MODEL", "").strip() or DEFAULT_MODEL
        self.timeout = timeout

    @classmethod
    def from_env(cls) -> GroqJudge | None:
        key = os.getenv("GROQ_API_KEY", "").strip()
        return cls(key) if key else None

    def _grade(self, question: str, context: str, answer: str) -> dict:
        body = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": 1500,
            "messages": [
                {"role": "system", "content": PROMPT},
                {
                    "role": "user",
                    "content": f"Approved context:\n{context}\n\nQuestion: {question}\n\nAnswer:\n{answer}",
                },
            ],
        }
        response = None
        for attempt in range(5):  # the free tier rate-limits: back off and retry on 429/5xx
            response = httpx.post(
                URL,
                json=body,
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=self.timeout,
            )
            if response.status_code not in (429, 500, 502, 503):
                break
            time.sleep(min(30.0, float(response.headers.get("retry-after", 2 ** (attempt + 1)))))
        assert response is not None
        response.raise_for_status()
        content = response.json()["choices"][0]["message"].get("content") or ""
        match = re.search(r"\{.*\}", content, re.S)
        if not match:
            raise ValueError("judge returned no JSON")
        data = json.loads(match.group(0))
        return {
            "grounded": int(data["grounded"]),
            "helpful": int(data["helpful"]),
            "note": str(data.get("note", ""))[:200],
        }

    def run(self, cases, contexts: list[str], systems) -> dict:
        """``contexts[i]`` is the retrieved evidence text shown to the systems for ``cases[i]``."""
        out: dict = {"status": "ok", "model": self.model, "scores": {}}
        for name, data in systems.items():
            if name == "base-only":
                continue
            scores = []
            for case, context, row in zip(cases, contexts, data["rows"], strict=True):
                if case.should_abstain or not row["raw_answer"]:
                    continue
                time.sleep(float(os.getenv("JUDGE_PAUSE_SECONDS", "3")))
                try:
                    grade = self._grade(case.question, context, row["raw_answer"])
                except (
                    Exception
                ) as error:  # network, quota, parse: record, never fail the benchmark
                    grade = {"error": type(error).__name__}
                scores.append({"id": case.id, **grade})
            ok = [s for s in scores if "grounded" in s]
            out["scores"][name] = {
                "n": len(ok),
                "errors": len(scores) - len(ok),
                "grounded_mean": sum(s["grounded"] for s in ok) / len(ok) if ok else None,
                "helpful_mean": sum(s["helpful"] for s in ok) / len(ok) if ok else None,
                "rows": scores,
            }
        return out


def skipped() -> dict:
    return {"status": "skipped", "reason": "GROQ_API_KEY is not set; deterministic rubric only"}
