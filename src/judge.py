"""LLM-as-judge faithfulness evaluator strictly verifying answer claims against retrieved chunks."""

from dataclasses import asdict, dataclass
import json
import os
import re
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from langchain_groq import ChatGroq

from src.config import GROQ_MODEL, JUDGE_TEMPERATURE

load_dotenv()


@dataclass
class FaithfulnessJudgment:
    faithful: bool
    faithfulness_score: float
    supported_claims: List[str]
    unsupported_claims: List[str]
    rationale: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def parse_judge_json(raw_text: str) -> FaithfulnessJudgment:
    """Parse JSON from judge LLM output, tolerating markdown code fences."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)

    data = json.loads(cleaned)
    supported = [str(x) for x in data.get("supported_claims", [])]
    unsupported = [str(x) for x in data.get("unsupported_claims", [])]
    faithful = bool(data.get("faithful", len(unsupported) == 0))
    score = float(data.get("faithfulness_score", 1.0 if faithful else 0.0))
    score = max(0.0, min(1.0, score))
    rationale = str(data.get("rationale", "")).strip()
    return FaithfulnessJudgment(
        faithful=faithful,
        faithfulness_score=round(score, 4),
        supported_claims=supported,
        unsupported_claims=unsupported,
        rationale=rationale,
    )


class FaithfulnessJudge:
    """Zero-temperature LLM judge checking whether an answer sticks strictly to retrieved chunks."""

    def __init__(self, model_name: str = GROQ_MODEL, llm: Optional[Any] = None) -> None:
        self.model_name = model_name
        self._llm = llm

    @property
    def llm(self) -> Any:
        if self._llm is None:
            api_key = os.getenv("GROQ_API_KEY")
            if not api_key:
                raise RuntimeError("GROQ_API_KEY is required to run the faithfulness judge.")
            self._llm = ChatGroq(
                model=self.model_name,
                temperature=JUDGE_TEMPERATURE,
                api_key=api_key,
            )
        return self._llm

    def evaluate(
        self,
        question: str,
        retrieved_chunks: List[Dict[str, Any]],
        answer: str,
    ) -> FaithfulnessJudgment:
        context = "\n\n".join(
            f"[{c['chunk_id']}] ({c.get('source', '')}, p.{c.get('page', '?')}):\n{c['text']}"
            for c in retrieved_chunks
        )
        prompt = f"""You are a strict RAG faithfulness auditor.
Your ONLY job is to verify whether every factual/pedagogical claim in ANSWER is directly supported by RETRIEVED CHUNKS.
- If the answer correctly states "Insufficient information in the retrieved pedagogy chunks." when context lacks the answer, that IS faithful (true, score 1.0).
- If the answer introduces facts, verbs, rules, or definitions NOT present in RETRIEVED CHUNKS, list them under unsupported_claims and set faithful=false.
- If the answer cites a [chunk_id] that does not contain that claim, flag it as unsupported.

QUESTION:
{question}

RETRIEVED CHUNKS:
{context}

ANSWER:
{answer}

Respond with ONLY valid JSON matching this schema:
{{
  "faithful": true or false,
  "faithfulness_score": float between 0.0 and 1.0 (supported / total claims),
  "supported_claims": ["..."],
  "unsupported_claims": ["..."],
  "rationale": "1-2 sentence explanation"
}}"""
        resp = self.llm.invoke(prompt)
        raw = str(getattr(resp, "content", resp))
        return parse_judge_json(raw)
