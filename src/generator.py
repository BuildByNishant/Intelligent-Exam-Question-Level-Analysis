"""Grounded RAG generator with inline [chunk_id] citations, token/cost tracking, and latency breakdown."""

from dataclasses import asdict, dataclass
import os
import re
import time
from typing import Any, Callable, Dict, List, Optional, TypedDict

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import END, StateGraph

from src.config import (
    DEFAULT_TOP_K,
    GROQ_MODEL,
    LLM_TEMPERATURE,
    MODEL_PRICING_PER_1M,
)
from src.ml_predictor import DifficultyPredictor, get_predictor
from src.retriever import PedagogyRetriever, RetrievalMode, RetrievedChunk, get_retriever

load_dotenv()

CHUNK_ID_PATTERN = re.compile(r"\[([a-z0-9_]+_p\d+_c\d+)\]")
SECTIONS = ["SUMMARY", "GAPS", "ADVICE", "REFS", "DISCLAIMER"]
AGENT_NODES = ["rag_retriever", "llm_analyser", "output_formatter"]


class AssessmentState(TypedDict, total=False):
    """Shared state passed between the three LangGraph agent nodes."""

    exam_questions: List[str]
    mode: str
    top_k: int
    retrieval: Any  # RetrievalResponse
    predicted_difficulty: str
    response: Any  # raw LLM message
    llm_ms: float
    result: Any  # GenerationResult


@dataclass
class GenerationResult:
    exam_questions: List[str]
    retrieval_mode: str
    predicted_difficulty: str
    retrieved_chunks: List[Dict[str, Any]]
    raw_analysis: str
    summary: str
    gaps: str
    advice: str
    refs: str
    disclaimer: str
    cited_chunk_ids: List[str]
    valid_cited_chunk_ids: List[str]
    invalid_cited_chunk_ids: List[str]
    citation_validity_pct: float
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float
    cost_per_100_queries_usd: float
    retrieval_ms: float
    rerank_ms: float
    llm_ms: float
    total_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def format_context_with_ids(chunks: List[RetrievedChunk]) -> str:
    """Format retrieved chunks with explicit [chunk_id] tags for grounded citation."""
    blocks = []
    for ch in chunks:
        blocks.append(f"[{ch.chunk_id}] ({ch.source}, p.{ch.page}):\n{ch.text}")
    return "\n\n".join(blocks)


def extract_section(text: str, section: str) -> str:
    """Extract a named section from the structured 5-section LLM output."""
    marker = f"{section}:"
    if marker not in text:
        return "Not available."
    start = text.index(marker) + len(marker)
    end = len(text)
    for other in SECTIONS:
        if other == section:
            continue
        other_marker = f"{other}:"
        pos = text.find(other_marker, start)
        if pos != -1 and pos < end:
            end = pos
    return text[start:end].strip()


def extract_citations(text: str, retrieved_ids: List[str]) -> Dict[str, Any]:
    """Extract [chunk_id] citations and validate them against retrieved chunks."""
    seen: List[str] = []
    for cid in CHUNK_ID_PATTERN.findall(text):
        if cid not in seen:
            seen.append(cid)

    retrieved_set = set(retrieved_ids)
    valid = [cid for cid in seen if cid in retrieved_set]
    invalid = [cid for cid in seen if cid not in retrieved_set]
    validity_pct = round((len(valid) / len(seen)) * 100.0, 2) if seen else 0.0
    return {
        "cited": seen,
        "valid": valid,
        "invalid": invalid,
        "validity_pct": validity_pct,
    }


def estimate_cost_usd(model_name: str, prompt_tokens: int, completion_tokens: int) -> float:
    rates = MODEL_PRICING_PER_1M.get(model_name, {"input": 0.59, "output": 0.79})
    cost = (prompt_tokens / 1_000_000.0) * rates["input"] + (
        completion_tokens / 1_000_000.0
    ) * rates["output"]
    return round(cost, 8)


def _extract_token_usage(response: Any) -> Dict[str, int]:
    usage = getattr(response, "usage_metadata", None) or {}
    if usage:
        return {
            "prompt_tokens": int(usage.get("input_tokens", 0)),
            "completion_tokens": int(usage.get("output_tokens", 0)),
        }
    meta = getattr(response, "response_metadata", None) or {}
    token_usage = meta.get("token_usage") or meta.get("usage") or {}
    return {
        "prompt_tokens": int(token_usage.get("prompt_tokens", 0)),
        "completion_tokens": int(token_usage.get("completion_tokens", 0)),
    }


def build_assessment_prompt(
    questions: List[str],
    chunks: List[RetrievedChunk],
    predicted_difficulty: str,
) -> str:
    context = format_context_with_ids(chunks)
    formatted_questions = "\n".join(f"{i+1}. {q}" for i, q in enumerate(questions))
    return f"""You are an expert educational assessment designer.
Using ONLY the pedagogy guidelines below, analyse the given exam questions.

GROUNDING & CITATION RULES (STRICT):
1. Cite the exact chunk ID in square brackets like [assess_p02_c00] or [bloom_p01_c01] immediately after every pedagogical claim, guideline, or Bloom's taxonomy reference.
2. Only cite chunk IDs present in PEDAGOGY GUIDELINES below. Never invent chunk IDs.
3. If the retrieved context does not cover a question's topic or is insufficient, explicitly state "Insufficient retrieved context" in GAPS rather than guessing.

ML Model predicted overall difficulty: {predicted_difficulty}

PEDAGOGY GUIDELINES:
{context}

EXAM QUESTIONS:
{formatted_questions}

Provide your analysis in EXACTLY this 5-section format:

SUMMARY: (overall quality and difficulty distribution with [chunk_id] citations)

GAPS: (learning gaps, missing Bloom's levels, or insufficient context with [chunk_id] citations)

ADVICE: (specific improvements for each question grounded with [chunk_id] citations)

REFS: (comma-separated list of cited [chunk_id] tags and what each supports)

DISCLAIMER: (educational and ethical notices about human-in-the-loop review)
"""


def build_qa_prompt(question: str, chunks: List[RetrievedChunk]) -> str:
    """Focused prompt for single-question RAG QA evaluation (50-question benchmark)."""
    context = format_context_with_ids(chunks)
    return f"""You are an educational assessment expert answering questions strictly from the provided pedagogy chunks.

RULES:
1. Answer concisely in 2-4 sentences using ONLY facts in the retrieved chunks below.
2. Cite the supporting chunk ID in square brackets like [assess_p02_c00] after every factual claim.
3. If the retrieved chunks do not contain the answer, respond: "Insufficient information in the retrieved pedagogy chunks."

RETRIEVED CHUNKS:
{context}

QUESTION: {question}

ANSWER:"""


class AssessmentRAGPipeline:
    """End-to-end grounded RAG pipeline with telemetry."""

    def __init__(
        self,
        retriever: Optional[PedagogyRetriever] = None,
        predictor: Optional[DifficultyPredictor] = None,
        model_name: str = GROQ_MODEL,
        temperature: float = LLM_TEMPERATURE,
        llm: Optional[Any] = None,
    ) -> None:
        self.retriever = retriever or get_retriever()
        self.predictor = predictor
        self.model_name = model_name
        self.temperature = temperature
        self._llm = llm

    @property
    def llm(self) -> Any:
        if self._llm is None:
            api_key = os.getenv("GROQ_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "GROQ_API_KEY is not set. Add it to .env or environment variables."
                )
            self._llm = ChatGroq(
                model=self.model_name,
                temperature=self.temperature,
                api_key=api_key,
            )
        return self._llm

    def _predict_difficulty(self, questions: List[str]) -> str:
        try:
            pred_engine = self.predictor or get_predictor()
            return pred_engine.predict(" ".join(questions)).difficulty
        except Exception:
            return "Unknown (M1 model not loaded)"

    # ── LangGraph nodes ─────────────────────────────────────────────
    def _node_retrieve(self, state: AssessmentState) -> Dict[str, Any]:
        questions = state["exam_questions"]
        ret = self.retriever.retrieve(
            " ".join(questions), mode=state["mode"], top_k=state["top_k"]  # type: ignore[arg-type]
        )
        return {"retrieval": ret, "predicted_difficulty": self._predict_difficulty(questions)}

    def _node_analyse(self, state: AssessmentState) -> Dict[str, Any]:
        prompt = build_assessment_prompt(
            state["exam_questions"], state["retrieval"].chunks, state["predicted_difficulty"]
        )
        t_llm = time.perf_counter()
        response = self.llm.invoke(prompt)
        return {"response": response, "llm_ms": (time.perf_counter() - t_llm) * 1000.0}

    def _node_format(self, state: AssessmentState) -> Dict[str, Any]:
        ret = state["retrieval"]
        response = state["response"]
        raw_text = str(getattr(response, "content", response))
        cit = extract_citations(raw_text, [c.chunk_id for c in ret.chunks])
        usage = _extract_token_usage(response)
        cost = estimate_cost_usd(
            self.model_name, usage["prompt_tokens"], usage["completion_tokens"]
        )
        result = GenerationResult(
            exam_questions=state["exam_questions"],
            retrieval_mode=state["mode"],
            predicted_difficulty=state["predicted_difficulty"],
            retrieved_chunks=[asdict(c) for c in ret.chunks],
            raw_analysis=raw_text,
            summary=extract_section(raw_text, "SUMMARY"),
            gaps=extract_section(raw_text, "GAPS"),
            advice=extract_section(raw_text, "ADVICE"),
            refs=extract_section(raw_text, "REFS"),
            disclaimer=extract_section(raw_text, "DISCLAIMER"),
            cited_chunk_ids=cit["cited"],
            valid_cited_chunk_ids=cit["valid"],
            invalid_cited_chunk_ids=cit["invalid"],
            citation_validity_pct=cit["validity_pct"],
            prompt_tokens=usage["prompt_tokens"],
            completion_tokens=usage["completion_tokens"],
            estimated_cost_usd=cost,
            cost_per_100_queries_usd=round(cost * 100.0, 4),
            retrieval_ms=ret.retrieval_ms,
            rerank_ms=ret.rerank_ms,
            llm_ms=round(state["llm_ms"], 2),
            total_ms=0.0,  # filled in by analyze_questions
        )
        return {"result": result}

    def analyze_questions(
        self,
        exam_questions: List[str],
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int = DEFAULT_TOP_K,
        on_step: Optional[Callable[[str], None]] = None,
    ) -> GenerationResult:
        """Run the 3-node LangGraph agent: rag_retriever -> llm_analyser -> output_formatter.

        ``on_step`` is called with each node name as it finishes (used by the Streamlit
        progress tracker).
        """
        t_start = time.perf_counter()
        graph = build_agent_graph(self)
        initial: AssessmentState = {"exam_questions": exam_questions, "mode": mode, "top_k": top_k}
        final: Dict[str, Any] = dict(initial)
        for event in graph.stream(initial, stream_mode="updates"):
            for node_name, update in event.items():
                final.update(update or {})
                if on_step is not None:
                    on_step(node_name)
        result: GenerationResult = final["result"]
        result.total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        return result

    def answer_eval_question(
        self,
        question: str,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int = DEFAULT_TOP_K,
    ) -> Dict[str, Any]:
        t_start = time.perf_counter()
        ret = self.retriever.retrieve(question, mode=mode, top_k=top_k)
        prompt = build_qa_prompt(question, ret.chunks)

        t_llm = time.perf_counter()
        response = self.llm.invoke(prompt)
        llm_ms = (time.perf_counter() - t_llm) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0

        answer = str(getattr(response, "content", response)).strip()
        retrieved_ids = [c.chunk_id for c in ret.chunks]
        cit = extract_citations(answer, retrieved_ids)
        usage = _extract_token_usage(response)
        cost = estimate_cost_usd(
            self.model_name, usage["prompt_tokens"], usage["completion_tokens"]
        )

        return {
            "question": question,
            "answer": answer,
            "retrieved_chunks": [asdict(c) for c in ret.chunks],
            "cited_chunk_ids": cit["cited"],
            "valid_cited_chunk_ids": cit["valid"],
            "invalid_cited_chunk_ids": cit["invalid"],
            "citation_validity_pct": cit["validity_pct"],
            "prompt_tokens": usage["prompt_tokens"],
            "completion_tokens": usage["completion_tokens"],
            "estimated_cost_usd": cost,
            "retrieval_ms": ret.retrieval_ms,
            "rerank_ms": ret.rerank_ms,
            "llm_ms": round(llm_ms, 2),
            "total_ms": round(total_ms, 2),
        }


def build_agent_graph(pipeline: AssessmentRAGPipeline):
    """Compile the Milestone 2 agent as a 3-node LangGraph state machine."""
    builder = StateGraph(AssessmentState)
    builder.add_node("rag_retriever", pipeline._node_retrieve)
    builder.add_node("llm_analyser", pipeline._node_analyse)
    builder.add_node("output_formatter", pipeline._node_format)
    builder.set_entry_point("rag_retriever")
    builder.add_edge("rag_retriever", "llm_analyser")
    builder.add_edge("llm_analyser", "output_formatter")
    builder.add_edge("output_formatter", END)
    return builder.compile()
