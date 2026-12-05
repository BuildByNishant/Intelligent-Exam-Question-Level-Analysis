"""Unit tests for citation extraction, judge JSON parsing, and human-judge agreement metrics."""

import pytest

from eval.judge_agreement import cohens_kappa, compute_agreement_from_rows, confusion_counts
from src.generator import extract_citations, extract_section
from src.judge import parse_judge_json


def test_extract_citations_valid_and_invalid():
    text = (
        "Use observable action verbs [assess_p09_c00] such as Analyze [bloom_p01_c03]. "
        "Avoid hallucinated refs [fake_p99_c00]. Repeated [assess_p09_c00]."
    )
    res = extract_citations(text, retrieved_ids=["assess_p09_c00", "bloom_p01_c03"])
    assert res["cited"] == ["assess_p09_c00", "bloom_p01_c03", "fake_p99_c00"]
    assert res["valid"] == ["assess_p09_c00", "bloom_p01_c03"]
    assert res["invalid"] == ["fake_p99_c00"]
    assert res["validity_pct"] == 66.67


def test_extract_section():
    sample = (
        "SUMMARY: Good alignment [assess_p02_c04].\n\n"
        "GAPS: Missing Creating level [bloom_p01_c02].\n\n"
        "ADVICE: Add design question.\n\n"
        "REFS: [assess_p02_c04], [bloom_p01_c02]\n\n"
        "DISCLAIMER: Human review required."
    )
    assert extract_section(sample, "SUMMARY") == "Good alignment [assess_p02_c04]."
    assert extract_section(sample, "REFS") == "[assess_p02_c04], [bloom_p01_c02]"
    assert extract_section(sample, "DISCLAIMER") == "Human review required."


def test_parse_judge_json_with_fences():
    raw = """Here is my audit:
```json
{
  "faithful": false,
  "faithfulness_score": 0.5,
  "supported_claims": ["Claim A"],
  "unsupported_claims": ["Claim B"],
  "rationale": "Claim B is not in context."
}
```"""
    j = parse_judge_json(raw)
    assert j.faithful is False
    assert j.faithfulness_score == 0.5
    assert j.supported_claims == ["Claim A"]
    assert j.unsupported_claims == ["Claim B"]


def test_cohens_kappa_and_agreement_rows():
    assert cohens_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0
    cm = confusion_counts([1, 1, 0, 0], [1, 0, 0, 1])
    assert cm == {"tp": 1, "tn": 1, "fp": 1, "fn": 1}

    rows = [
        {"id": "q1", "judge_faithful": "1", "human_faithful": "1", "human_correctness": "2"},
        {"id": "q2", "judge_faithful": "1", "human_faithful": "1", "human_correctness": "2"},
        {"id": "q3", "judge_faithful": "0", "human_faithful": "0", "human_correctness": "1"},
        {"id": "q4", "judge_faithful": "1", "human_faithful": "0", "human_correctness": "0"},
    ]
    report = compute_agreement_from_rows(rows)
    assert report["num_graded"] == 4
    assert report["raw_agreement_pct"] == 75.0
    assert report["mean_hand_graded_correctness_pct"] == 62.5


def test_compute_agreement_rejects_blank_human_grades():
    rows = [{"id": "q1", "judge_faithful": "1", "human_faithful": "", "human_correctness": "2"}]
    with pytest.raises(ValueError, match="manual grading"):
        compute_agreement_from_rows(rows)


def test_analyze_questions_runs_through_langgraph_nodes():
    """The M2 agent must execute as a 3-node LangGraph state machine."""
    from src.generator import AGENT_NODES, AssessmentRAGPipeline, build_agent_graph

    class _Resp:
        content = "SUMMARY: ok [assess_p09_c02].\nGAPS: g\nADVICE: a\nREFS: [assess_p09_c02]\nDISCLAIMER: d"
        usage_metadata = {"input_tokens": 10, "output_tokens": 5}

    class _LLM:
        def invoke(self, prompt):
            return _Resp()

    assert AGENT_NODES == ["rag_retriever", "llm_analyser", "output_formatter"]
    pipeline = AssessmentRAGPipeline(llm=_LLM())
    graph = build_agent_graph(pipeline)
    assert set(AGENT_NODES).issubset(set(graph.get_graph().nodes))

    visited = []
    res = pipeline.analyze_questions(["Define recursion."], mode="bm25", on_step=visited.append)
    assert visited == AGENT_NODES
    assert res.summary.startswith("ok")
    assert res.prompt_tokens == 10
