"""FastAPI endpoint tests using TestClient (with mocked LLM so CI needs no API key)."""

from fastapi.testclient import TestClient

from api.main import app, get_pipeline_dep
from src.generator import AssessmentRAGPipeline


class _FakeResponse:
    def __init__(self, content: str):
        self.content = content
        self.usage_metadata = {"input_tokens": 250, "output_tokens": 120}


class _FakeLLM:
    def invoke(self, prompt: str):
        return _FakeResponse(
            "SUMMARY: Balanced recall and analysis [assess_p09_c02].\n\n"
            "GAPS: Needs Creating-level prompt [bloom_p01_c02].\n\n"
            "ADVICE: Replace 'understand' with 'analyze' [assess_p10_c00].\n\n"
            "REFS: [assess_p09_c02], [bloom_p01_c02], [assess_p10_c00]\n\n"
            "DISCLAIMER: Use alongside instructor judgment."
        )


def test_health_and_predict_and_metrics():
    client = TestClient(app)

    h = client.get("/health")
    assert h.status_code == 200
    body = h.json()
    assert body["status"] == "ok"
    assert body["chunks_indexed"] >= 80
    assert body["m1_model_loaded"] is True

    p = client.post("/predict", json={"question": "Compare and contrast quicksort and mergesort time complexity."})
    assert p.status_code == 200
    pred = p.json()
    assert pred["difficulty"] in {"Easy", "Medium", "Hard"}
    assert 0 <= pred["confidence_pct"] <= 100

    m = client.get("/metrics")
    assert m.status_code == 200
    assert "retrieval_comparison" in m.json()


def test_analyze_with_mocked_llm():
    def _override_pipeline():
        return AssessmentRAGPipeline(llm=_FakeLLM())

    app.dependency_overrides[get_pipeline_dep] = _override_pipeline
    try:
        client = TestClient(app)
        resp = client.post(
            "/analyze",
            json={
                "questions": ["Define Newton's second law.", "Design an experiment to measure friction."],
                "mode": "hybrid",
                "top_k": 5,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["retrieval_mode"] == "hybrid"
        assert len(data["retrieved_chunks"]) == 5
        assert "SUMMARY" not in data["summary"]
        assert data["prompt_tokens"] == 250
        assert data["completion_tokens"] == 120
        assert data["cost_per_100_queries_usd"] >= 0.0
    finally:
        app.dependency_overrides.clear()
