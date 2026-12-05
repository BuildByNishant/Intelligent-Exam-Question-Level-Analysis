"""
app.py
=======
GenAI Capstone — Unified Streamlit UI
Tab 1: Milestone 1 — ML Question Difficulty Predictor
Tab 2: Milestone 2 — Agentic Assessment Design Assistant
"""

# ── NumPy 2.0 Monkey-Patch (MUST be first) ──
import numpy as np
if not hasattr(np, 'float_'):
    np.float_ = np.float64
if not hasattr(np, 'int_'):
    np.int_ = np.int64

import os
import streamlit as st
import pandas as pd
from dotenv import load_dotenv

from src.ml_predictor import get_predictor
from src.generator import AssessmentRAGPipeline
from src.retriever import get_retriever

# ── Artifacts Path ──
load_dotenv()

# ─────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Intelligent Exam Question Analyser",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

#── Custom CSS (teammate's dark academic UI) ──
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700;800&family=IBM+Plex+Sans:wght@300;400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');

  html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }

  :root {
    --bg-deep:    #0d1117;
    --bg-card:    #161b22;
    --bg-hover:   #1c2130;
    --accent-gold:#d4a853;
    --accent-teal:#3bbfad;
    --accent-rose:#e05c7a;
    --accent-blue:#4d9de0;
    --text-main:  #e6edf3;
    --text-muted: #8b949e;
    --border:     #30363d;
  }

  .stApp { background-color: var(--bg-deep); }

  .app-header {
    background: linear-gradient(135deg, #0d1117 0%, #1a1f2e 50%, #0d1117 100%);
    border-bottom: 2px solid var(--accent-gold);
    padding: 2rem 2.5rem 1.5rem;
    margin: -1rem -1rem 2rem -1rem;
    position: relative;
    overflow: hidden;
  }
  .app-header::before {
    content: '';
    position: absolute;
    top: -50%;
    right: -10%;
    width: 400px;
    height: 400px;
    background: radial-gradient(circle, rgba(212,168,83,0.06) 0%, transparent 70%);
    pointer-events: none;
  }
  .app-header h1 {
    font-family: 'Playfair Display', serif;
    font-size: 2.4rem;
    font-weight: 800;
    color: var(--accent-gold);
    margin: 0 0 0.3rem 0;
    letter-spacing: -0.5px;
  }
  .app-header p { color: var(--text-muted); font-size: 0.95rem; font-weight: 300; margin: 0; }

  .badge {
    display: inline-block;
    background: rgba(212,168,83,0.12);
    border: 1px solid var(--accent-gold);
    color: var(--accent-gold);
    font-size: 0.72rem;
    font-family: 'IBM Plex Mono', monospace;
    padding: 2px 8px;
    border-radius: 3px;
    margin-right: 6px;
    letter-spacing: 0.5px;
  }

  .result-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1.2rem;
    position: relative;
    transition: border-color 0.2s;
  }
  .result-card:hover { border-color: #40464f; }

  .card-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.75rem;
    font-weight: 500;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 0.8rem;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .card-label.gold  { color: var(--accent-gold); }
  .card-label.teal  { color: var(--accent-teal); }
  .card-label.rose  { color: var(--accent-rose); }
  .card-label.blue  { color: var(--accent-blue); }
  .card-label.muted { color: var(--text-muted);  }

  .metric-tile {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 1rem;
    text-align: center;
  }
  .metric-value {
    font-family: 'Playfair Display', serif;
    font-size: 2.2rem;
    font-weight: 700;
    color: var(--accent-gold);
    line-height: 1;
    margin-bottom: 0.3rem;
  }
  .metric-label {
    font-size: 0.75rem;
    color: var(--text-muted);
    font-family: 'IBM Plex Mono', monospace;
    text-transform: uppercase;
    letter-spacing: 1px;
  }

  .disclaimer-box {
    background: rgba(77,157,224,0.06);
    border: 1px solid rgba(77,157,224,0.25);
    border-radius: 6px;
    padding: 1rem 1.2rem;
    margin-bottom: 1.2rem;
    font-size: 0.88rem;
    color: #8b949e;
    line-height: 1.7;
  }

  .step-item {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 6px 0;
    font-size: 0.82rem;
    color: var(--text-muted);
  }
  .step-done   { color: var(--accent-teal); }
  .step-active { color: var(--accent-gold); }

  section[data-testid="stSidebar"] {
    background: var(--bg-card);
    border-right: 1px solid var(--border);
  }

  .stTextArea textarea {
    background: #0d1117 !important;
    border: 1px solid var(--border) !important;
    color: var(--text-main) !important;
    font-family: 'IBM Plex Sans', sans-serif !important;
    font-size: 0.9rem !important;
  }
  .stTextArea textarea:focus {
    border-color: var(--accent-gold) !important;
    box-shadow: 0 0 0 1px rgba(212,168,83,0.3) !important;
  }
  .stButton button, .stDownloadButton button {
    background: var(--accent-gold) !important;
    color: #0d1117 !important;
    font-weight: 700 !important;
    font-family: 'IBM Plex Sans', sans-serif !important;
    border: none !important;
    border-radius: 5px !important;
    padding: 0.55rem 1.5rem !important;
    font-size: 0.9rem !important;
    transition: all 0.2s !important;
  }
  .stButton button:hover, .stDownloadButton button:hover {
    background: #e0b96a !important;
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(212,168,83,0.3) !important;
  }
  button[data-baseweb="tab"] {
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.8rem !important;
  }
  ::-webkit-scrollbar { width: 6px; }
  ::-webkit-scrollbar-track { background: var(--bg-deep); }
  ::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
</style>
""", unsafe_allow_html=True)

# ── Header ──
st.markdown("""
<div class="app-header">
  <div>
    <span class="badge">MILESTONE 1 + 2</span>
    <span class="badge">LANGGRAPH</span>
    <span class="badge">RAG · CHROMADB</span>
    <span class="badge">GROQ · LLAMA3</span>
  </div>
  <h1>🎓 Intelligent Exam Question Analyser</h1>
  <p>ML-based difficulty prediction (M1) · Agentic AI assessment design assistant (M2)</p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ──
with st.sidebar:
    st.markdown("""
    <div style="font-family:'IBM Plex Mono',monospace; color:#d4a853; font-size:0.75rem;
    letter-spacing:2px; text-transform:uppercase; margin-bottom:1rem;">
      ⚙ System Info
    </div>""", unsafe_allow_html=True)

    st.markdown("""
    <div style="font-family:'IBM Plex Mono',monospace; color:#8b949e; font-size:0.75rem; line-height:2;">
      <b style="color:#d4a853;">M1 Model:</b> XGBoost / RF / LR<br>
      <b style="color:#d4a853;">M2 LLM:</b> llama-3.3-70b (Groq)<br>
      <b style="color:#d4a853;">RAG:</b> ChromaDB + MiniLM<br>
      <b style="color:#d4a853;">Workflow:</b> LangGraph<br>
      <b style="color:#d4a853;">Features:</b> TF-IDF + Word/Char Count
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("""
    <div style="font-family:'IBM Plex Mono',monospace; color:#d4a853; font-size:0.75rem;
    letter-spacing:2px; text-transform:uppercase; margin-bottom:0.8rem;">
      ● M2 Agent Pipeline
    </div>""", unsafe_allow_html=True)

    PIPELINE_STEPS = [
        ("rag_retriever",    "1. RAG Retrieval",    "ChromaDB pedagogy lookup"),
        ("llm_analyser",     "2. LLM Analysis",     "Groq llama3 reasoning"),
        ("output_formatter", "3. Format Output",    "Structured report assembly"),
    ]
    completed = st.session_state.get("steps_completed", [])
    for step_id, step_name, step_desc in PIPELINE_STEPS:
        icon = "✓" if step_id in completed else "○"
        css  = "step-done" if step_id in completed else ""
        st.markdown(f"""
        <div class="step-item {css}">
          <span style="font-family:'IBM Plex Mono',monospace;font-weight:600;">{icon}</span>
          <div>
            <div style="font-weight:500;">{step_name}</div>
            <div style="font-size:0.72rem;opacity:0.7;">{step_desc}</div>
          </div>
        </div>""", unsafe_allow_html=True)

# ── Tabs ──
tab1, tab2 = st.tabs([
    "📊 Milestone 1 — ML Difficulty Predictor",
    "🤖 Milestone 2 — Agentic Assessment Designer"
])


# ═════════════════════════════════════════════
# MILESTONE 1 — ML Predictor
# ═════════════════════════════════════════════
with tab1:
    st.markdown("""
    <div class="result-card">
      <div class="card-label gold">● ML-Based Question Difficulty Predictor</div>
      <span style="color:#8b949e; font-size:0.88rem;">
        Uses classical ML (TF-IDF + Word Count + Char Length) trained on your exam dataset
        to predict question difficulty as Easy / Medium / Hard.
      </span>
    </div>""", unsafe_allow_html=True)

    @st.cache_resource
    def load_ml_predictor():
        try:
            return get_predictor()
        except FileNotFoundError as e:
            st.error(f"Model artifact not found: {e}. Make sure .pkl files are in the artifacts/ folder.")
            return None

    ml_predictor = load_ml_predictor()

    st.markdown("### Enter Your Question")
    question_text = st.text_area(
        "Question Text",
        height=150,
        placeholder="Enter exam question here...",
        label_visibility="collapsed",
    )

    if st.button("🔍 Predict Difficulty", use_container_width=False):
        if not question_text.strip():
            st.warning("Please enter a question.")
        elif ml_predictor is None:
            st.error("ML model not loaded.")
        else:
            try:
                pred_res   = ml_predictor.predict(question_text)
                difficulty = pred_res.difficulty
                confidence = pred_res.confidence_pct
                word_count = pred_res.word_count

                # ── Metrics ──
                m1, m2, m3 = st.columns(3)
                color_map = {"Easy": "#3bbfad", "Medium": "#d4a853", "Hard": "#e05c7a"}
                color = color_map.get(difficulty, "#8b949e")
                with m1:
                    st.markdown(f"""<div class="metric-tile">
                    <div class="metric-value" style="color:{color};">{difficulty}</div>
                    <div class="metric-label">Predicted Difficulty</div></div>""",
                    unsafe_allow_html=True)
                with m2:
                    st.markdown(f"""<div class="metric-tile">
                    <div class="metric-value">{confidence}<span style="font-size:1rem;color:#8b949e;">%</span></div>
                    <div class="metric-label">Confidence</div></div>""",
                    unsafe_allow_html=True)
                with m3:
                    st.markdown(f"""<div class="metric-tile">
                    <div class="metric-value">{word_count}</div>
                    <div class="metric-label">Word Count</div></div>""",
                    unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)

                # ── Probability bar ──
                st.markdown("""<div class="result-card">
                <div class="card-label gold">● Probability Distribution</div>""",
                unsafe_allow_html=True)

                prob_df = pd.DataFrame({
                    "Difficulty": list(pred_res.probabilities.keys()),
                    "Probability (%)": list(pred_res.probabilities.values()),
                })
                st.bar_chart(prob_df.set_index("Difficulty"))
                st.markdown("</div>", unsafe_allow_html=True)

            except Exception as e:
                st.error(f"Prediction error: {e}")


# ═════════════════════════════════════════════
# MILESTONE 2 — Agentic Assessment Designer
# ═════════════════════════════════════════════
with tab2:
    st.markdown("""
    <div class="result-card">
      <div class="card-label teal">● Agentic Assessment Design Assistant</div>
      <span style="color:#8b949e; font-size:0.88rem;">
        Uses LangGraph + RAG (ChromaDB) + Groq LLM to autonomously reason about
        assessment quality and generate structured improvement recommendations.
      </span>
    </div>""", unsafe_allow_html=True)

    st.markdown("""
    <div class="disclaimer-box" style="margin-bottom:1.2rem;">
      ✅ &nbsp;Analyse exam question quality &amp; Bloom's taxonomy coverage &nbsp;·&nbsp;
      ✅ &nbsp;Identify learning gaps &nbsp;·&nbsp;
      ✅ &nbsp;Suggest pedagogically-grounded improvements &nbsp;·&nbsp;
      ❌ &nbsp;Not for dataset queries or pass rate lookups (use Tab 1)
    </div>""", unsafe_allow_html=True)

    @st.cache_resource
    def load_rag_pipeline():
        try:
            retriever = get_retriever()
            return AssessmentRAGPipeline(retriever=retriever, predictor=ml_predictor)
        except Exception as e:
            st.error(f"Agent load error: {e}")
            return None

    rag_pipeline = load_rag_pipeline()
    retrieval_mode = st.selectbox(
        "Retrieval Strategy:",
        ["hybrid_rerank", "hybrid", "dense", "bm25"],
        index=0,
        help="Hybrid RRF + Cross-Encoder Rerank is the evaluated v2.0 default (93.6% hit-rate@5).",
    )

    # ── Input Section ──
    st.markdown("### 📝 Input Exam Questions")
    input_method = st.radio(
        "Choose input method:",
        ["Type manually", "Load from dataset CSV"],
        horizontal=True
    )

    exam_questions = []

    if input_method == "Type manually":
        raw_input = st.text_area(
            "Enter questions (one per line):",
            height=180,
            placeholder="What is Newton's second law?\nExplain the process of photosynthesis.\nDesign an experiment to test...",
            label_visibility="collapsed",
        )
        if raw_input.strip():
            exam_questions = [q.strip() for q in raw_input.strip().split("\n") if q.strip()]
            st.markdown(f"""
            <div style="font-family:'IBM Plex Mono',monospace; font-size:0.78rem; color:#3bbfad; margin-top:0.4rem;">
              ✓ {len(exam_questions)} question(s) detected
            </div>""", unsafe_allow_html=True)
    else:
        csv_path = st.text_input("CSV file path:", value="Dataset/raw_exam_data.csv")
        n_sample = st.slider("Number of questions to sample:", 3, 20, 5)
        if st.button("📂 Load from CSV"):
            try:
                df             = pd.read_csv(csv_path)
                exam_questions = df["Question_Text"].dropna().sample(n_sample, random_state=42).tolist()
                st.session_state["loaded_questions"] = exam_questions
                st.success(f"✅ {len(exam_questions)} questions loaded.")
            except Exception as e:
                st.error(f"CSV load error: {e}")

        if "loaded_questions" in st.session_state:
            exam_questions = st.session_state["loaded_questions"]
            st.markdown("""<div class="result-card">
            <div class="card-label teal">● Loaded Questions</div>""", unsafe_allow_html=True)
            for i, q in enumerate(exam_questions, 1):
                st.markdown(f"**{i}.** {q[:120]}...")
            st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("---")
    if st.button("▶️ Run Assessment Agent", use_container_width=False):
        if not exam_questions:
            st.warning("Please enter or load questions first.")
        elif rag_pipeline is None:
            st.error("Agent not loaded. Check your API key and ChromaDB.")
        else:
            with st.spinner("🤖 Running hybrid retrieval, reranking & grounded analysis..."):
                try:
                    st.session_state["steps_completed"] = []
                    gen_result = rag_pipeline.analyze_questions(
                        exam_questions,
                        mode=retrieval_mode,
                        top_k=5,
                        on_step=st.session_state["steps_completed"].append,
                    )
                    result = gen_result.to_dict()

                    st.caption(
                        f"Mode: `{result['retrieval_mode']}` · "
                        f"Citation Validity: `{result['citation_validity_pct']}%` "
                        f"({len(result['valid_cited_chunk_ids'])}/{len(result['cited_chunk_ids'])}) · "
                        f"Latency: `{result['total_ms']} ms` "
                        f"(retrieval {result['retrieval_ms']} ms, rerank {result['rerank_ms']} ms, LLM {result['llm_ms']} ms)"
                    )

                    # ── Report Tabs ──
                    st.markdown("""
                    <div style="font-family:'Playfair Display',serif; font-size:1.4rem;
                    color:#d4a853; margin:1.5rem 0 1rem 0;">
                      📋 Assessment Analysis Report
                    </div>""", unsafe_allow_html=True)

                    r_tab1, r_tab2, r_tab3, r_tab4, r_tab5 = st.tabs([
                        "📊 Summary", "⚠️ Gaps", "💡 Advice", "📚 References", "⚖️ Disclaimer"
                    ])

                    with r_tab1:
                        st.markdown(f"""
<div class="result-card">
  <div class="card-label gold">● Assessment Quality Summary</div>
  <div style="margin-top: 1rem; color: var(--text-main); font-size: 1.05rem; line-height: 1.6;">

{result['summary']}

  </div>
</div>
                        """, unsafe_allow_html=True)

                    with r_tab2:
                        st.markdown(f"""
<div class="result-card">
  <div class="card-label rose">● Identified Learning Gaps</div>
  <div style="margin-top: 1rem; color: var(--text-main); font-size: 1.05rem; line-height: 1.6;">

{result['gaps']}

  </div>
</div>
                        """, unsafe_allow_html=True)

                    with r_tab3:
                        st.markdown(f"""
<div class="result-card">
  <div class="card-label teal">● Improvement Recommendations</div>
  <div style="margin-top: 1rem; color: var(--text-main); font-size: 1.05rem; line-height: 1.6;">

{result['advice']}

  </div>
</div>
                        """, unsafe_allow_html=True)

                    with r_tab4:
                        st.markdown(f"""
<div class="result-card">
  <div class="card-label blue">● Pedagogical References</div>
  <div style="margin-top: 1rem; color: var(--text-main); font-size: 1.05rem; line-height: 1.6;">

{result['refs']}

  </div>
</div>
                        """, unsafe_allow_html=True)

                    with r_tab5:
                        st.markdown(f"""
                        <div class="disclaimer-box">
                          {result["disclaimer"].replace(chr(10), "<br>")}
                        </div>""", unsafe_allow_html=True)

                    # ── Download ──
                    report_text = f"""
INTELLIGENT ASSESSMENT ANALYSIS REPORT
=======================================

SUMMARY:
{result["summary"]}

GAPS:
{result["gaps"]}

ADVICE:
{result["advice"]}

REFS:
{result["refs"]}

DISCLAIMER:
{result["disclaimer"]}
"""
                    st.download_button(
                        label="⬇️ Download Report (.txt)",
                        data=report_text,
                        file_name="assessment_report.txt",
                        mime="text/plain",
                    )

                except Exception as e:
                    st.error(f"Agent error: {e}")

# ── Footer ──
st.markdown("---")
st.markdown(
    """<div style="text-align:center; font-family:'IBM Plex Mono',monospace;
    font-size:0.75rem; color:#8b949e; padding:1rem 0;">
    GenAI Capstone Project &nbsp;·&nbsp; Milestone 1 + Milestone 2 &nbsp;·&nbsp;
    Built with LangGraph · Groq · ChromaDB · Streamlit
    </div>""",
    unsafe_allow_html=True
)