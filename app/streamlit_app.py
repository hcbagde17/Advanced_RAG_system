"""
streamlit_app.py – RAG System UI built with Streamlit.

Run with:
    streamlit run app/streamlit_app.py

Features:
  - Text input for user queries
  - Sidebar controls: alpha slider + rerank toggle
  - Displays final answer prominently
  - Expandable section per retrieved chunk (text, source, page, section)
"""

import sys
from pathlib import Path

# Ensure the project root is importable
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Federated Learning RAG System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* Global font & background */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* Header gradient */
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        text-align: center;
    }
    .main-header h1 { color: #e94560; font-size: 2rem; margin: 0; }
    .main-header p  { color: #a8b2d8; margin: 0.5rem 0 0; }

    /* Answer card */
    .answer-card {
        background: linear-gradient(135deg, #0f3460 0%, #16213e 100%);
        border: 1px solid #e94560;
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
    }
    .answer-card h3 { color: #e94560; margin-top: 0; }
    .answer-card p  { color: #e0e0e0; line-height: 1.7; }

    /* Chunk cards */
    .chunk-card {
        background: #1a1a2e;
        border: 1px solid #0f3460;
        border-left: 4px solid #e94560;
        border-radius: 8px;
        padding: 1rem;
        margin-bottom: 0.75rem;
    }
    .chunk-meta { color: #a8b2d8; font-size: 0.85rem; margin-bottom: 0.5rem; }
    .chunk-text { color: #d0d0d0; font-size: 0.9rem; line-height: 1.6; }

    /* Metric badges */
    .badge {
        display: inline-block;
        background: #0f3460;
        color: #e94560;
        border: 1px solid #e94560;
        padding: 0.2rem 0.6rem;
        border-radius: 20px;
        font-size: 0.8rem;
        margin-right: 0.4rem;
    }

    /* Sidebar */
    [data-testid="stSidebar"] { background: #0d0d1a; }
    [data-testid="stSidebar"] * { color: #a8b2d8; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="main-header">
        <h1>🔍 Federated Learning RAG System</h1>
        <p>Ask questions about communication-efficient federated learning research</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Sidebar controls ───────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Retrieval Settings")
    st.markdown("---")

    alpha = st.slider(
        "Hybrid Alpha (α)",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.1,
        help="0 = pure BM25 (sparse), 1 = pure dense (embedding similarity)",
    )
    st.caption(f"Dense weight: **{alpha:.1f}** | Sparse weight: **{1-alpha:.1f}**")

    st.markdown("---")
    use_rerank = st.toggle("Enable Cross-Encoder Reranking", value=True)
    st.caption(
        "Reranking uses a cross-encoder to re-score top-25 candidates → top-5."
        if use_rerank
        else "Reranking disabled — returning raw top-5 from hybrid retrieval."
    )

    st.markdown("---")
    top_k_retrieve = st.slider("Candidates (top-k before rerank)", 5, 50, 25, 5)
    top_k_rerank = st.slider("Final chunks (top-k after rerank)", 1, 10, 5, 1)

    st.markdown("---")
    st.markdown("### 📄 Corpus")
    st.markdown(
        "- 5551 Communication Efficient F.pdf\n"
        "- FedCode.pdf\n"
        "- FedZip.pdf\n"
        "- Fedsparse.pdf\n"
        "- Reducing Communication Overhead in FL.pdf"
    )

# ── Query input ────────────────────────────────────────────────────────────────
col1, col2 = st.columns([4, 1])
with col1:
    question = st.text_input(
        "Your question",
        placeholder="e.g. How does FedZip compress gradient updates?",
        label_visibility="collapsed",
        key="query_input",
    )
with col2:
    search_clicked = st.button("🔍 Search", use_container_width=True, type="primary")

# ── Pipeline call ──────────────────────────────────────────────────────────────
if search_clicked and question.strip():
    with st.spinner("Retrieving, reranking, and generating answer …"):
        try:
            import src.rag.pipeline as pipeline

            result = pipeline.answer_question(
                question=question,
                alpha=alpha,
                top_k_retrieve=top_k_retrieve,
                top_k_rerank=top_k_rerank,
                use_rerank=use_rerank,
            )
        except RuntimeError as e:
            st.error(f"⚠️ {e}")
            st.info(
                "The index hasn't been built yet. "
                "Run `python scripts/build_index.py` first, then restart the app."
            )
            st.stop()
        except Exception as e:
            st.error(f"An unexpected error occurred: {e}")
            st.stop()

    # ── Answer ─────────────────────────────────────────────────────────────────
    st.markdown(
        f"""
        <div class="answer-card">
            <h3>💡 Answer</h3>
            <p>{result['answer'].replace(chr(10), '<br>')}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Settings used ──────────────────────────────────────────────────────────
    st.markdown(
        f'<span class="badge">α = {alpha}</span>'
        f'<span class="badge">Rerank: {"ON" if use_rerank else "OFF"}</span>'
        f'<span class="badge">Chunks: {len(result["retrieved_chunks"])}</span>',
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)

    # ── Retrieved chunks ────────────────────────────────────────────────────────
    st.markdown("### 📚 Retrieved Context Chunks")
    for i, doc in enumerate(result["retrieved_chunks"], 1):
        meta = doc.metadata
        with st.expander(
            f"Chunk {i} — {meta.get('source', 'unknown')}  |  "
            f"Page {meta.get('page', '?')}  |  "
            f"Section: {meta.get('section', 'General')}",
            expanded=(i == 1),
        ):
            st.markdown(
                f"""
                <div class="chunk-meta">
                    📄 <b>{meta.get('source', 'unknown')}</b> &nbsp;|&nbsp;
                    Page <b>{meta.get('page', '?')}</b> &nbsp;|&nbsp;
                    Section: <b>{meta.get('section', 'General')}</b> &nbsp;|&nbsp;
                    Year: <b>{meta.get('year', '?')}</b>
                </div>
                <div class="chunk-text">{doc.page_content}</div>
                """,
                unsafe_allow_html=True,
            )

    # ── Sources list ────────────────────────────────────────────────────────────
    st.markdown("### 🗂️ Sources")
    unique_sources = {s["source"] for s in result["sources"]}
    for src in sorted(unique_sources):
        pages = sorted(
            {s["page"] for s in result["sources"] if s["source"] == src}
        )
        st.markdown(f"- **{src}** — pages {', '.join(str(p) for p in pages)}")

elif search_clicked and not question.strip():
    st.warning("Please enter a question before searching.")

# ── Empty state ────────────────────────────────────────────────────────────────
else:
    st.markdown(
        """
        <div style="text-align:center; padding: 3rem; color: #a8b2d8;">
            <h2 style="color:#e94560;">Ask a Research Question</h2>
            <p>Type your question above and click <b>Search</b> to query the
            federated learning research corpus.</p>
            <p style="font-size:0.85rem;">
            Powered by Pinecone · BM25 Hybrid Search · Cross-Encoder Reranking · Gemini
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
