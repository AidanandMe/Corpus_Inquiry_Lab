"""Corpus Inquiry Lab - Dark Aesthetic Epistemic Workbench for Humanities Scholarship.

Matches the exact dark midnight blue theme, layout, and visual identity from the user's mockup:
- Top Nav: Corpus Inquiry Lab | Texts, Questions, Evidence | About, Help, LT
- Hero: Corpus Inquiry Lab | Explore what a corpus supports — and what it cannot establish. | Reset experiment
- Corpus Bar: [Corpus Select] OR [Upload documents: PDF, DOCX, TXT] | 🟢 Corpus ready
- Inquiry Bar: [🔍 What would you like to investigate in this corpus?] [Run Inquiry →]
- Three Core Columns:
    1. THE ANSWER
    2. EVIDENCE
    3. WHAT THE CORPUS CANNOT ESTABLISH
- Footer: CORPUS INQUIRY LAB | A TOOL FOR CRITICAL ENGAGEMENT WITH TEXTS ... EXPLORE • QUESTION • REFLECT
"""

from __future__ import annotations

import html
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

# Ensure project root is on sys.path when executed via `streamlit run src/app.py`
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import streamlit as st

from src.config import (
    PREPARED_CORPORA_DIR,
    SESSION_UPLOADS_DIR,
    STORAGE_DIR,
    ensure_directories,
)
from src.ingest import (
    CorpusManifest,
    DocumentChunk,
    ingest_corpus_directory,
    list_prepared_corpora,
    purge_session_uploads,
    sanitize_id,
)
from src.lexical import DOCUMENTED_STOPWORDS
from src.retrieve import CoordinatedRetrievalResult, execute_dual_retrieval
from src.store import CorpusVectorStore
from src.synthesize import (
    DEFAULT_MODEL_NAME,
    EpistemicSynthesis,
    synthesize_epistemic_response,
)


def format_epistemic_html(text: str) -> str:
    """Safely escape text for HTML while preserving Markdown bold/italics and styling [Card X] citations.

    Ensures epigraphic angle brackets (e.g., <Augustus>) are never stripped as HTML tags.
    """
    escaped = html.escape(text)
    # Convert **bold** and *italic*
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped)
    escaped = re.sub(r"(?<!\*)\*([^\*\n]+?)\*(?!\*)", r"<i>\1</i>", escaped)
    # Highlight [Card X] citations
    escaped = re.sub(
        r"(\[Card\s+\d+\])",
        r'<span class="citation-badge">\1</span>',
        escaped,
        flags=re.IGNORECASE,
    )
    return escaped.replace("\n", "<br>")


def compact_html(raw_html: str) -> str:
    """Remove leading indentation and blank lines so CommonMark never treats HTML as a <pre><code> block."""
    return "\n".join(line.strip() for line in raw_html.splitlines() if line.strip())


def build_inquiry_report_markdown(
    retrieval_result: CoordinatedRetrievalResult,
    synthesis_result: EpistemicSynthesis,
    manifest: CorpusManifest | None = None,
) -> str:
    """Generate a structured, downloadable Markdown report of the full epistemic inquiry."""
    corpus_label = (
        f"{manifest.corpus_name} (`{retrieval_result.corpus_id}`)"
        if manifest
        else f"`{retrieval_result.corpus_id}`"
    )
    if manifest:
        readable_cnt = len(manifest.readable_documents)
        unreadable_docs = manifest.unreadable_documents
        if unreadable_docs:
            doc_info = (
                f"{len(manifest.documents)} document(s) provided — "
                f"{readable_cnt} readable ({manifest.total_chunks} chunk(s)), "
                f"{len(unreadable_docs)} unreadable (0 text extracted)"
            )
        else:
            doc_info = f"{len(manifest.documents)} document(s), {manifest.total_chunks} chunk(s)"
    else:
        unreadable_docs = []
        doc_info = f"{len(retrieval_result.semantic_results)} retrieved card(s)"

    audit = synthesis_result.citation_audit
    if audit.all_citations_valid:
        cited = ", ".join(f"[Card {c}]" for c in audit.cited_cards) if audit.cited_cards else "None cited"
        audit_line = f"Passed ({cited})"
    else:
        invalid = ", ".join(f"[Card {c}]" for c in audit.invalid_cards)
        audit_line = f"Warning — Unverified citations detected: {invalid}"

    lines: list[str] = [
        "# Corpus Inquiry Lab — Epistemic Inquiry Report",
        "",
        f"- **Inquiry Question:** {synthesis_result.query}",
        f"- **Active Corpus:** {corpus_label}",
        f"- **Corpus Scope:** {doc_info}",
        f"- **Synthesis Engine:** {synthesis_result.model_name}",
        f"- **Citation Audit:** {audit_line}",
        f"- **Generated At (UTC):** {synthesis_result.timestamp}",
        "",
        "---",
        "",
        "## 1. THE ANSWER",
        "",
        "### Directly Supported Findings",
        synthesis_result.direct_claims or "_No directly attributed claims recorded._",
        "",
        "### Derived Interpretation / Inferences",
        synthesis_result.inferred_connections or "_No derived inferences recorded._",
        "",
        "---",
        "",
        "## 2. WHAT THE CORPUS CANNOT ESTABLISH",
        "",
    ]

    if unreadable_docs:
        lines.append("### Unreadable / Unsearched Documents")
        lines.append(
            f"_{len(unreadable_docs)} of {len(manifest.documents)} document(s) yielded 0 extractable text "
            "and were NOT searched (e.g., scanned images without OCR or Print-to-PDF vector outlines):_"
        )
        for ud in unreadable_docs:
            lines.append(f"- **{ud['file_name']}** ({ud['pages']} page(s), 0 text extracted)")
        lines.append("")

    lines.extend([
        "### Source Tensions / Competing Accounts",
        synthesis_result.divergent_perspectives or "_No conflicting evidence was observed among the retrieved cards._",
        "",
        "### Evidentiary Boundaries & Unevidenced Aspects",
        synthesis_result.epistemic_limits or "_No additional epistemic limitations noted._",
        "",
    ])

    lex = retrieval_result.lexical_report
    misses = [t for t, r in lex.term_results.items() if not r.present_in_corpus]
    if misses:
        lines.append("### Deterministic Search Limitations (Lexical Misses)")
        for m in misses:
            lines.append(f"- **'{m}'**: {lex.term_results[m].epistemic_statement}")
        lines.append(f"\n> _{lex.methodological_notice}_")
        lines.append("")

    lines.extend([
        "---",
        "",
        "## 3. EVIDENCE",
        "",
        "### Retrieved Semantic Evidence Cards",
        "",
    ])

    if not retrieval_result.semantic_results:
        lines.append("_No semantic evidence cards were retrieved for this query._")
        lines.append("")
    else:
        for res in retrieval_result.semantic_results:
            c = res.chunk
            ocr_tag = " `[OCR-derived]`" if c.metadata.get("extraction_method") == "ocr_local" else ""
            lines.extend([
                f"#### [Card {res.rank}] {c.doc_title} (Page {c.page_number}){ocr_tag}",
                f"- **Chunk ID:** `{c.chunk_id}` | **Page Offset:** chars {c.char_start}–{c.char_end}",
                f"- **Cosine Proximity Metric:** `{res.similarity_score:.4f}` _(mathematical vector proximity, not confidence)_",
                "",
                f"> \"{c.text}\"",
                "",
            ])

    present_terms = [r for r in lex.term_results.values() if r.present_in_corpus]
    lines.append("### Deterministic Lexical Concordance (Exact Hits)")
    lines.append("")
    if not present_terms:
        lines.append("_No exact lexical matches found for the extracted query terms._")
    else:
        for tr in present_terms:
            lines.append(
                f"- **'{tr.term}'**: {tr.total_occurrences} occurrence(s) across {tr.documents_count} document(s)"
            )
            for match in tr.matches[:3]:
                lines.append(
                    f"  - _{match.doc_title} (p. {match.page_number})_: \"{match.snippet}\""
                )
    lines.append("")
    return "\n".join(lines)


# Set page config with dark theme preference
st.set_page_config(
    page_title="Corpus Inquiry Lab",
    page_icon="📖",
    layout="wide",
    initial_sidebar_state="collapsed",
)

ensure_directories()

# Initialize Session State
if "active_corpus_id" not in st.session_state:
    st.session_state.active_corpus_id = "sample_archaeological_survey"
if "last_selected_prepared_id" not in st.session_state:
    st.session_state.last_selected_prepared_id = "sample_archaeological_survey"
if "active_chunks" not in st.session_state:
    st.session_state.active_chunks = []
if "active_manifest" not in st.session_state:
    st.session_state.active_manifest = None
if "retrieval_result" not in st.session_state:
    st.session_state.retrieval_result = None
if "synthesis_result" not in st.session_state:
    st.session_state.synthesis_result = None
if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0
if "last_uploaded_hash" not in st.session_state:
    st.session_state.last_uploaded_hash = ""


def reset_workspace() -> None:
    """Purge temporary uploads, clear custom vector index, and reset session state to pristine baseline."""
    purge_session_uploads()
    try:
        CorpusVectorStore("session_custom_corpus").clear()
    except Exception:
        pass
    st.session_state.active_corpus_id = "sample_archaeological_survey"
    st.session_state.last_selected_prepared_id = "sample_archaeological_survey"
    st.session_state.active_chunks = []
    st.session_state.active_manifest = None
    st.session_state.retrieval_result = None
    st.session_state.synthesis_result = None
    st.session_state.uploader_key += 1
    st.session_state.last_uploaded_hash = ""
    st.rerun()


reset_experiment = reset_workspace

# Apply Dark Modern Academic Theme CSS
st.markdown(
    """
    <style>
    /* Dark Theme Core Background & Text */
    .stApp, [data-testid="stAppViewContainer"] {
        background-color: #070d1e !important;
        color: #e2e8f0 !important;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    }

    /* Make top Streamlit header bar blend into dark background */
    header[data-testid="stHeader"] {
        background-color: transparent !important;
    }
    .block-container {
        padding-top: 1.8rem !important;
    }
    
    /* Top Nav Bar */
    .nav-bar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.6rem 0.5rem 1.2rem 0.5rem;
        border-bottom: 1px solid rgba(255, 255, 255, 0.08);
        margin-bottom: 1.5rem;
    }
    .nav-left {
        display: flex;
        align-items: center;
        gap: 0.75rem;
    }
    .nav-logo-text {
        font-size: 1.15rem;
        font-weight: 700;
        color: #ffffff;
        letter-spacing: -0.01em;
    }
    .nav-divider {
        color: rgba(255, 255, 255, 0.2);
        font-weight: 300;
    }
    .nav-tagline {
        color: #94a3b8;
        font-size: 0.88rem;
    }
    .nav-right {
        display: flex;
        align-items: center;
        gap: 1.4rem;
        font-size: 0.9rem;
        color: #94a3b8;
    }
    .nav-avatar {
        width: 32px;
        height: 32px;
        border-radius: 50%;
        background-color: rgba(56, 189, 248, 0.15);
        color: #38bdf8;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 700;
        font-size: 0.8rem;
        border: 1px solid rgba(56, 189, 248, 0.3);
    }

    /* Hero Section */
    .hero-container {
        background: linear-gradient(135deg, rgba(15, 28, 63, 0.9) 0%, rgba(11, 19, 43, 0.9) 100%);
        border: 1px solid rgba(56, 189, 248, 0.15);
        border-radius: 12px;
        padding: 2rem 2.2rem;
        margin-bottom: 1.4rem;
        position: relative;
        overflow: hidden;
    }
    .hero-title {
        font-size: 2.6rem;
        font-weight: 800;
        color: #ffffff;
        margin: 0;
        letter-spacing: -0.03em;
    }
    .hero-subtitle {
        color: #38bdf8;
        font-size: 1.25rem;
        margin-top: 0.4rem;
        font-weight: 400;
    }
    .hero-taglines {
        color: #64748b;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        line-height: 1.5;
        text-align: right;
        margin-top: 0.6rem;
    }

    /* Secondary & Download Buttons */
    div[data-testid="stButton"] > button[kind="secondary"],
    div[data-testid="stDownloadButton"] > button {
        background-color: #1e293b !important;
        color: #e2e8f0 !important;
        border: 1px solid rgba(56, 189, 248, 0.3) !important;
        border-radius: 8px !important;
        font-size: 0.86rem !important;
        font-weight: 600 !important;
        padding: 0.45rem 0.9rem !important;
    }
    div[data-testid="stButton"] > button[kind="secondary"]:hover,
    div[data-testid="stDownloadButton"] > button:hover {
        background-color: #334155 !important;
        border-color: #38bdf8 !important;
        color: #ffffff !important;
    }

    /* Primary Button (Run Inquiry) */
    div[data-testid="stButton"] > button[kind="primary"] {
        background: linear-gradient(135deg, #0284c7 0%, #0369a1 100%) !important;
        color: #ffffff !important;
        font-weight: 700 !important;
        border: 1px solid rgba(56, 189, 248, 0.4) !important;
        border-radius: 8px !important;
        padding: 0.55rem 1.4rem !important;
        font-size: 0.96rem !important;
        box-shadow: 0 4px 14px rgba(2, 132, 199, 0.35) !important;
    }
    div[data-testid="stButton"] > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #0369a1 0%, #075985 100%) !important;
    }

    /* Bordered Container for Corpus Bar */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: rgba(15, 23, 42, 0.75) !important;
        border: 1px solid rgba(56, 189, 248, 0.18) !important;
        border-radius: 10px !important;
        padding: 0.8rem 1.2rem !important;
        margin-bottom: 1rem !important;
    }

    /* Green status ready pill */
    .status-ready {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        color: #34d399;
        font-weight: 600;
        font-size: 0.95rem;
    }
    .status-dot {
        width: 10px;
        height: 10px;
        background-color: #10b981;
        border-radius: 50%;
        box-shadow: 0 0 10px #10b981;
    }

    /* Three Columns Panel Styling */
    .column-panel {
        background-color: rgba(13, 22, 45, 0.85);
        border: 1px solid rgba(56, 189, 248, 0.14);
        border-radius: 10px;
        padding: 1.4rem 1.4rem;
        min-height: 480px;
        height: 100%;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    .column-header {
        font-size: 1.05rem;
        font-weight: 800;
        color: #ffffff;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        margin-bottom: 0.7rem;
    }
    .column-divider {
        height: 1px;
        background-color: rgba(255, 255, 255, 0.12);
        margin-bottom: 1.2rem;
    }

    /* Citation Badge */
    .citation-badge {
        background-color: rgba(56, 189, 248, 0.15);
        color: #38bdf8;
        border: 1px solid rgba(56, 189, 248, 0.35);
        border-radius: 4px;
        padding: 0.05rem 0.35rem;
        font-size: 0.82em;
        font-weight: 700;
    }

    /* Evidence Excerpt Cards */
    .evidence-block {
        background-color: rgba(18, 30, 60, 0.65);
        border: 1px solid rgba(56, 189, 248, 0.2);
        border-radius: 8px;
        padding: 0.9rem 1rem;
        margin-bottom: 1rem;
    }
    .evidence-meta {
        font-size: 0.82rem;
        font-weight: 700;
        color: #38bdf8;
        margin-bottom: 0.35rem;
    }
    .evidence-quote {
        color: #e2e8f0;
        font-size: 0.92rem;
        line-height: 1.5;
        font-style: italic;
    }

    /* Footer */
    .footer-bar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 2rem 0.5rem 1rem 0.5rem;
        border-top: 1px solid rgba(255, 255, 255, 0.06);
        color: #475569;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        margin-top: 2rem;
    }

    /* Streamlit Inputs, Selectboxes, and File Uploader for Dark Look */
    div[data-baseweb="input"],
    div[data-baseweb="base-input"] {
        background-color: #0f172a !important;
        border-color: rgba(56, 189, 248, 0.3) !important;
        color: #f8fafc !important;
        border-radius: 8px !important;
    }
    div[data-baseweb="input"] input {
        background-color: transparent !important;
        color: #f8fafc !important;
        caret-color: #38bdf8 !important;
    }
    div[data-baseweb="input"] input::placeholder {
        color: #64748b !important;
    }
    div[data-baseweb="select"] > div {
        background-color: #0f172a !important;
        border-color: rgba(56, 189, 248, 0.3) !important;
        color: #f8fafc !important;
        border-radius: 8px !important;
    }
    div[data-baseweb="select"] span,
    div[data-baseweb="select"] div {
        color: #f8fafc !important;
    }
    [data-testid="stFileUploaderDropzone"] {
        background-color: #0f172a !important;
        border: 1px dashed rgba(56, 189, 248, 0.35) !important;
        border-radius: 8px !important;
        color: #cbd5e1 !important;
    }
    [data-testid="stFileUploaderDropzone"] button {
        background-color: #1e293b !important;
        color: #e2e8f0 !important;
        border: 1px solid rgba(56, 189, 248, 0.3) !important;
    }
    [data-testid="stFileUploaderFile"] {
        background-color: #1e293b !important;
        color: #f8fafc !important;
        border-radius: 6px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# TOP NAVIGATION BAR
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="nav-bar">
        <div class="nav-left">
            <span style="font-size: 1.4rem; color: #38bdf8;">📖</span>
            <span class="nav-logo-text">Corpus Inquiry Lab</span>
            <span class="nav-divider">|</span>
            <span class="nav-tagline">Texts, Questions, Evidence.</span>
        </div>
        <div class="nav-right">
            <span>About</span>
            <span>Help</span>
            <div class="nav-avatar">LT</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# HERO SECTION
# ---------------------------------------------------------------------------
hero_col1, hero_col2 = st.columns([8, 2.5])

with hero_col1:
    st.markdown(
        """
        <div style="padding-left: 0.5rem;">
            <h1 class="hero-title">Corpus Inquiry Lab</h1>
            <div class="hero-subtitle">Explore what a corpus supports — and what it cannot establish.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with hero_col2:
    if st.button("🔄 Reset experiment", type="secondary", use_container_width=True, help="Purge active query, uploads, and session memory."):
        reset_workspace()
    st.markdown(
        """
        <div class="hero-taglines">
            SAME TEXTS.<br>
            SHARPER QUESTIONS.<br>
            RICHER PERSPECTIVES.
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# CORPUS CONTROL BAR (PREPARED OR UPLOAD)
# ---------------------------------------------------------------------------
prepared_corpora = list_prepared_corpora()
corpus_lookup = {c["name"]: c["id"] for c in prepared_corpora}

with st.container(border=True):
    c_col1, c_col_or, c_col2, c_col3 = st.columns([4, 0.4, 4.5, 2.6])

    with c_col1:
        st.markdown("<span style='font-size: 0.8rem; color: #94a3b8; font-weight: 600;'>Corpus</span>", unsafe_allow_html=True)
        selected_corpus_name = st.selectbox(
            "Corpus",
            options=list(corpus_lookup.keys()),
            index=0,
            label_visibility="collapsed",
        )
        selected_prepared_id = corpus_lookup[selected_corpus_name]

    # If the user explicitly changed the prepared corpus dropdown while custom uploads were active,
    # switch back to the newly selected prepared corpus cleanly.
    if selected_prepared_id != st.session_state.last_selected_prepared_id:
        st.session_state.last_selected_prepared_id = selected_prepared_id
        if st.session_state.active_corpus_id == "session_custom_corpus":
            purge_session_uploads()
            st.session_state.uploader_key += 1
            st.session_state.last_uploaded_hash = ""
            st.session_state.active_corpus_id = selected_prepared_id
            st.session_state.active_chunks = []
            st.session_state.retrieval_result = None
            st.session_state.synthesis_result = None
            st.rerun()

    with c_col_or:
        st.markdown("<div style='text-align: center; color: #64748b; font-size: 0.82rem; font-weight: 700; margin-top: 28px;'>OR</div>", unsafe_allow_html=True)

    with c_col2:
        st.markdown("<span style='font-size: 0.8rem; color: #94a3b8; font-weight: 600;'>Upload documents (PDF, DOCX, or TXT)</span>", unsafe_allow_html=True)
        uploaded_files = st.file_uploader(
            "Upload documents",
            type=["pdf", "docx", "txt", "md"],
            accept_multiple_files=True,
            key=f"uploader_{st.session_state.uploader_key}",
            label_visibility="collapsed",
        )

    # Automatic Ingestion & State Binding (Zero extra clicks required!)
    if uploaded_files:
        current_hash = "-".join(sorted(f.name + str(f.size) for f in uploaded_files))
        if st.session_state.last_uploaded_hash != current_hash:
            progress_placeholder = st.empty()
            progress_bar_ref: list[Any] = [None]

            def _ocr_progress(message: str, fraction: float) -> None:
                if progress_bar_ref[0] is None:
                    progress_bar_ref[0] = progress_placeholder.progress(0.0, text=message)
                else:
                    progress_bar_ref[0].progress(min(1.0, max(0.0, fraction)), text=message)

            with st.spinner("Processing uploaded documents (running local OCR if a PDF lacks selectable text)..."):
                purge_session_uploads()
                for up in uploaded_files:
                    target = SESSION_UPLOADS_DIR / up.name
                    target.write_bytes(up.getbuffer())

                session_id = "session_custom_corpus"
                chunks, manifest = ingest_corpus_directory(
                    SESSION_UPLOADS_DIR,
                    corpus_id=session_id,
                    corpus_name="Participant Uploaded Documents",
                    progress_callback=_ocr_progress,
                )
                store = CorpusVectorStore(session_id)
                store.index_chunks(chunks)

                st.session_state.active_corpus_id = session_id
                st.session_state.active_chunks = chunks
                st.session_state.active_manifest = manifest
                st.session_state.last_uploaded_hash = current_hash
                st.session_state.retrieval_result = None
                st.session_state.synthesis_result = None

            progress_placeholder.empty()
    else:
        # Load prepared corpus if no custom files are uploaded
        if st.session_state.active_corpus_id != selected_prepared_id or not st.session_state.active_chunks:
            st.session_state.active_corpus_id = selected_prepared_id
            corpus_dir = PREPARED_CORPORA_DIR / selected_prepared_id
            chunks, manifest = ingest_corpus_directory(corpus_dir)
            st.session_state.active_chunks = chunks
            st.session_state.active_manifest = manifest
            store = CorpusVectorStore(selected_prepared_id)
            if not store.is_indexed():
                store.index_chunks(chunks)
            st.session_state.last_uploaded_hash = ""
            st.session_state.retrieval_result = None
            st.session_state.synthesis_result = None

    with c_col3:
        manifest = st.session_state.active_manifest
        doc_count = len(manifest.documents) if manifest else 0
        readable_count = len(manifest.readable_documents) if manifest else 0
        unreadable_count = len(manifest.unreadable_documents) if manifest else 0
        chunk_count = manifest.total_chunks if manifest else 0
        st.markdown("<div style='height: 24px;'></div>", unsafe_allow_html=True)
        if doc_count > 0 and readable_count == 0:
            dot_color, text_color = "#ef4444", "#f87171"
            status_label = f"No readable text: 0 of {doc_count} doc(s)"
        elif unreadable_count > 0:
            dot_color, text_color = "#f59e0b", "#fbbf24"
            status_label = f"Partial corpus: {readable_count} of {doc_count} readable ({unreadable_count} unread), {chunk_count} chunk(s)"
        else:
            dot_color, text_color = "#10b981", "#34d399"
            status_label = f"Corpus ready: {doc_count} doc(s), {chunk_count} chunk(s)"

        st.markdown(
            f"""
            <div class="status-ready" style="color: {text_color};">
                <div class="status-dot" style="background-color: {dot_color}; box-shadow: 0 0 10px {dot_color}; flex-shrink: 0;"></div>
                <span>{html.escape(status_label)}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Surface any defensive ingestion warnings or OCR provenance notices
    if st.session_state.active_manifest and st.session_state.active_manifest.warnings:
        for warn_msg in st.session_state.active_manifest.warnings:
            if warn_msg.startswith("OCR Notice:"):
                st.info(warn_msg, icon="ℹ️")
            else:
                st.warning(warn_msg, icon="⚠️")


# ---------------------------------------------------------------------------
# INQUIRY SEARCH BAR
# ---------------------------------------------------------------------------
with st.container():
    col_input, col_run = st.columns([9.5, 2.5])

    with col_input:
        query_text = st.text_input(
            "What would you like to investigate in this corpus?",
            value=st.session_state.get("inquiry_query", ""),
            placeholder="🔍  What would you like to investigate in this corpus?",
            label_visibility="collapsed",
        )

    with col_run:
        run_clicked = st.button("Run Inquiry →", type="primary", use_container_width=True)

    # Clickable suggestions for fast testing
    if st.session_state.active_corpus_id == "sample_archaeological_survey":
        st.markdown(
            "<div style='margin: -0.4rem 0 0.8rem 0.4rem; font-size: 0.8rem; color: #64748b;'>"
            "Try: <i>'When did excavation begin in Sector Alpha?'</i> or <i>'What ceramic and numismatic evidence was catalogued?'</i>"
            "</div>",
            unsafe_allow_html=True,
        )
    elif st.session_state.active_corpus_id == "sample_epigraphic_register":
        st.markdown(
            "<div style='margin: -0.4rem 0 0.8rem 0.4rem; font-size: 0.8rem; color: #64748b;'>"
            "Try: <i>'Which deities are honored across coastal and inland sanctuaries?'</i> or <i>'What inscriptions mention Bandua or Neptune?'</i>"
            "</div>",
            unsafe_allow_html=True,
        )

    # Single-Click Inquiry Execution
    if run_clicked and query_text:
        if not st.session_state.active_chunks:
            st.error("Corpus is empty. Please select or upload documents.")
        else:
            with st.spinner("Searching evidence across corpus..."):
                ret_result = execute_dual_retrieval(
                    corpus_id=st.session_state.active_corpus_id,
                    chunks=st.session_state.active_chunks,
                    query=query_text,
                    top_k=4,
                )
                st.session_state.retrieval_result = ret_result

            with st.spinner("Synthesizing answer and evidence boundaries..."):
                unreadable_names = (
                    [d["file_name"] for d in st.session_state.active_manifest.unreadable_documents]
                    if st.session_state.active_manifest
                    else []
                )
                ocr_names = (
                    [d["file_name"] for d in st.session_state.active_manifest.ocr_documents]
                    if st.session_state.active_manifest
                    else []
                )
                try:
                    synth_result = synthesize_epistemic_response(
                        query=query_text,
                        retrieval_result=ret_result,
                        unreadable_docs=unreadable_names or None,
                        ocr_docs=ocr_names or None,
                    )
                except Exception as exc:
                    st.warning(
                        f"Live Gemini synthesis encountered an error ({exc}). "
                        "Automatically falling back to the Built-in Grounded Evaluator (Offline).",
                        icon="⚠️",
                    )
                    synth_result = synthesize_epistemic_response(
                        query=query_text,
                        retrieval_result=ret_result,
                        unreadable_docs=unreadable_names or None,
                        ocr_docs=ocr_names or None,
                        force_offline=True,
                    )
                st.session_state.synthesis_result = synth_result


# ---------------------------------------------------------------------------
# THREE CORE COLUMNS: THE ANSWER | EVIDENCE | WHAT THE CORPUS CANNOT ESTABLISH
# ---------------------------------------------------------------------------
ret_res: CoordinatedRetrievalResult | None = st.session_state.retrieval_result
synth_res: EpistemicSynthesis | None = st.session_state.synthesis_result

# Export / Download Report Bar when an inquiry result is available
if synth_res and ret_res:
    report_md = build_inquiry_report_markdown(
        retrieval_result=ret_res,
        synthesis_result=synth_res,
        manifest=st.session_state.active_manifest,
    )
    report_json = json.dumps(
        {
            "corpus": st.session_state.active_manifest.to_dict() if st.session_state.active_manifest else {"corpus_id": ret_res.corpus_id},
            "retrieval": ret_res.to_dict(),
            "synthesis": synth_res.to_dict(),
        },
        indent=2,
    )
    slug = sanitize_id(synth_res.query[:40]) or "inquiry"
    dl_spacer, dl_col_md, dl_col_json = st.columns([6.4, 2.8, 2.8])
    with dl_col_md:
        st.download_button(
            label="📥 Download Report (.md)",
            data=report_md,
            file_name=f"inquiry_report_{slug}.md",
            mime="text/markdown",
            use_container_width=True,
            help="Download the full structured epistemic report in Markdown format.",
        )
    with dl_col_json:
        st.download_button(
            label="📊 Download Raw Data (.json)",
            data=report_json,
            file_name=f"inquiry_data_{slug}.json",
            mime="application/json",
            use_container_width=True,
            help="Download all retrieval metrics, provenance coordinates, and synthesis output as JSON.",
        )

col_ans, col_evid, col_limits = st.columns(3)

# ===========================================================================
# COLUMN 1: THE ANSWER
# ===========================================================================
with col_ans:
    ans_body_parts: list[str] = []
    ans_footer_html = ""

    if not synth_res:
        ans_body_parts.append(
            '<div style="color: #64748b; font-size: 0.9rem; line-height: 1.6;">'
            "The grounded synthesis of your inquiry will appear here, strictly derived from verified source passages."
            "</div>"
        )
    else:
        # Directly Attributed Claims
        if synth_res.direct_claims:
            ans_body_parts.append(
                '<div style="color: #f1f5f9; font-size: 0.95rem; line-height: 1.6; margin-bottom: 1.2rem;">'
                "<b>Directly Supported Findings:</b><br>"
                f"{format_epistemic_html(synth_res.direct_claims)}"
                "</div>"
            )

        # Inferred Connections
        if synth_res.inferred_connections:
            ans_body_parts.append(
                '<div style="color: #94a3b8; font-size: 0.88rem; line-height: 1.5; border-top: 1px solid rgba(255,255,255,0.08); padding-top: 0.8rem; margin-bottom: 1rem;">'
                '<b style="color: #38bdf8;">Derived Interpretation / Inferences:</b><br>'
                f"{format_epistemic_html(synth_res.inferred_connections)}"
                "</div>"
            )

        # Citation Audit & Synthesis Provenance Footer
        audit = synth_res.citation_audit
        if audit.all_citations_valid:
            cited_str = (
                ", ".join(f"[Card {c}]" for c in audit.cited_cards)
                if audit.cited_cards
                else "None cited"
            )
            audit_badge = (
                f'<span style="color: #34d399; font-weight: 600;">&#10003; Citation Audit Passed</span> '
                f'<span style="color: #64748b;">({html.escape(cited_str)})</span>'
            )
        else:
            invalid_str = ", ".join(f"[Card {c}]" for c in audit.invalid_cards)
            audit_badge = (
                f'<span style="color: #f87171; font-weight: 600;">&#9888; Unverified Citations Detected: {html.escape(invalid_str)}</span>'
            )

        ans_footer_html = (
            '<div style="border-top: 1px solid rgba(255,255,255,0.08); padding-top: 0.75rem; margin-top: 1rem; font-size: 0.76rem; line-height: 1.5;">'
            f"<div>{audit_badge}</div>"
            f'<div style="color: #64748b;">Synthesis Engine: {html.escape(synth_res.model_name)}</div>'
            "</div>"
        )

    st.markdown(
        compact_html(
            f"""
            <div class="column-panel">
                <div>
                    <div class="column-header">THE ANSWER</div>
                    <div class="column-divider"></div>
                    {"".join(ans_body_parts)}
                </div>
                {ans_footer_html}
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


# ===========================================================================
# COLUMN 2: EVIDENCE
# ===========================================================================
with col_evid:
    evid_parts: list[str] = []

    if not ret_res or (not ret_res.semantic_results and not ret_res.lexical_report.any_present):
        evid_parts.append(
            '<div style="color: #64748b; font-size: 0.9rem; line-height: 1.6;">'
            "Passages retrieved directly from the source texts, with physical page numbers and provenance coordinates, will be displayed here."
            "</div>"
        )
    else:
        for res in ret_res.semantic_results:
            c = res.chunk
            safe_quote = html.escape(c.text).replace("\n", "<br>")
            ocr_badge = (
                ' <span style="background-color: rgba(245, 158, 11, 0.18); color: #fbbf24; '
                'border: 1px solid rgba(245, 158, 11, 0.35); border-radius: 4px; '
                'padding: 0.05rem 0.35rem; font-size: 0.7rem; font-weight: 600;">OCR-derived</span>'
                if c.metadata.get("extraction_method") == "ocr_local"
                else ""
            )
            evid_parts.append(
                '<div class="evidence-block">'
                f'<div class="evidence-meta">[Card {res.rank}] {html.escape(c.doc_title)} &bull; Page {c.page_number}{ocr_badge}</div>'
                f'<div class="evidence-quote">"{safe_quote}"</div>'
                f'<div style="font-size: 0.75rem; color: #64748b; margin-top: 0.4rem;">Offset: chars {c.char_start}&ndash;{c.char_end} &bull; Cosine Proximity: {res.similarity_score:.4f}</div>'
                "</div>"
            )

        # Positive Deterministic Lexical Concordance Hits
        lex = ret_res.lexical_report
        present_terms = [r for r in lex.term_results.values() if r.present_in_corpus]
        if present_terms:
            lex_items: list[str] = []
            for tr in present_terms:
                if tr.matches:
                    safe_snip = html.escape(tr.matches[0].snippet).replace("\n", " ")
                    sample_snip = (
                        f'<div style="color: #94a3b8; font-style: italic; font-size: 0.76rem; margin-top: 0.15rem;">'
                        f'e.g. ({html.escape(tr.matches[0].doc_title)}, p. {tr.matches[0].page_number}): "{safe_snip}"'
                        f"</div>"
                    )
                else:
                    sample_snip = ""
                lex_items.append(
                    f"<li style='margin-bottom: 0.35rem;'>"
                    f"<b>'{html.escape(tr.term)}'</b>: {tr.total_occurrences} hit(s) across {tr.documents_count} doc(s)"
                    f"{sample_snip}</li>"
                )
            evid_parts.append(
                '<div style="border-top: 1px solid rgba(255,255,255,0.08); padding-top: 0.8rem; margin-top: 0.4rem; font-size: 0.8rem; color: #cbd5e1;">'
                '<b style="color: #38bdf8;">Deterministic Lexical Concordance (Exact Hits):</b>'
                f'<ul style="margin: 0.4rem 0 0 0; padding-left: 1.2rem;">{"".join(lex_items)}</ul>'
                "</div>"
            )

    st.markdown(
        compact_html(
            f"""
            <div class="column-panel">
                <div>
                    <div class="column-header">EVIDENCE</div>
                    <div class="column-divider"></div>
                    {"".join(evid_parts)}
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


# ===========================================================================
# COLUMN 3: WHAT THE CORPUS CANNOT ESTABLISH
# ===========================================================================
with col_limits:
    limits_parts: list[str] = []

    if not synth_res or not ret_res:
        active_unreadable = (
            st.session_state.active_manifest.unreadable_documents
            if st.session_state.active_manifest
            else []
        )
        if active_unreadable:
            unreadable_items = "".join(
                f"<li><b>{html.escape(d['file_name'])}</b> ({d['pages']} p., 0 text extracted)</li>"
                for d in active_unreadable
            )
            limits_parts.append(
                '<div style="background-color: rgba(245, 158, 11, 0.1); border-left: 3px solid #f59e0b; padding: 0.7rem 0.9rem; border-radius: 6px; margin-bottom: 1rem;">'
                f'<b style="color: #fbbf24; font-size: 0.88rem;">&#9888;&#65039; Unreadable / Unsearched Sources ({len(active_unreadable)}):</b>'
                f'<ul style="color: #fde68a; font-size: 0.82rem; margin: 0.35rem 0 0 0; padding-left: 1.2rem;">{unreadable_items}</ul>'
                "</div>"
            )
        limits_parts.append(
            '<div style="color: #64748b; font-size: 0.9rem; line-height: 1.6;">'
            "Epistemic boundaries, conflicting source accounts, and absent information will appear here to expose the limits of the available evidence."
            "</div>"
        )
    else:
        # Unreadable / Unsearched Documents Banner (always shown prominently when present)
        active_unreadable = (
            st.session_state.active_manifest.unreadable_documents
            if st.session_state.active_manifest
            else []
        )
        if active_unreadable:
            unreadable_items = "".join(
                f"<li><b>{html.escape(d['file_name'])}</b> ({d['pages']} p., 0 text extracted)</li>"
                for d in active_unreadable
            )
            limits_parts.append(
                '<div style="background-color: rgba(245, 158, 11, 0.1); border-left: 3px solid #f59e0b; padding: 0.7rem 0.9rem; border-radius: 6px; margin-bottom: 1rem;">'
                f'<b style="color: #fbbf24; font-size: 0.88rem;">&#9888;&#65039; Unreadable / Unsearched Sources ({len(active_unreadable)}):</b>'
                f'<ul style="color: #fde68a; font-size: 0.82rem; margin: 0.35rem 0 0 0; padding-left: 1.2rem;">{unreadable_items}</ul>'
                '<div style="color: #94a3b8; font-size: 0.75rem; margin-top: 0.35rem;">These files had no selectable text layer and were excluded from all searches.</div>'
                "</div>"
            )

        # Divergent Perspectives / Conflicts
        if (
            synth_res.divergent_perspectives
            and "No conflicting" not in synth_res.divergent_perspectives
            and "No overt contradictory" not in synth_res.divergent_perspectives
        ):
            limits_parts.append(
                '<div style="background-color: rgba(239, 68, 68, 0.1); border-left: 3px solid #ef4444; padding: 0.7rem 0.9rem; border-radius: 6px; margin-bottom: 1rem;">'
                '<b style="color: #f87171; font-size: 0.88rem;">&#9888;&#65039; Source Tensions / Competing Accounts:</b><br>'
                f'<div style="color: #fca5a5; font-size: 0.85rem; line-height: 1.5; margin-top: 0.3rem;">{format_epistemic_html(synth_res.divergent_perspectives)}</div>'
                "</div>"
            )

        # Epistemic Limitations & Gaps
        if synth_res.epistemic_limits:
            limits_parts.append(
                '<div style="color: #cbd5e1; font-size: 0.88rem; line-height: 1.5; margin-bottom: 1rem;">'
                '<b style="color: #94a3b8;">Evidentiary Boundaries:</b><br>'
                f"{format_epistemic_html(synth_res.epistemic_limits)}"
                "</div>"
            )

        # Lexical Miss Report
        lex = ret_res.lexical_report
        misses = [t for t, r in lex.term_results.items() if not r.present_in_corpus]
        if misses:
            miss_items = "".join(
                f"<li><b>'{html.escape(m)}'</b>: Not found in corpus using lexical scan</li>"
                for m in misses
            )
            limits_parts.append(
                '<div style="border-top: 1px solid rgba(255,255,255,0.08); padding-top: 0.8rem; font-size: 0.82rem; color: #94a3b8;">'
                '<b style="color: #f59e0b;">Deterministic Search Limitations:</b>'
                f'<ul style="margin: 0.3rem 0; padding-left: 1.2rem;">{miss_items}</ul>'
                '<span style="font-size: 0.75rem; color: #64748b;">(Note: Word misses indicate search boundaries, not definitive conceptual absence).</span>'
                "</div>"
            )

    st.markdown(
        compact_html(
            f"""
            <div class="column-panel">
                <div>
                    <div class="column-header">WHAT THE CORPUS CANNOT ESTABLISH</div>
                    <div class="column-divider"></div>
                    {"".join(limits_parts)}
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# FOOTER BAR
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="footer-bar">
        <span>CORPUS INQUIRY LAB &nbsp;|&nbsp; A TOOL FOR CRITICAL ENGAGEMENT WITH TEXTS</span>
        <span>EXPLORE &bull; QUESTION &bull; REFLECT</span>
    </div>
    """,
    unsafe_allow_html=True,
)
