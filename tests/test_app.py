"""Unit and smoke tests for the Phase 4 Streamlit application interface."""

import pytest
from src.config import PREPARED_CORPORA_DIR
from src.ingest import list_prepared_corpora, purge_session_uploads


def test_prepared_corpora_discovery():
    corpora = list_prepared_corpora()
    assert len(corpora) >= 2
    ids = [c["id"] for c in corpora]
    assert "sample_archaeological_survey" in ids
    assert "sample_epigraphic_register" in ids


def test_app_imports_cleanly():
    # Verify that app module and its dependencies import without error
    import src.app
    assert hasattr(src.app, "reset_experiment")


def test_format_epistemic_html_escapes_epigraphic_brackets_and_formats_markdown():
    from src.app import format_epistemic_html

    raw = 'In **coastal_inscriptions.txt** (p. 1): "To <Neptune Augustus>, sacred dedication" [Card 1]'
    rendered = format_epistemic_html(raw)

    # Epigraphic angle brackets must be escaped so browser doesn't strip them
    assert "&lt;Neptune Augustus&gt;" in rendered
    assert "<Neptune Augustus>" not in rendered
    # Markdown bold must be converted to HTML <b> tags
    assert "<b>coastal_inscriptions.txt</b>" in rendered
    assert "**coastal_inscriptions.txt**" not in rendered
    # Citations must be styled
    assert '<span class="citation-badge">[Card 1]</span>' in rendered


def test_build_inquiry_report_markdown():
    from src.app import build_inquiry_report_markdown
    from src.synthesize import synthesize_epistemic_response
    from tests.test_synthesize import create_test_retrieval_result

    ret = create_test_retrieval_result()
    synth = synthesize_epistemic_response(query=ret.query, retrieval_result=ret, api_key=None)
    report_md = build_inquiry_report_markdown(retrieval_result=ret, synthesis_result=synth)

    assert "# Corpus Inquiry Lab — Epistemic Inquiry Report" in report_md
    assert "## 1. THE ANSWER" in report_md
    assert "## 2. WHAT THE CORPUS CANNOT ESTABLISH" in report_md
    assert "## 3. EVIDENCE" in report_md
    assert "[Card 1]" in report_md
    assert "Emporion" in report_md


def test_report_includes_unreadable_documents():
    from src.app import build_inquiry_report_markdown
    from src.ingest import CorpusManifest
    from src.synthesize import synthesize_epistemic_response
    from tests.test_synthesize import create_test_retrieval_result

    ret = create_test_retrieval_result()
    manifest = CorpusManifest(
        corpus_id="session_custom_corpus",
        corpus_name="Participant Uploaded Documents",
        documents=[
            {"file_name": "readable.pdf", "doc_id": "readable", "pages": 5, "chunks": 10, "char_count": 5000},
            {"file_name": "scanned.pdf", "doc_id": "scanned", "pages": 12, "chunks": 0, "char_count": 0},
        ],
        total_pages=17,
        total_chunks=10,
    )
    synth = synthesize_epistemic_response(
        query=ret.query,
        retrieval_result=ret,
        api_key=None,
        unreadable_docs=["scanned.pdf"],
    )
    report_md = build_inquiry_report_markdown(retrieval_result=ret, synthesis_result=synth, manifest=manifest)

    assert "1 readable (10 chunk(s)), 1 unreadable (0 text extracted)" in report_md
    assert "### Unreadable / Unsearched Documents" in report_md
    assert "**scanned.pdf** (12 page(s), 0 text extracted)" in report_md
