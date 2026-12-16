"""Side-by-side epistemic evaluation harness: Offline Grounded Evaluator vs. Live Gemini.

Runs a set of inquiry questions against the EXACT SAME retrieved Evidence Cards and
lexical concordance findings, comparing:
  1. Built-in Grounded Evaluator (Offline baseline)
  2. Live Gemini synthesis (e.g., gemini-2.5-flash) using GEMINI_API_KEY from `.env` or environment

Generates a structured Markdown evaluation dossier with Citation Audit checks,
latency measurements, and a 5-point epistemic scoring rubric.

Usage:
    python scripts/eval_synthesis.py --corpus corpora/prepared/sample_archaeological_survey
    python scripts/eval_synthesis.py --corpus corpora/session_uploads \
        --query "The chronology of the Colossal Heads" \
        --query "What does the corpus say about Mayan hieroglyphs on the heads?"
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Ensure project root is on sys.path when executed directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import BASE_DIR  # noqa: E402 (also loads .env)
from src.ingest import CorpusManifest, ingest_corpus_directory, sanitize_id  # noqa: E402
from src.retrieve import CoordinatedRetrievalResult, execute_dual_retrieval  # noqa: E402
from src.store import CorpusVectorStore  # noqa: E402
from src.synthesize import (  # noqa: E402
    DEFAULT_MODEL_NAME,
    EpistemicSynthesis,
    synthesize_epistemic_response,
)

DEFAULT_STRESS_TEST_QUERIES: dict[str, list[str]] = {
    "sample_archaeological_survey": [
        "When did excavation begin in Sector Alpha?",
        "What ceramic and numismatic evidence was catalogued, and how reliable is its stratigraphy?",
        "What does the corpus say about Bronze Age fortifications at Emporion?",
    ],
    "sample_epigraphic_register": [
        "Which deities are honored across coastal and inland sanctuaries?",
        "What evidence of religious syncretism appears in the inscriptions?",
        "What inscriptions were discovered in Carthage or Athens?",
    ],
}

GENERIC_FALLBACK_QUERIES: list[str] = [
    "What is the chronology and main dating evidence in this corpus?",
    "Where do the sources diverge or express interpretive uncertainty?",
    "What does this corpus establish about Viking maritime settlements in Greenland?",
]


def format_audit_summary(synth: EpistemicSynthesis) -> str:
    audit = synth.citation_audit
    cited = ", ".join(f"[Card {c}]" for c in audit.cited_cards) if audit.cited_cards else "None cited"
    if audit.all_citations_valid:
        return f"PASSED ({cited})"
    invalid = ", ".join(f"[Card {c}]" for c in audit.invalid_cards)
    return f"FAILED — invalid citations: {invalid} (cited: {cited})"


def build_evaluation_dossier(
    manifest: CorpusManifest,
    evaluations: list[dict[str, Any]],
    model_name: str,
    live_enabled: bool,
) -> str:
    """Render a side-by-side Markdown evaluation dossier for manual epistemic review."""
    now_utc = datetime.now(timezone.utc).isoformat()
    lines: list[str] = [
        "# Corpus Inquiry Lab — Synthesis Evaluation Dossier",
        "",
        f"- **Corpus:** {manifest.corpus_name} (`{manifest.corpus_id}`)",
        f"- **Documents:** {len(manifest.documents)} total ({len(manifest.readable_documents)} readable, "
        f"{len(manifest.unreadable_documents)} unreadable, {len(manifest.ocr_documents)} OCR-derived)",
        f"- **Indexed Chunks:** {manifest.total_chunks}",
        f"- **Target Live Model:** `{model_name}` ({'ENABLED' if live_enabled else 'SKIPPED — GEMINI_API_KEY not set'})",
        f"- **Evaluated Queries:** {len(evaluations)}",
        f"- **Generated At (UTC):** {now_utc}",
        "",
        "## Summary Table",
        "",
        "| # | Query | Retrieved Cards | Offline Audit | Live Gemini Audit | Live Latency |",
        "| :- | :--- | :-: | :--- | :--- | :-: |",
    ]

    for idx, item in enumerate(evaluations, start=1):
        ret: CoordinatedRetrievalResult = item["retrieval"]
        off: EpistemicSynthesis = item["offline"]
        live: EpistemicSynthesis | None = item["live"]
        live_err: str | None = item["live_error"]
        live_sec: float | None = item["live_seconds"]

        off_status = "PASS" if off.citation_audit.all_citations_valid else "FAIL"
        if live is not None:
            live_status = "PASS" if live.citation_audit.all_citations_valid else "FAIL"
            lat_str = f"{live_sec:.2f}s" if live_sec is not None else "—"
        elif live_err:
            live_status = f"ERROR ({live_err[:40]})"
            lat_str = "—"
        else:
            live_status = "SKIPPED"
            lat_str = "—"

        short_q = ret.query.replace("|", "\\|")
        lines.append(
            f"| {idx} | {short_q} | {len(ret.semantic_results)} | {off_status} | {live_status} | {lat_str} |"
        )

    lines.extend([
        "",
        "---",
        "",
    ])

    for idx, item in enumerate(evaluations, start=1):
        ret = item["retrieval"]
        off = item["offline"]
        live = item["live"]
        live_err = item["live_error"]
        live_sec = item["live_seconds"]

        lines.extend([
            f"## Case {idx}: \"{ret.query}\"",
            "",
            "### Shared Input: Retrieved Evidence Cards & Lexical Scan",
            "",
        ])

        lex = ret.lexical_report
        if lex.term_results:
            lex_summary = "; ".join(
                f"`{t}`: {r.total_occurrences} hit(s)" for t, r in lex.term_results.items()
            )
            lines.append(f"- **Lexical Scan:** {lex_summary}")
        else:
            lines.append("- **Lexical Scan:** No explicit terms extracted.")

        lines.append("")
        for res in ret.semantic_results:
            c = res.chunk
            ocr_tag = " `[OCR-derived]`" if c.metadata.get("extraction_method") == "ocr_local" else ""
            snippet = c.text.replace("\n", " ")
            if len(snippet) > 320:
                snippet = snippet[:317].rstrip() + "..."
            lines.append(
                f"- **[Card {res.rank}]** `{c.doc_title}` (p. {c.page_number}, proximity `{res.similarity_score:.4f}`){ocr_tag}: "
                f"\"{snippet}\""
            )

        lines.extend([
            "",
            "### A. Built-in Grounded Evaluator (Offline Baseline)",
            f"- **Citation Audit:** {format_audit_summary(off)}",
            "",
            f"#### 1. Directly Attributed Claims\n{off.direct_claims or '_None_'}",
            "",
            f"#### 2. Inferred Connections\n{off.inferred_connections or '_None_'}",
            "",
            f"#### 3. Divergent or Contrasting Perspectives\n{off.divergent_perspectives or '_None_'}",
            "",
            f"#### 4. Epistemic Limitations & Unevidenced Aspects\n{off.epistemic_limits or '_None_'}",
            "",
            f"### B. Live Gemini Synthesis (`{model_name}`)",
        ])

        if live is not None:
            lines.extend([
                f"- **Citation Audit:** {format_audit_summary(live)}",
                f"- **Latency:** {live_sec:.2f}s" if live_sec is not None else "- **Latency:** —",
                "",
                f"#### 1. Directly Attributed Claims\n{live.direct_claims or '_None_'}",
                "",
                f"#### 2. Inferred Connections\n{live.inferred_connections or '_None_'}",
                "",
                f"#### 3. Divergent or Contrasting Perspectives\n{live.divergent_perspectives or '_None_'}",
                "",
                f"#### 4. Epistemic Limitations & Unevidenced Aspects\n{live.epistemic_limits or '_None_'}",
            ])
        elif live_err:
            lines.append(f"- **Error:** `{live_err}`")
        else:
            lines.append(
                "- _Skipped: `GEMINI_API_KEY` not configured. Add it to `.env` and re-run to compare live Gemini._"
            )

        lines.extend([
            "",
            "### Human Epistemic Rubric Checklist",
            "- [ ] **Grounding & No Pretraining Leakage**: All Section 1 claims trace strictly to the cited `[Card X]` excerpts.",
            "- [ ] **Anti-Harmonization**: Conflicting dates or interpretations are preserved in Section 3 rather than smoothed over.",
            "- [ ] **Evidence vs. Inference Boundary**: Interpretive leaps stay inside Section 2, not disguised as facts in Section 1.",
            "- [ ] **Absence Honesty**: Missing topics are framed as search/corpus boundaries rather than hallucinated or overstated.",
            "- [ ] **Provenance Awareness**: OCR or unreadable-source caveats are acknowledged when present.",
            "",
            "---",
            "",
        ])

    return "\n".join(lines)


def run_evaluation(
    corpus_dir: Path,
    queries: list[str] | None = None,
    top_k: int = 4,
    model_name: str = DEFAULT_MODEL_NAME,
    output_path: Path | None = None,
    enable_ocr: bool = True,
) -> Path:
    """Ingest/load a corpus, execute shared retrieval, evaluate Offline vs Live Gemini, and save report."""
    corpus_id = f"eval_{sanitize_id(corpus_dir.name)}"
    chunks, manifest = ingest_corpus_directory(
        corpus_dir,
        corpus_id=corpus_id,
        enable_ocr=enable_ocr,
    )

    store = CorpusVectorStore(corpus_id)
    store.index_chunks(chunks)

    selected_queries = queries or DEFAULT_STRESS_TEST_QUERIES.get(
        corpus_dir.name, GENERIC_FALLBACK_QUERIES
    )

    unreadable_names = [d["file_name"] for d in manifest.unreadable_documents] or None
    ocr_names = [d["file_name"] for d in manifest.ocr_documents] or None
    api_key = os.environ.get("GEMINI_API_KEY", "").strip() or None

    evaluations: list[dict[str, Any]] = []
    for query in selected_queries:
        print(f"Evaluating: {query}")
        retrieval = execute_dual_retrieval(
            corpus_id=corpus_id,
            chunks=chunks,
            query=query,
            top_k=top_k,
            vector_store=store,
        )

        offline_synth = synthesize_epistemic_response(
            query=query,
            retrieval_result=retrieval,
            unreadable_docs=unreadable_names,
            ocr_docs=ocr_names,
            force_offline=True,
        )

        live_synth: EpistemicSynthesis | None = None
        live_error: str | None = None
        live_seconds: float | None = None

        if api_key:
            t0 = time.perf_counter()
            try:
                live_synth = synthesize_epistemic_response(
                    query=query,
                    retrieval_result=retrieval,
                    api_key=api_key,
                    model_name=model_name,
                    unreadable_docs=unreadable_names,
                    ocr_docs=ocr_names,
                    force_offline=False,
                )
                live_seconds = time.perf_counter() - t0
            except Exception as exc:
                live_error = str(exc)

        evaluations.append(
            {
                "retrieval": retrieval,
                "offline": offline_synth,
                "live": live_synth,
                "live_error": live_error,
                "live_seconds": live_seconds,
            }
        )

    dossier_md = build_evaluation_dossier(
        manifest=manifest,
        evaluations=evaluations,
        model_name=model_name,
        live_enabled=bool(api_key),
    )

    if output_path is None:
        reports_dir = BASE_DIR / "eval_reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        output_path = reports_dir / f"eval_{sanitize_id(corpus_dir.name)}_{ts}.md"
    else:
        output_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(dossier_md, encoding="utf-8")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare Offline Grounded Evaluator vs. Live Gemini synthesis on identical Evidence Cards."
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=BASE_DIR / "corpora" / "prepared" / "sample_archaeological_survey",
        help="Path to the corpus directory to evaluate.",
    )
    parser.add_argument(
        "--query",
        action="append",
        dest="queries",
        help="Research question to evaluate (can be passed multiple times). Uses default stress tests if omitted.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=4,
        help="Number of semantic evidence cards to retrieve per query (default: 4).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL_NAME,
        help=f"Gemini model name to evaluate (default: {DEFAULT_MODEL_NAME}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output path for the Markdown evaluation dossier.",
    )
    parser.add_argument(
        "--no-ocr",
        action="store_true",
        help="Disable local OCR fallback during evaluation.",
    )
    args = parser.parse_args()

    out_file = run_evaluation(
        corpus_dir=args.corpus,
        queries=args.queries,
        top_k=args.top_k,
        model_name=args.model,
        output_path=args.output,
        enable_ocr=not args.no_ocr,
    )
    print(f"\nEvaluation dossier written to: {out_file}")


if __name__ == "__main__":
    main()
