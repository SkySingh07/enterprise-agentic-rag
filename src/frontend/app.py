"""Streamlit frontend for Enterprise Agentic RAG and Benchmark Comparison."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import altair as alt
import httpx
import streamlit as st

from src.evaluation.reporting import load_comparison_rows

_DEFAULT_API_URL = os.environ.get("RAG_API_URL", "http://localhost:8000")
_RUNS_DIR = Path(__file__).resolve().parents[2] / "data" / "evaluation_runs"

_EXAMPLE_QUESTIONS: tuple[str, ...] = (
    "What is the maximum size of data that can be stored in a Kubernetes ConfigMap?",
    "How does a Kubernetes NetworkPolicy restrict pod egress traffic?",
    "What TCP port does BGP use to establish peer connections according to RFC 4271?",
    "How does VXLAN encapsulate Layer 2 frames over UDP?",
    "How do services work?",
    "What is the boiling point of ethanol?",
)


_CHART_METRICS: tuple[tuple[str, str], ...] = (
    ("strict_accuracy", "Strict Accuracy"),
    ("retrieved_evidence_recall", "Retrieved Evidence Recall"),
    ("doc_recall_at_5", "Doc Recall@5"),
)


def build_grouped_chart_records(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build tidy records for grouped (non-stacked) 0-1 ratio bar charts."""
    records: list[dict[str, Any]] = []
    for row in rows:
        run_label = str(row.get("run_id", ""))[:26]
        for key, label in _CHART_METRICS:
            val = row.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                records.append({"Run": run_label, "Metric": label, "Score": float(val)})
    return records


def query_rag_api(
    *,
    api_url: str,
    query: str,
    system: str,
    api_key: str | None = None,
    timeout_seconds: float = 35.0,
) -> dict[str, Any]:
    """Send a question to the FastAPI /ask endpoint."""
    url = f"{api_url.rstrip('/')}/ask"
    resolved_key = (
        api_key.strip()
        if isinstance(api_key, str) and api_key.strip()
        else os.environ.get("RAG_API_KEY", "").strip()
    )
    post_kwargs: dict[str, Any] = {"json": {"query": query, "system": system}}
    if resolved_key:
        post_kwargs["headers"] = {"X-API-Key": resolved_key}
    with httpx.Client(timeout=timeout_seconds) as client:
        resp = client.post(url, **post_kwargs)
    if resp.status_code != 200:
        try:
            detail = resp.json().get("detail", resp.text)
        except Exception:
            detail = f"HTTP {resp.status_code}"
        raise RuntimeError(f"API error ({resp.status_code}): {detail}")
    return dict(resp.json())


def render_app() -> None:
    """Render the Streamlit chat interface and benchmark dashboard."""
    st.set_page_config(
        page_title="Enterprise Agentic RAG",
        layout="wide",
    )
    st.title("Enterprise Agentic RAG — Technical Documentation Assistant")
    st.caption(
        "Grounded Q&A over official Kubernetes documentation and networking RFCs "
        "(TCP RFC 9293, IPv4 RFC 791, VXLAN RFC 7348, BGP RFC 4271)."
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    with st.sidebar:
        st.header("Configuration")
        api_url = st.text_input("FastAPI Backend URL", value=_DEFAULT_API_URL)
        system = st.selectbox(
            "RAG System",
            options=["agentic", "flashrank", "baseline"],
            format_func=lambda x: {
                "agentic": "System C — LangGraph Agentic RAG (Default)",
                "flashrank": "System B — FlashRank Reranking",
                "baseline": "System A — Baseline Vector RAG",
            }[x],
        )
        if st.button("Clear Conversation", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        st.subheader("Example Questions")
        for idx, ex in enumerate(_EXAMPLE_QUESTIONS):
            if st.button(ex, key=f"ex_{idx}", use_container_width=True):
                st.session_state.pending_query = ex

    tab_chat, tab_eval = st.tabs(["Ask Assistant", "Benchmark Comparison"])

    with tab_chat:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("meta"):
                    _render_response_details(msg["meta"])

        pending = st.session_state.pop("pending_query", None)
        user_input = st.chat_input("Ask a Kubernetes or networking question...")
        active_query = pending or user_input

        if active_query:
            st.session_state.messages.append({"role": "user", "content": active_query})
            with st.chat_message("user"):
                st.markdown(active_query)

            with (
                st.chat_message("assistant"),
                st.spinner("Retrieving, reranking, and generating answer..."),
            ):
                try:
                    data = query_rag_api(
                        api_url=api_url,
                        query=active_query,
                        system=system,
                    )
                    answer = data.get("answer_text", "")
                    st.markdown(answer)
                    _render_response_details(data)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer, "meta": data}
                    )
                except Exception as exc:
                    err_msg = f"Unable to complete request: {exc}"
                    st.error(err_msg)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": err_msg}
                    )

    with tab_eval:
        st.subheader("Evaluation Benchmark Comparison")
        st.info(
            "Development (`dev`) and held-out (`test`) splits are strictly separated. "
            "Unavailable metrics are shown as null/None and never fabricated."
        )
        rows = load_comparison_rows(_RUNS_DIR)
        if not rows:
            st.warning("No evaluation run artifacts found in data/evaluation_runs/.")
        else:
            dev_rows = [r for r in rows if r.get("split") == "dev"]
            test_rows = [r for r in rows if r.get("split") == "test"]
            st.markdown("### Development Benchmarks (`dev` — Non-Held-Out)")
            if dev_rows:
                st.dataframe(dev_rows, use_container_width=True)
                chart_records = build_grouped_chart_records(dev_rows)
                if chart_records:
                    chart = (
                        alt.Chart(alt.Data(values=chart_records))
                        .mark_bar()
                        .encode(
                            x=alt.X("Metric:N", title="Metric"),
                            y=alt.Y(
                                "Score:Q",
                                scale=alt.Scale(domain=[0.0, 1.0]),
                                title="Score (0–1)",
                            ),
                            xOffset="Run:N",
                            color=alt.Color("Run:N", title="Run ID"),
                            tooltip=["Run:N", "Metric:N", "Score:Q"],
                        )
                    )
                    st.altair_chart(chart, use_container_width=True)
            else:
                st.write("No development benchmark runs recorded.")

            st.markdown("### Held-Out Test Benchmarks (`test` — Frozen)")
            if test_rows:
                st.dataframe(test_rows, use_container_width=True)
            else:
                st.write("No held-out test runs executed yet.")


def _render_response_details(data: dict[str, Any]) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Status", str(data.get("status", "N/A")))
    c2.metric("Total Latency (ms)", f"{data.get('total_latency_ms', 0.0):.1f}")
    tok = data.get("token_usage") or {}
    c3.metric("Total Tokens", str(tok.get("total_tokens", "N/A")))
    c4.metric(
        "Attempts / Rewrites",
        f"{data.get('retrieval_attempts', 1)} / {data.get('query_rewrites', 0)}",
    )
    decisions = data.get("guardrail_decisions") or []
    if decisions:
        summary = ", ".join(
            f"{d['stage']}:{'pass' if d['allowed'] else 'block'}" for d in decisions
        )
        st.caption(f"Guardrails: {summary} | Model: {data.get('model')}")
    citations = data.get("citations") or []
    if citations:
        with st.expander("Source Citations", expanded=False):
            used = set(data.get("used_citation_ids") or ())
            for cit in citations:
                marker = "Used" if cit["citation_id"] in used else "Supplied"
                st.markdown(
                    f"- **{cit['citation_id']}** ({marker}) "
                    f"[{cit['title']}]({cit['source_url']}) "
                    f"— doc `{cit['document_id']}`, score `{cit['score']:.4f}`"
                )


if __name__ == "__main__":
    render_app()
