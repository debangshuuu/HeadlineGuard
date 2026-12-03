"""Streamlit agent interface for HeadlineGuard."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import streamlit as st

logger = logging.getLogger(__name__)

_SIMULATION_DISCLAIMER = (
    "Academic Simulation Notice: HeadlineGuard outputs are simulated paper-trade "
    "signals for research and coursework evaluation only. They are not financial "
    "advice or actionable investment recommendations."
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.helpers import (  # noqa: E402
    analyze_headline,
    format_event_line,
    ingest_rss_headlines,
    load_samples,
)
from headlineguard.config import Settings, get_settings  # noqa: E402
from headlineguard.models import Decision, Event, make_headline  # noqa: E402


def _render_sidebar(settings: Settings) -> None:
    st.sidebar.title("HeadlineGuard")
    st.sidebar.caption("Autonomous Financial News Verifier")

    try:
        settings.validate_for_live()
        st.sidebar.success("Live LLM config ready")
    except ValueError:
        logger.warning("Live LLM configuration is incomplete.")
        st.sidebar.warning(
            "Live LLM configuration is incomplete. Check your .env settings."
        )

    st.sidebar.markdown(
        f"- **Tool mode:** `{settings.tool_mode}`\n"
        f"- **Min confidence:** `{settings.min_confidence:.2f}`\n"
        f"- **Database:** `{settings.db_path}`"
    )

    st.sidebar.divider()
    st.sidebar.subheader("Sample Headlines")
    try:
        samples = load_samples(_REPO_ROOT / "data" / "samples.json")
    except (FileNotFoundError, ValueError):
        logger.exception("Could not load sample headlines.")
        st.sidebar.error("Could not load sample headlines. Check application logs.")
        samples = []

    if samples:
        labels = [s["label"] for s in samples]
        selected_label = st.sidebar.selectbox("Choose a sample", labels)
        if st.sidebar.button("Load sample", use_container_width=True):
            chosen = next(s for s in samples if s["label"] == selected_label)
            st.session_state["input_title"] = chosen["title"]
            st.session_state["input_summary"] = chosen["summary"]
            st.session_state["input_link"] = chosen["link"]
            st.session_state["input_source"] = chosen["source"]

    st.sidebar.divider()
    st.sidebar.subheader("RSS News Feeds")
    if st.sidebar.button("Fetch RSS headlines", use_container_width=True):
        with st.sidebar.spinner("Fetching RSS feeds..."):
            try:
                st.session_state["rss_headlines"] = ingest_rss_headlines(
                    _REPO_ROOT / settings.feeds_path,
                    limit_per_feed=5,
                    settings=settings,
                )
            except Exception:
                logger.exception("RSS feed ingestion failed.")
                st.sidebar.error(
                    "RSS fetch failed. Check feed configuration or network logs."
                )

    rss_items = st.session_state.get("rss_headlines") or []
    if rss_items:
        titles = [f"[{h.source}] {h.title}" for h in rss_items]
        picked = st.sidebar.selectbox("RSS headlines", titles)
        if st.sidebar.button("Use selected RSS headline", use_container_width=True):
            idx = titles.index(picked)
            headline = rss_items[idx]
            st.session_state["input_title"] = headline.title
            st.session_state["input_summary"] = headline.summary or ""
            st.session_state["input_link"] = headline.link or ""
            st.session_state["input_source"] = headline.source


def _render_decision(decision: Decision, row_id: int | None) -> None:
    if decision.status == "signal":
        st.success(
            f"**SIMULATED PAPER-TRADE SIGNAL ({decision.paper_action})** — "
            f"{decision.reason_text}"
        )
        st.caption(_SIMULATION_DISCLAIMER)
    else:
        st.warning(
            f"**HELD ({decision.reason_code})** — {decision.reason_text}"
        )

    verdict = decision.verdict
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Outcome", verdict.outcome if verdict else "unresolved")
    c2.metric(
        "Ticker",
        f"{verdict.exchange}:{verdict.ticker}"
        if verdict and verdict.ticker and verdict.exchange
        else (verdict.ticker if verdict and verdict.ticker else "-"),
    )
    c3.metric(
        "Confidence",
        f"{verdict.confidence:.2f}" if verdict else "-",
    )
    c4.metric(
        "Latency",
        f"{decision.latency_ms} ms" + (f" (ID #{row_id})" if row_id else ""),
    )

    if verdict:
        st.markdown(f"**Company:** {verdict.company_name or '-'}")
        st.markdown(f"**Rationale:** {verdict.rationale}")
        if verdict.evidence_urls:
            st.markdown("**Evidence URLs:**")
            for url in verdict.evidence_urls:
                st.markdown(f"- {url}")

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Extraction")
        if decision.extraction:
            st.json(decision.extraction.model_dump(mode="json"))
        else:
            st.caption("No extraction recorded.")

        st.subheader("Independent Review")
        if decision.review:
            st.json(decision.review.model_dump(mode="json"))
        else:
            st.caption("No review recorded.")

    with col_right:
        st.subheader("Sentiment Voting")
        if decision.vote:
            st.markdown(
                f"**Label:** `{decision.vote.label or 'none'}` "
                f"({decision.vote.agree}/{decision.vote.total} agreed)"
            )
            st.json(decision.vote.model_dump(mode="json"))
        else:
            st.caption("No vote recorded.")

    st.subheader(f"Tool Calls ({len(decision.tool_calls)})")
    if decision.tool_calls:
        st.dataframe(
            [tc.model_dump(mode="json") for tc in decision.tool_calls],
            use_container_width=True,
        )
    else:
        st.caption("No tools were called.")


def main() -> None:
    st.set_page_config(
        page_title="HeadlineGuard — Autonomous Financial News Verifier",
        layout="wide",
    )

    settings = get_settings()
    _render_sidebar(settings)

    st.title("HeadlineGuard Agent")
    st.caption(
        "Verify which listed Indian company a headline truly concerns before logging a simulated signal."
    )
    st.info(_SIMULATION_DISCLAIMER)

    with st.form("analyze_form"):
        title = st.text_input(
            "Headline",
            key="input_title",
            placeholder="e.g., Infosys wins major cloud transformation contract",
        )
        summary = st.text_area(
            "Summary (optional)",
            key="input_summary",
            height=90,
        )
        c1, c2 = st.columns(2)
        link = c1.text_input("Article URL (optional)", key="input_link")
        source = c2.text_input(
            "Source",
            value=st.session_state.get("input_source", "manual"),
            key="input_source",
        )
        submitted = st.form_submit_button("Run HeadlineGuard", type="primary")

    if submitted:
        if not title.strip():
            st.error("Please enter a headline to analyze.")
            return

        headline = make_headline(
            title=title.strip(),
            summary=summary.strip() or None,
            link=link.strip() or None,
            source=source.strip() or "manual",
        )

        trace_lines: list[str] = []
        with st.status("Running HeadlineGuard investigation...", expanded=True) as status_box:
            log_area = st.empty()

            def on_event(event: Event) -> None:
                trace_lines.append(format_event_line(event))
                log_area.markdown("\n".join(f"- {line}" for line in trace_lines))

            try:
                decision, row_id = analyze_headline(
                    headline,
                    settings=settings,
                    on_event=on_event,
                    save=True,
                )
                status_box.update(
                    label=f"Completed: {decision.status.upper()} ({decision.reason_code})",
                    state="complete",
                )
            except Exception:
                logger.exception("Headline investigation failed.")
                status_box.update(label="Investigation failed", state="error")
                st.error(
                    "Investigation failed due to an internal error. Check application logs for details."
                )
                return

        st.session_state["last_decision"] = decision
        st.session_state["last_row_id"] = row_id

    if "last_decision" in st.session_state:
        st.divider()
        _render_decision(
            st.session_state["last_decision"],
            st.session_state.get("last_row_id"),
        )


if __name__ == "__main__":
    main()
