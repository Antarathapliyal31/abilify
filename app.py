"""Streamlit frontend for the Abilify Q&A system.

Run with:
    streamlit run app.py

Shows the original question, the redacted version Presidio produced, the
routed agent, and the final answer. Keeps the LangGraph thread_id across
turns within a single Streamlit session so the checkpointer can see history.
"""
import os
import time
import uuid
from contextlib import ExitStack

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Abilify Clinical Q&A", page_icon=None, layout="centered")
st.title("Abilify Clinical Q&A")
st.caption(
    "Agentic RAG over the Abilify FDA label with a PubMed fallback. "
    "Patient PII is redacted before any LLM sees the query."
)


@st.cache_resource(show_spinner="Loading retrieval index...")
def _bootstrap():
    """One-time startup: build/load the vectorstore and compile the graph."""
    from retrieval import initialize_retrieval
    from graph import app
    from redaction import redact

    initialize_retrieval()
    return app, redact


app, redact = _bootstrap()

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "history" not in st.session_state:
    st.session_state.history = []  # (question, answer) pairs shown in the UI for this thread

if st.session_state.history:
    st.markdown("**Earlier in this conversation**")
    for i, (q, ans) in enumerate(st.session_state.history, start=1):
        with st.expander(f"Q{i}: {q[:90]}{'…' if len(q) > 90 else ''}"):
            st.markdown(ans)
    st.caption("Follow-up questions can refer to these earlier answers.")

question = st.text_area(
    "Ask a question about Abilify (aripiprazole):",
    height=120,
    placeholder="e.g. What are the common side effects of Abilify in adults?",
)

col1, col2 = st.columns([1, 1])
with col1:
    submit = st.button("Ask", type="primary", use_container_width=True)
with col2:
    if st.button("New thread", use_container_width=True):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.history = []
        st.rerun()


def _langfuse_question_trace(stack: ExitStack, thread_id: str):
    """Group all steps of one question into a single Langfuse trace, and all
    questions of a thread into one session. Nothing raw is recorded: the trace
    input is set later to the redacted query. Returns None if Langfuse is off."""
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        return None
    try:
        from langfuse import get_client, propagate_attributes

        lf = get_client()
        stack.enter_context(lf.start_as_current_observation(name="abilify_question", as_type="span"))
        stack.enter_context(propagate_attributes(session_id=thread_id, trace_name="abilify_question"))
        return lf
    except Exception:
        return None


SPECIALISTS = {"clinical_agent", "drug_interaction_agent", "safety_agent"}


def _short(text: str, limit: int = 160) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "\u2026"


def describe_step(node: str, update: dict, is_retry: bool = False, question: str = "") -> str | None:
    """Turn one LangGraph node update into a short, human-readable step line."""
    if node == "redact_pii":
        if update.get("query") != question:
            return "PII redacted locally (Presidio) before any LLM call"
        return "PII check: nothing to redact"
    if node == "rewrite_followup":
        if update.get("query"):
            return f"Follow-up rewritten as a standalone question: \u201c{_short(update['query'], 140)}\u201d"
        return None
    if node == "record_turn":
        return None
    if node == "crisis_check":
        if update.get("next") == "crisis":
            return "Crisis check: emergency detected, showing emergency contacts instead of an answer"
        return "Crisis check: no emergency detected"
    if node == "question_checking":
        if update.get("next") == "valid":
            return "Scope check: question is about Abilify"
        return "Scope check: out of scope"
    if node == "agent_decision":
        return f"Routed to **{update.get('next')}**"
    if node in SPECIALISTS:
        if update.get("next") == "Unsatisfied":
            return f"{node}: no information found in FDA label / PubMed"
        if is_retry:
            return f"{node}: re-searched with evaluator feedback and redrafted"
        return f"{node}: answer drafted from FDA label / PubMed"
    if node == "evaluation_agent":
        retries = update.get("retry_count", 0)
        if update.get("eval_result") == "Satisfied":
            return "Evaluation agent: answer verified (faithfulness, completeness, disclaimer, citations)"
        reason = _short(update.get("eval_feedback", ""))
        if "final_answer" in update:
            return f"Evaluation agent: still insufficient after {retries} attempts \u2014 {reason}"
        return f"Evaluation agent: insufficient \u2014 {reason} \u2014 retrying"
    if node == "supervisor_agent":
        return "Supervisor: returned the safe fallback reply"
    return None


if submit and question.strip():
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    steps: list[str] = []
    drafted_by: set[str] = set()
    answered_by_supervisor = False
    crisis_detected = False
    redacted_query = None
    t0 = time.perf_counter()

    trace_stack = ExitStack()
    lf = _langfuse_question_trace(trace_stack, st.session_state.thread_id)
    with trace_stack, st.status("Running the agent pipeline...", expanded=True) as status:
        try:
            # stream_mode="updates" yields {node_name: state_update} as each
            # graph node finishes, so steps appear live instead of one spinner.
            for chunk in app.stream({"query": question}, config=config, stream_mode="updates"):
                for node, update in chunk.items():
                    if not isinstance(update, dict):
                        continue
                    if node == "redact_pii":
                        redacted_query = update.get("query")
                    line = describe_step(node, update, is_retry=node in drafted_by, question=question)
                    if node in SPECIALISTS:
                        drafted_by.add(node)
                    if node == "supervisor_agent":
                        answered_by_supervisor = True
                    if node == "crisis_check" and update.get("next") == "crisis":
                        crisis_detected = True
                    if line:
                        elapsed = time.perf_counter() - t0
                        steps.append(f"{line} ({elapsed:.1f}s)")
                        status.write(f"\u2713 {line}  `{elapsed:.1f}s`")
        except Exception as e:
            status.update(label="Pipeline failed", state="error", expanded=True)
            st.error(f"{type(e).__name__}: {e}")
            st.stop()
        if lf is not None:
            try:  # redacted query + final answer only; never the raw question
                final_state = app.get_state(config).values
                lf.set_current_trace_io(
                    input=redacted_query,
                    output=final_state.get("final_answer") or final_state.get("current_answer"),
                )
            except Exception:
                pass
        status.update(
            label=f"Done in {time.perf_counter() - t0:.1f}s",
            state="complete",
            expanded=True,
        )

    result = app.get_state(config).values

    if redacted_query and redacted_query != question:
        with st.expander("Redacted query (what the LLM sees)", expanded=True):
            st.code(redacted_query)

    st.subheader("Answer")
    if result.get("eval_result") == "Unsatisfied" and not answered_by_supervisor:
        st.warning(
            "\u26a0\ufe0f **This answer could not be verified.** "
            f"The evaluation agent flagged: {result.get('eval_feedback') or 'insufficient answer'}"
        )
    final = result.get("final_answer") or result.get("current_answer") or ""
    if crisis_detected:
        st.error(final)
    else:
        st.markdown(final)
    # Show the REDACTED question in the history, so names, SSNs, phone numbers and
    # emails typed earlier don't stay on screen (and in session memory).
    st.session_state.history.append((redacted_query or question, final))

    with st.expander("Debug"):
        st.json({
            "thread_id": st.session_state.thread_id,
            "previous_agent": result.get("previous_agent"),
            "eval_result": result.get("eval_result"),
            "retry_count": result.get("retry_count"),
            "eval_feedback": result.get("eval_feedback"),
            "redacted_query": redacted_query,
            # set only when a follow-up was rewritten using earlier turns
            "standalone_query": result.get("query") if result.get("query") != redacted_query else None,
            "original_query": question,  # kept in the UI only, never in graph state
            "steps": steps,
        })
