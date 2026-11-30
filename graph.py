import json
import logging
import os
import re

from langgraph.graph import END, StateGraph
from langfuse import get_client, observe
from langgraph.checkpoint.memory import MemorySaver

from state import AbilifyState
from agents.clinical_agent import executor as clinical_agent
from agents.drug_interaction_agent import executor as drug_interaction_agent
from agents.safety_agent import executor as safety_agent
from agents.evaluation_agent import evaluate
from llm.llm import llm
from retrieval import attach_parent_context, hybrid_search_rerank
from redaction import redact

logger = logging.getLogger(__name__)

# Make each specialist executor also return its tool calls and their results,
# so text the agent fetched itself (rag_search, PubMed) can be passed to the
# evaluator. Set here so the agent files don't need to change.
for _executor in (clinical_agent, drug_interaction_agent, safety_agent):
    _executor.return_intermediate_steps = True


def _as_text(output) -> str:
    """Normalize AgentExecutor output across providers.

    - OpenAI function-calling returns a plain str
    - Anthropic/Bedrock tool_use returns a list of content blocks like
      [{"type": "text", "text": "..."}, ...]
    """
    if isinstance(output, str):
        return output
    if isinstance(output, list):
        parts = []
        for block in output:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts)
    return str(output)


_PLACEHOLDER_RE = re.compile(r"<[A-Z_]+>")


def _strip_placeholders(text: str) -> str:
    """Drop `<PERSON>`-style redaction tokens so the scope-checker LLM sees
    only the semantic question. Specialists still get the full redacted
    text (placeholders preserve structure for retrieval queries)."""
    cleaned = _PLACEHOLDER_RE.sub("", text)
    return re.sub(r"\s{2,}", " ", cleaned).strip()



def _field(text: str | None, name: str) -> str:
    """Pull `NAME: value` out of an evaluator check's response ('' if absent)."""
    if not text:
        return ""
    for line in text.splitlines():
        line = line.strip()
        if line.upper().startswith(name.upper() + ":"):
            value = line.split(":", 1)[1].strip()
            return "" if value.upper() in {"NONE", "N/A", ""} else value
    return ""


def _score(text: str | None) -> float:
    try:
        return float(_field(text, "SCORE"))
    except ValueError:
        return 0.0


def _build_eval_feedback(verdict: dict) -> tuple[str, str]:
    """Turn evaluate()'s raw check outputs into (feedback, missing_info).

    Uses the same pass/fail rules as evaluate() so the feedback names exactly
    the checks that failed.
    """
    parts: list[str] = []
    missing: list[str] = []

    f = verdict.get("faithfulness")
    if f and _score(f) < 0.5:
        msg = f"Faithfulness failed: {_field(f, 'REASON')}"
        claims = _field(f, "UNFAITHFUL_CLAIMS")
        if claims:
            msg += f" Unsupported claims: {claims}"
        parts.append(msg.strip())

    c = verdict.get("completeness")
    if c and _score(c) < 0.5:
        info = _field(c, "MISSING_INFO")
        msg = f"Completeness failed: {_field(c, 'REASON')}"
        if info:
            msg += f" Missing: {info}"
            missing.append(info)
        parts.append(msg.strip())

    d = verdict.get("disclaimer")
    if d and "PRESENT" not in d.upper():
        parts.append(
            "Medical disclaimer missing: end the answer with 'Consult a qualified "
            "medical professional before making treatment decisions.'"
        )

    s = verdict.get("citation")
    if s and ("NOT_CITED" in s.upper() or "CITED" not in s.upper()):
        parts.append(
            "Source citations missing: tag every factual claim with "
            "[Source: FDA Label] or [Source: PubMed PMID]."
        )

    if not parts:  # INSUFFICIENT but no single check clearly failed
        parts.append(
            "Answer judged insufficient. "
            + " ".join(x for x in (_field(f, "REASON"), _field(c, "REASON")) if x)
        )
    return " ".join(parts).strip(), "; ".join(missing)


def _merge_context(previous: str, new_results) -> str:
    """Append parent chunks from a retry search that aren't already in context."""
    merged = previous or ""
    for doc in new_results:
        piece = attach_parent_context([doc])
        if piece and piece not in merged:
            merged = f"{merged}\n\n{piece}" if merged else piece
    return merged


_MAX_TOOL_CHARS = 8000  # cap per tool result (PubMed full texts can be huge)


def _with_tool_context(context: str, response: dict) -> str:
    """Add what the agent fetched with its own tools to the retrieved context.

    The evaluator checks faithfulness against state["retrieved_context"]. If the
    agent found the answer through its own rag_search / PubMed calls, that text
    must be in the context too, or correct answers get rejected as unsupported.
    """
    merged = context or ""
    for step in response.get("intermediate_steps") or []:
        try:
            action, observation = step
        except (TypeError, ValueError):
            continue
        text = observation if isinstance(observation, str) else _as_text(observation)
        text = (text or "").strip()[:_MAX_TOOL_CHARS]
        if not text or text in merged:
            continue
        tool = getattr(action, "tool", "tool")
        block = f"[Retrieved by the agent via {tool}]\n{text}"
        merged = f"{merged}\n\n{block}" if merged else block
    return merged


def _prepare_specialist_input(state: AbilifyState) -> tuple[str, str]:
    """Return (agent_query, retrieved_context) for a specialist node.

    First attempt: plain retrieval on the query. Retry (eval_feedback set):
    re-retrieve with the query plus what the evaluator said was missing, merge
    that with the previous context, and tell the agent why it was rejected.
    state["query"] itself is never changed, so the evaluator still judges the
    answer against the original question.
    """
    query = state["query"]
    feedback = state.get("eval_feedback") or ""
    if not feedback:
        results = hybrid_search_rerank(query)
        return query, attach_parent_context(results)

    missing = state.get("eval_missing_info") or ""
    retrieval_query = f"{query} {missing}".strip()
    results = hybrid_search_rerank(retrieval_query)
    context = _merge_context(state.get("retrieved_context", ""), results)
    agent_query = (
        f"{query}\n\nYour previous answer was rejected because: {feedback} "
        "Fix this in your new answer, using the FDA label context provided."
    )
    return agent_query, context


# capture_input/output=False: this is the only node that sees raw text, so it
# must not be recorded by Langfuse. Every later node only sees redacted text.
@observe(capture_input=False, capture_output=False)
def redact_pii(state: AbilifyState) -> dict:
    """Redact PII from the user query before any LLM or trace sees it.

    The raw text is deliberately NOT stored in graph state: state is passed
    to every node (and recorded in Langfuse traces) and kept by the
    checkpointer, so only the redacted query lives there. The UI keeps the
    original question itself for display.
    """
    raw = state["query"]
    cleaned = redact(raw)
    # The checkpointer keeps state across turns in a thread, so reset the
    # per-question fields here; otherwise retries/feedback leak between questions.
    return {
        "query": cleaned,
        "retry_count": 0,
        "eval_feedback": "",
        "eval_missing_info": "",
        "eval_result": "",
        "final_answer": "",
    }

@observe()
def question_checking(state: AbilifyState) -> dict:
    cleaned = _strip_placeholders(state["query"])
    prompt = f"""You are a scope classifier for an Abilify (aripiprazole) clinical Q&A system.

Decide whether the user is asking a question about Abilify or aripiprazole —
its uses, side effects, dosing, drug interactions, warnings, pregnancy,
pediatric use, overdose, or related clinical topics. Personal details
(names, dates, patient info) are not relevant to this decision; focus on
the medical question itself.

Examples:
- "What are the side effects of Abilify?" -> valid
- "Can Abilify be taken with Prozac?" -> valid
- "Is Abilify safe during pregnancy?" -> valid
- "DOB 1985, is Abilify safe?" -> valid
- "What is the weather in NJ?" -> invalid
- "Write me a Python function to sort a list." -> invalid

Return exactly one word: valid or invalid.

<query>{cleaned}</query>"""
    response = llm.invoke(prompt)
    text = response.content.strip().lower() if isinstance(response.content, str) else str(response.content).lower()
    if "invalid" in text:
        return {"next": "invalid"}
    if "valid" in text:
        return {"next": "valid"}
    logger.warning("question_checking returned unparseable: %r; defaulting to invalid", text[:80])
    return {"next": "invalid"}

@observe()
def agent_decision(state: AbilifyState) -> dict:
    prompt = f"""You are a routing agent for an Abilify clinical Q&A system.

    Based on the user query decide which specialist agent should handle it.

    Available agents:
    - clinical_agent: handles general Abilify information, 
    side effects, dosage, how it works, clinical trials
    
    - drug_interaction_agent: handles questions about combining 
    Abilify with other medications, drug interactions
    
    - safety_agent: handles warnings, overdose, black box warnings,
    special populations like pregnant women, elderly, children

    Query: {state["query"]}

    Return ONLY one of these exact words with no punctuation:
    clinical_agent
    drug_interaction_agent
    safety_agent"""

    response = llm.invoke(prompt)
    content = response.content.strip()

    if "clinical_agent" in content:
        return {"next": "clinical_agent"}
    elif "drug_interaction_agent" in content:
        return {"next": "drug_interaction_agent"}
    elif "safety_agent" in content:
        return {"next": "safety_agent"}
    else:
        return {"next": "clinical_agent"}

@observe()
def clinical__agent(state: AbilifyState) -> dict:
    agent_query, retrieved_context = _prepare_specialist_input(state)

    response = clinical_agent.invoke({
        "query": agent_query,
        "retrieved_context": retrieved_context
    })
    output = _as_text(response["output"])
    retrieved_context = _with_tool_context(retrieved_context, response)

    try:
        start = output.find("{")
        end = output.rfind("}") + 1
        json_str = output[start:end]
        result = json.loads(json_str, strict=False)

        if result.get("found_info") == False:
            return {
                "next": "Unsatisfied",
                "current_answer": result["answer"],
                "previous_agent": "clinical_agent",
                "retrieved_context": retrieved_context,
            }
        return {
            "next": "Satisfied",
            "current_answer": result["answer"],
            "previous_agent": "clinical_agent",
            "retrieved_context": retrieved_context,
        }
    except (json.JSONDecodeError, KeyError, ValueError) as e:
        logger.warning("clinical_agent output not parseable (%s); using raw text", type(e).__name__)
        return {
            "next": "Satisfied",
            "current_answer": output,
            "previous_agent": "clinical_agent",
            "retrieved_context": retrieved_context,
        }

@observe()
def drug_interaction__agent(state: AbilifyState) -> dict:
    agent_query, retrieved_context = _prepare_specialist_input(state)
    response = drug_interaction_agent.invoke({
        "query": agent_query,
        "retrieved_context": retrieved_context,
    })
    output = _as_text(response["output"])
    retrieved_context = _with_tool_context(retrieved_context, response)
    try:
        start = output.find("{")
        end = output.rfind("}") + 1
        json_str = output[start:end]
        result = json.loads(json_str, strict=False)
        if result.get("found_info") == False:
            return {
                "next": "Unsatisfied",
                "current_answer": result["answer"],
                "previous_agent": "drug_interaction_agent",
                "retrieved_context": retrieved_context,
            }
        return {
            "next": "Satisfied",
            "current_answer": result["answer"],
            "previous_agent": "drug_interaction_agent",
            "retrieved_context": retrieved_context,
        }
    except (json.JSONDecodeError, KeyError, ValueError) as e:
        logger.warning("drug_interaction_agent output not parseable (%s); using raw text", type(e).__name__)
        return {
            "next": "Satisfied",
            "current_answer": output,
            "previous_agent": "drug_interaction_agent",
            "retrieved_context": retrieved_context,
        }

@observe()
def safety__agent(state: AbilifyState) -> dict:
    agent_query, retrieved_context = _prepare_specialist_input(state)
    response = safety_agent.invoke({
        "query": agent_query,
        "retrieved_context": retrieved_context,
    })
    output = _as_text(response["output"])
    retrieved_context = _with_tool_context(retrieved_context, response)
    try:
        start = output.find("{")
        end = output.rfind("}") + 1
        json_str = output[start:end]
        result = json.loads(json_str, strict=False)
        if result.get("found_info") == False:
            return {
                "next": "Unsatisfied",
                "current_answer": result["answer"],
                "previous_agent": "safety_agent",
                "retrieved_context": retrieved_context,
            }
        return {
            "next": "Satisfied",
            "current_answer": result["answer"],
            "previous_agent": "safety_agent",
            "retrieved_context": retrieved_context,
        }
    except (json.JSONDecodeError, KeyError, ValueError) as e:
        logger.warning("safety_agent output not parseable (%s); using raw text", type(e).__name__)
        return {
            "next": "Satisfied",
            "current_answer": output,
            "previous_agent": "safety_agent",
            "retrieved_context": retrieved_context,
        }


def _record_eval_scores(verdict: dict) -> None:
    """Send each evaluator check to Langfuse as a score on this evaluation step,
    so they can be charted and filtered instead of sitting in the output text."""
    try:
        lf = get_client()
        for name in ("faithfulness", "completeness"):
            text = verdict.get(name)
            if text:  # completeness is skipped when faithfulness short-circuits
                lf.score_current_span(name=name, value=_score(text), data_type="NUMERIC",
                                      comment=_field(text, "REASON")[:500] or None)
        d = verdict.get("disclaimer")
        if d:
            lf.score_current_span(name="disclaimer_present", data_type="BOOLEAN",
                                  value=1 if "PRESENT" in d.upper() else 0)
        c = verdict.get("citation")
        if c:
            cited = "CITED" in c.upper() and "NOT_CITED" not in c.upper()
            lf.score_current_span(name="sources_cited", value=1 if cited else 0, data_type="BOOLEAN")
        lf.score_current_span(name="eval_sufficient", data_type="BOOLEAN",
                              value=1 if verdict.get("verdict") == "SUFFICIENT" else 0)
    except Exception as e:  # observability must never break the answer
        logger.debug("could not record evaluator scores: %s", e)


def _record_final_verdict(verified: bool, attempts: int) -> None:
    """Trace-level outcome for the whole question: verified or not, and how many drafts it took."""
    try:
        lf = get_client()
        lf.score_current_trace(name="answer_verified", value=1 if verified else 0, data_type="BOOLEAN")
        lf.score_current_trace(name="draft_attempts", value=attempts, data_type="NUMERIC")
    except Exception as e:
        logger.debug("could not record final verdict: %s", e)


@observe()
def evaluation__agent(state: AbilifyState) -> dict:
    verdict = evaluate(
        question=state["query"],
        answer=state["current_answer"],
        context=state.get("retrieved_context", ""),
    )
    _record_eval_scores(verdict)
    if verdict["verdict"] == "SUFFICIENT":
        _record_final_verdict(True, state.get("retry_count", 0) + 1)
        return {
            "eval_result": "Satisfied",
            "final_answer": state["current_answer"],
            "retry_count": state.get("retry_count", 0),
            "eval_feedback": "",
            "eval_missing_info": "",
        }
    retry_count = state.get("retry_count", 0) + 1
    feedback, missing_info = _build_eval_feedback(verdict)
    logger.info("evaluation insufficient (attempt %d): %s", retry_count, feedback)
    result = {
        "eval_result": "Unsatisfied",
        "retry_count": retry_count,
        "eval_feedback": feedback,
        "eval_missing_info": missing_info,
    }
    if retry_count >= 2:
        _record_final_verdict(False, retry_count)
        result["final_answer"] = state.get(
            "current_answer",
            "I could not find sufficient information. Please consult your doctor.",
        )
    return result
@observe()
def route_after_evaluation(state: AbilifyState) -> str:
    if state.get("eval_result") == "Satisfied":
        return "END"
    if state.get("retry_count", 0) >= 2:
        return "END"
    return state["previous_agent"]

def supervisor_agent(state: AbilifyState) -> dict:
    return {
        "final_answer": "I don't have enough information for this query. Please consult a medical professional or your doctor for more information."
    }

# Build graph
graph = StateGraph(AbilifyState)

graph.add_node("redact_pii", redact_pii)
graph.add_node("question_checking", question_checking)
graph.add_node("agent_decision", agent_decision)
graph.add_node("supervisor_agent", supervisor_agent)
graph.add_node("clinical_agent", clinical__agent)
graph.add_node("drug_interaction_agent", drug_interaction__agent)
graph.add_node("safety_agent", safety__agent)
graph.add_node("evaluation_agent", evaluation__agent)


graph.set_entry_point("redact_pii")

graph.add_edge("redact_pii", "question_checking")

graph.add_conditional_edges(
    "question_checking",
    lambda state: state["next"],
    {"valid": "agent_decision", "invalid": "supervisor_agent"}
)

graph.add_conditional_edges(
    "agent_decision",
    lambda state: state["next"],
    {
        "clinical_agent": "clinical_agent",
        "drug_interaction_agent": "drug_interaction_agent",
        "safety_agent": "safety_agent"
    }
)

graph.add_conditional_edges(
    "clinical_agent",
    lambda state: state["next"],
    {"Satisfied": "evaluation_agent", "Unsatisfied": "supervisor_agent"}
)

graph.add_conditional_edges(
    "drug_interaction_agent",
    lambda state: state["next"],
    {"Satisfied": "evaluation_agent", "Unsatisfied": "supervisor_agent"}
)

graph.add_conditional_edges(
    "safety_agent",
    lambda state: state["next"],
    {"Satisfied": "evaluation_agent", "Unsatisfied": "supervisor_agent"}
)

graph.add_edge("supervisor_agent", END)

graph.add_conditional_edges(
    "evaluation_agent",
    route_after_evaluation,
    {
        "END": END,
        "clinical_agent": "clinical_agent",
        "drug_interaction_agent": "drug_interaction_agent",
        "safety_agent": "safety_agent"
    }
)

memory = MemorySaver()
app = graph.compile(checkpointer=memory)
