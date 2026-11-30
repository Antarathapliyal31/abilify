import logging
import os

from dotenv import load_dotenv
from langchain_aws import ChatBedrock

load_dotenv()

# Configurable via .env — pick a Bedrock model + region without code changes.
BEDROCK_MODEL_ID = os.getenv(
    "BEDROCK_MODEL_ID", "us.anthropic.claude-haiku-4-5-20251001-v1:0"
)
BEDROCK_REGION = os.getenv("BEDROCK_REGION", "us-east-1")



def _langfuse_callbacks() -> list:
    """Record every Bedrock call in Langfuse as a "generation" (model, input and
    output tokens -> cost). Attached to the shared llm, so it covers the scope
    check, routing, the specialist agents and every evaluator check. Prompts are
    built from the already-redacted query, so no raw PII is recorded.
    Observability must never break the app, so any failure just disables it."""
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        return []
    try:
        from langfuse.langchain import CallbackHandler

        return [CallbackHandler()]
    except Exception as e:  # e.g. the `langchain` package isn't installed
        logging.getLogger(__name__).warning("Langfuse LLM tracing disabled: %s", e)
        return []


llm = ChatBedrock(
    model_id=BEDROCK_MODEL_ID,
    region_name=BEDROCK_REGION,
    callbacks=_langfuse_callbacks(),
)
