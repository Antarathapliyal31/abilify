from typing import TypedDict, Annotated,List
from langgraph.graph.message import add_messages
class AbilifyState(TypedDict):
    query:str
    original_query:str
    messages:Annotated[list,add_messages]
    retrieved_context:str
    current_answer:str
    eval_result:str
    final_answer:str
    retry_count:int
    next:str
    previous_agent: str
    # Evaluator feedback for retries: why the last answer failed, and what
    # was missing (used to widen retrieval on the retry). Reset per question.
    eval_feedback: str
    eval_missing_info: str
