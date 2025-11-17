from typing import Literal
from langgraph.graph import StateGraph, END
from langgraph.types import StateSnapshot, StateUpdate
from pydantic import BaseModel

from .rag_pipeline import RAGEngine

class AgentState(BaseModel):
    mode: Literal["qa", "notes", "questions", "answers", "mindmap", "flowchart"]
    query: str
    result: str | None = None

rag = RAGEngine()

def decide_task(state: AgentState) -> AgentState:
    return state

def execute_task(state: AgentState) -> AgentState:
    if state.mode == "qa":
        result = rag.answer(state.query)
    else:
        result = rag.generate(state.query, mode=state.mode)
    state.result = result
    return state

builder = StateGraph(AgentState)
builder.add_node("decide", decide_task)
builder.add_node("execute", execute_task)

builder.set_entry_point("decide")
builder.add_edge("decide", "execute")
builder.add_edge("execute", END)

agent_app = builder.compile()
