import uuid
from typing import Annotated, List, Literal, Optional, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str
    thread_id: str = Field(default_factory=lambda: str(uuid.uuid4()))


class ChatResponse(BaseModel):
    answer: str
    thread_id: str


class IntegrationAnalysis(BaseModel):
    systems_detected: List[str] = Field(default_factory=list)
    likely_goal: str
    missing_info: List[str] = Field(default_factory=list)
    recommended_questions: List[str] = Field(default_factory=list)
    complexity: Literal["low", "medium", "high"]


class AgentState(TypedDict):
    # add_messages reducer appends instead of overwriting — history accumulates across turns
    messages: Annotated[list[BaseMessage], add_messages]
    message: str
    systems: List[str]
    missing_info: List[str]
    analysis: Optional[IntegrationAnalysis]
    answer: Optional[str]
