from typing import List, Literal, Optional, TypedDict

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    answer: str


class IntegrationAnalysis(BaseModel):
    systems_detected: List[str] = Field(default_factory=list)
    likely_goal: str
    missing_info: List[str] = Field(default_factory=list)
    recommended_questions: List[str] = Field(default_factory=list)
    complexity: Literal["low", "medium", "high"]


class AgentState(TypedDict):
    message: str
    systems: List[str]
    missing_info: List[str]
    analysis: Optional[IntegrationAnalysis]
    answer: Optional[str]
