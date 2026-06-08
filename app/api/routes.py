import uuid
from fastapi import APIRouter
from pydantic import BaseModel, Field

from app.agents.workflow_python_routing import run_traditional_agent
from app.agents.workflow_llm_routing import run_hybrid_agent
from app.agents.agent_react import run_pure_agent
from app.agents.agent_human_in_the_loop import run_human_in_the_loop_agent


class ApiRequest(BaseModel):
    message: str
    thread_id: str = Field(default_factory=lambda: str(uuid.uuid4()))


class ApiResponse(BaseModel):
    answer: str
    thread_id: str


router = APIRouter()


@router.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


# You control the entire flow. Python if/else decides every route.
# The LLM is only called to generate content, never to make decisions.
@router.post("/traditional", response_model=ApiResponse)
def traditional(request: ApiRequest) -> ApiResponse:
    answer = run_traditional_agent(request.message, request.thread_id)
    return ApiResponse(answer=answer, thread_id=request.thread_id)


# The LLM controls the entire flow. You give it tools and a goal.
# No graph, no routing functions — the LLM decides what to call and when to stop.
@router.post("/pure-agent", response_model=ApiResponse)
def pure_agent(request: ApiRequest) -> ApiResponse:
    answer = run_pure_agent(request.message, request.thread_id)
    return ApiResponse(answer=answer, thread_id=request.thread_id)


# You define the graph structure. The LLM decides which edge to take at each junction.
# Most common production pattern.
@router.post("/hybrid", response_model=ApiResponse)
def hybrid(request: ApiRequest) -> ApiResponse:
    answer = run_hybrid_agent(request.message, request.thread_id)
    return ApiResponse(answer=answer, thread_id=request.thread_id)


# The agent can pause mid-run and ask the user for missing information.
# Send the same thread_id with your answer and the agent resumes from where it paused.
# Response includes a "status" field: "done" or "waiting_for_user".
@router.post("/human-in-the-loop")
def human_in_the_loop(request: ApiRequest) -> dict:
    result = run_human_in_the_loop_agent(request.message, request.thread_id)
    result["thread_id"] = request.thread_id
    return result
