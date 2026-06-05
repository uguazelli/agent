from fastapi import APIRouter

from app.agents.integration_agent import run_agent
from app.agents.tools_agent import run_tools_agent
from app.schemas.chat import ChatRequest, ChatResponse

router = APIRouter()


@router.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


# Graph agent: you define the flow manually with nodes and edges
@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    answer = run_agent(request.message, request.thread_id)
    return ChatResponse(answer=answer, thread_id=request.thread_id)


# ReAct agent: the LLM decides which tools to call and when to stop
@router.post("/tools-chat", response_model=ChatResponse)
def tools_chat(request: ChatRequest) -> ChatResponse:
    answer = run_tools_agent(request.message, request.thread_id)
    return ChatResponse(answer=answer, thread_id=request.thread_id)
