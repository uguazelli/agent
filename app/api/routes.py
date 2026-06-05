from fastapi import APIRouter

from app.agents.integration_agent import run_agent
from app.schemas.chat import ChatRequest, ChatResponse

router = APIRouter()


@router.get("/")
@router.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    answer = run_agent(request.message, request.thread_id)
    return ChatResponse(answer=answer, thread_id=request.thread_id)
