from dotenv import load_dotenv
load_dotenv()  # must run before any agent import — agents init the LLM at module level

from fastapi import FastAPI

from agents.api.routes import router

app = FastAPI(title="LangChain Agent Learning")

app.include_router(router)
