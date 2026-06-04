# LangChain Agent Learning

Simple project scaffold for learning how to build Gemini-powered LangChain agents behind a FastAPI API.

## Setup

```bash
uv sync
cp .env.example .env
uv run uvicorn app.main:app --reload
```

Add your Gemini API key to `.env`:

```bash
GOOGLE_API_KEY=your_key_here
```
