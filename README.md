# Agent Learning Project

A hands-on project for learning how to build AI agents — from pure Python workflows to LLM-powered ReAct loops, human-in-the-loop patterns, security vulnerabilities, and MCP servers.

---

## Setup

```bash
uv sync
cp .env.example .env
```

Add your keys to `.env`:

```
GOOGLE_API_KEY=your_gemini_key_here
```

---

## Running

**Locally:**
```bash
uv run python -m uvicorn app.main:app
```

**With Docker Compose:**
```bash
docker network create veridata.network   # only needed the first time
docker compose up --build
```

API docs: http://127.0.0.1:8000/docs

---

## Agents (`app/agents/`)

**traditional.py** — `POST /traditional`
Pure Python routing, no LLM decisions. Uses fuzzy matching to identify systems.

**workflow_llm_routing.py** — `POST /workflow`
LangGraph graph where the LLM supervisor decides which route to take at each step.

**agent_tools.py** — `POST /agent-tools`
Pure ReAct loop via `create_react_agent`. The framework runs the while loop internally.

**agent_web_search.py** — `POST /agent-web-search`
Single-tool agent that searches the web for up-to-date information.

**agent_human_in_the_loop.py** — `POST /human-in-the-loop`
Agent pauses mid-run and asks the user a question. Send the same `thread_id` to resume.

**agent_loop.py** — `POST /agent-loop`
Raw agent loop built from scratch with no framework. Best file to read if you want to understand how agents work under the hood.

**agent_prompt_injection.py** — `POST /prompt-injection-unsafe`
⚠️ Intentionally insecure. The username is pasted into the LLM prompt — the LLM can be hijacked to generate unintended SQL.

**agent_prompt_injection_safe.py** — `POST /prompt-injection-safe`
✅ Fixed version. Input validation + username never touches the LLM prompt + parameterized queries.

---

## MCP Servers (`app/mcp/`)

MCP (Model Context Protocol) lets AI clients (Claude Desktop, Cursor, Windsurf) discover and call tools exposed by a server. MCP servers are standalone processes — they don't appear in `/docs` and are not called via HTTP.

**mcp_calculator.py** — tools: `add`, `subtract`, `multiply`, `divide`

**mcp_todo.py** — tools: `add_todo`, `complete_todo`, `clear_todos` and a resource `todo://list`

### Test with the MCP Inspector

```bash
uv run mcp dev app/mcp/mcp_calculator.py
uv run mcp dev app/mcp/mcp_todo.py
```

Opens a browser UI where you can call each tool manually.

### Connect to Claude Desktop

Config file location:
- Mac: `~/Library/Application Support/Claude/claude_desktop_config.json`
- Windows: `%APPDATA%\Claude\claude_desktop_config.json`

```json
{
  "mcpServers": {
    "calculator": {
      "command": "uv",
      "args": [
        "run",
        "--project", "/Users/uguazelli/Documents/Projects/Learning/agent-learning-project",
        "python",
        "app/mcp/mcp_calculator.py"
      ]
    },
    "todo": {
      "command": "uv",
      "args": [
        "run",
        "--project", "/Users/uguazelli/Documents/Projects/Learning/agent-learning-project",
        "python",
        "app/mcp/mcp_todo.py"
      ]
    }
  }
}
```

Restart Claude Desktop after saving. A 🔌 icon will appear in the chat input confirming the servers are connected.

Then just ask: *"add 42 and 58"* or *"add buy milk to my todo list"*.

### Connect to Cursor / Windsurf / other MCP clients

Most clients follow the same pattern — point them at the command and args above and check your client's MCP settings panel.
