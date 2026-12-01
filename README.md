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
OPENROUTER_API_KEY=your_openrouter_key_here
OPENROUTER_MODEL=openai/gpt-4o-mini
```

---

## Running

**Locally:**
```bash
uv run python -m uvicorn agents.main:app
```

**With Docker Compose:**
```bash
docker network create veridata.network   # only needed the first time
docker compose up --build
```

API docs: http://127.0.0.1:8000/docs

---

## Lessons (`agents/lessons/`)

The lessons are numbered in the recommended teaching order:

Only lessons 04 and 06 use a `thread_id` because they keep state between requests. The other lessons are stateless and do not need one.

The Odoo, Shopify, HubSpot, and Stripe compatibility data used in the integration lessons is simplified teaching data, not production integration advice.

**lesson_01_traditional_workflow.py** — `POST /traditional`
Pure Python routing, no LLM and no graph framework. Uses fuzzy matching to identify systems.

**lesson_02_llm_routing_workflow.py** — `POST /workflow`
The graph is replaced by one small LLM decision: integration or clarification.

**lesson_03_manual_agent_loop.py** — `POST /agent-loop`
Manual agent loop: we write the loop ourselves, while LangChain handles tool and message formatting.

**lesson_04_tool_calling_agent.py** — `POST /agent-tools`
The same budget agent as lesson 03, but LangChain runs the tool-calling loop internally.

**lesson_05_web_search_agent.py** — `POST /agent-web-search`
Single-tool agent that searches the web for up-to-date information.

**lesson_06_human_in_the_loop.py** — `POST /human-in-the-loop`
Project-planning agent pauses to collect missing requirements. Send the same `thread_id` to resume.

**lesson_07_prompt_injection_unsafe.py** — `POST /prompt-injection-unsafe`
⚠️ Intentionally insecure. The username is pasted into the LLM prompt — the LLM can be hijacked to generate unintended SQL.

**lesson_08_prompt_injection_safe.py** — `POST /prompt-injection-safe`
Validates the username before asking the LLM to generate SQL. The generated query can still be unsafe.

**lesson_09_prompt_injection_safe_traditional.py** — `POST /prompt-injection-safe-traditional`
Validates the username and uses a fixed, parameterized SQLite query.

---

## MCP Servers (`mcp/`)

MCP (Model Context Protocol) lets AI clients (Claude Desktop, Cursor, Windsurf) discover and call tools exposed by a server. MCP servers are standalone processes — they don't appear in `/docs` and are not called via HTTP. That's why this folder lives outside `agents/`.

**mcp_server.py** — one process, one connection, all tools available at once.

Calculator tools: `add`, `subtract`, `multiply`, `divide`

Todo tools: `add_todo`, `complete_todo`, `clear_todos` and a resource `todo://list`

### Test with the MCP Inspector

```bash
uv run mcp dev mcp/mcp_server.py
```

Opens a browser UI where you can call each tool manually. Use this command — do not open the inspector directly and configure it by hand, as it won't know your project path.

### Run with SSE transport (HTTP)

Use this when connecting a remote client or another service over HTTP instead of stdio.

```bash
uv run python mcp/mcp_server.py --sse
```

The `/sse` endpoint will be available at `http://localhost:8001/sse`.

### Connect to Claude Desktop

Config file location:
- Mac: `~/Library/Application Support/Claude/claude_desktop_config.json`
- Windows: `%APPDATA%\Claude\claude_desktop_config.json`

```json
{
  "mcpServers": {
    "agent-learning": {
      "command": "uv",
      "args": [
        "run",
        "--project", "/Users/uguazelli/Documents/Projects/Learning/agent-learning-project",
        "python",
        "mcp/mcp_server.py"
      ]
    }
  }
}
```

Restart Claude Desktop after saving. A 🔌 icon will appear in the chat input confirming the servers are connected.

Then just ask: *"add 42 and 58"* or *"add buy milk to my todo list"*.

### Connect to Codex

From the project directory, register the local MCP server with Codex:

```bash
codex mcp add agent-learning -- \
  uv run --project "$PWD" python mcp/mcp_server.py
```

Check that Codex saved the server configuration:

```bash
codex mcp list
```

Start a new Codex session in this project and ask it to use the
`agent-learning` tools, for example: *"add 42 and 58"* or *"add buy milk to
my todo list"*.

### Connect to Cursor / Windsurf / other MCP clients

Most clients follow the same pattern — point them at the command and args above and check your client's MCP settings panel.
