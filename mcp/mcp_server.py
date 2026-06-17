# =============================================================================
# MCP SERVER: Combined server (calculator + todo)
# =============================================================================
# One process, one connection — all tools available to the AI client at once.
#
# Two transports available:
#
# stdio (default) — the AI client launches this process itself and communicates
#   over stdin/stdout. Used by Claude Desktop, Cursor, etc. via the config JSON.
#   Run: uv run python mcp/mcp_server.py
#
# SSE — the server runs as an HTTP server and exposes a /sse endpoint.
#   Used when the client connects over HTTP (remote clients, other services).
#   Run: uv run python mcp/mcp_server.py --sse
#   Connect your client to: http://localhost:8001/sse
#
# Test either with the MCP inspector:
#   uv run mcp dev mcp/mcp_server.py
# =============================================================================

import sys
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("agent-learning", host="0.0.0.0", port=8001)


# --- Calculator tools ---

@mcp.tool()
def add(a: float, b: float) -> float:
    """Adds two numbers together."""
    return a + b


@mcp.tool()
def subtract(a: float, b: float) -> float:
    """Subtracts b from a."""
    return a - b


@mcp.tool()
def multiply(a: float, b: float) -> float:
    """Multiplies two numbers."""
    return a * b


@mcp.tool()
def divide(a: float, b: float) -> str:
    """Divides a by b. Returns an error message if b is zero."""
    if b == 0:
        return "Error: cannot divide by zero."
    return str(a / b)


# --- Todo tools ---

_todos: list[dict] = []
_next_id = 1


@mcp.resource("todo://list")
def get_todo_list() -> str:
    """Returns the current todo list."""
    if not _todos:
        return "No todos yet."
    lines = [
        f"[{'x' if t['done'] else ' '}] {t['id']}. {t['title']}"
        for t in _todos
    ]
    return "\n".join(lines)


@mcp.tool()
def add_todo(title: str) -> str:
    """Adds a new todo item to the list."""
    global _next_id
    todo = {"id": _next_id, "title": title, "done": False}
    _todos.append(todo)
    _next_id += 1
    return f"Added: '{title}' (id: {todo['id']})"


@mcp.tool()
def complete_todo(todo_id: int) -> str:
    """Marks a todo item as done by its id."""
    for todo in _todos:
        if todo["id"] == todo_id:
            todo["done"] = True
            return f"Marked as done: '{todo['title']}'"
    return f"No todo found with id {todo_id}."


@mcp.tool()
def clear_todos() -> str:
    """Removes all todo items from the list."""
    global _todos, _next_id
    count = len(_todos)
    _todos = []
    _next_id = 1
    return f"Cleared {count} todo(s)."


if __name__ == "__main__":
    use_sse = "--sse" in sys.argv

    if use_sse:
        print("MCP server starting on SSE transport — connect to http://localhost:8001/sse")
        mcp.run(transport="sse")
    else:
        print("MCP server starting on stdio transport")
        mcp.run(transport="stdio")
