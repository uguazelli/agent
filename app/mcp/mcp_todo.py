# =============================================================================
# MCP SERVER: Todo List
# =============================================================================
# A second MCP server showing that tools can also hold state.
# The todo list lives in memory — it resets when the server restarts.
#
# This shows two MCP concepts at once:
#   - Tools  → actions the AI can take (add, complete, clear)
#   - Resources → data the AI can read (the current list)
#
# Resources are like GET endpoints: the client fetches them to read state.
# Tools are like POST endpoints: the client calls them to change state.
#
# Run it:   uv run python app/mcp/mcp_todo.py
# Test it:  uv run mcp dev app/mcp/mcp_todo.py
# =============================================================================

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("todo")

# In-memory store — simple list of dicts
_todos: list[dict] = []
_next_id = 1


# --- Resource ---
# Resources are read-only. The AI fetches this to see the current state.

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


# --- Tools ---
# Tools change state. The AI calls these to add, complete, or clear todos.

@mcp.tool()
def add_todo(title: str) -> str:
    """Adds a new todo item to the list."""
    global _next_id
    todo = {"id": _next_id, "title": title, "done": False}
    _todos.append(todo)
    print(f"  [todo] added #{_next_id}: {title!r}")
    _next_id += 1
    return f"Added: '{title}' (id: {todo['id']})"


@mcp.tool()
def complete_todo(todo_id: int) -> str:
    """Marks a todo item as done by its id."""
    for todo in _todos:
        if todo["id"] == todo_id:
            todo["done"] = True
            print(f"  [todo] completed #{todo_id}: {todo['title']!r}")
            return f"Marked as done: '{todo['title']}'"
    return f"No todo found with id {todo_id}."


@mcp.tool()
def clear_todos() -> str:
    """Removes all todo items from the list."""
    global _todos, _next_id
    count = len(_todos)
    _todos = []
    _next_id = 1
    print(f"  [todo] cleared {count} item(s)")
    return f"Cleared {count} todo(s)."


if __name__ == "__main__":
    print("Todo MCP server starting...")
    mcp.run()
