# =============================================================================
# MCP SERVER: Calculator
# =============================================================================
# MCP (Model Context Protocol) is a standard way to expose tools so that
# any MCP-compatible AI client (Claude Desktop, Cursor, etc.) can use them.
#
# This is the same concept as the @tool functions in the agents folder,
# but packaged as a standalone server that runs separately from your app.
#
# How it works:
#   1. This file runs as its own process (python mcp_calculator.py)
#   2. The AI client connects to it over stdio (stdin/stdout)
#   3. The client calls list_tools() to discover what tools are available
#   4. The client calls call_tool() to run a tool and get the result
#
# Run it:   uv run python app/mcp/mcp_calculator.py
# Test it:  uv run mcp dev app/mcp/mcp_calculator.py
# =============================================================================

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("calculator")


@mcp.tool()
def add(a: float, b: float) -> float:
    """Adds two numbers together."""
    print(f"  [calculator] add({a}, {b}) = {a + b}")
    return a + b


@mcp.tool()
def subtract(a: float, b: float) -> float:
    """Subtracts b from a."""
    print(f"  [calculator] subtract({a}, {b}) = {a - b}")
    return a - b


@mcp.tool()
def multiply(a: float, b: float) -> float:
    """Multiplies two numbers."""
    print(f"  [calculator] multiply({a}, {b}) = {a * b}")
    return a * b


@mcp.tool()
def divide(a: float, b: float) -> str:
    """Divides a by b. Returns an error message if b is zero."""
    if b == 0:
        return "Error: cannot divide by zero."
    result = a / b
    print(f"  [calculator] divide({a}, {b}) = {result}")
    return str(result)


if __name__ == "__main__":
    print("Calculator MCP server starting...")
    mcp.run()
