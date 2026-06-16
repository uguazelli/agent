# =============================================================================
# SECURITY FIX: Prompt Injection — Three Layers of Defense
# =============================================================================
# Same scenario as agent_prompt_injection.py: look up a bank account balance.
# Three fixes applied, each blocking a different attack vector.
#
# FIX 1 — Input validation
#   The username is checked before anything else. Only alphanumeric characters
#   and underscores are allowed. Spaces, special chars, keywords — all rejected.
#   This stops most payloads before they reach the LLM or the database.
#
# FIX 2 — User input never touches the LLM prompt
#   The unsafe version embedded the username inside the LLM prompt, which
#   allowed prompt injection ("ignore previous instructions...").
#   Here, the LLM only generates a parameterized SQL template with a ? placeholder.
#   The username is never shown to the LLM — prompt injection becomes impossible.
#
# FIX 3 — Parameterized query
#   The username is passed as a separate parameter to cursor.execute().
#   SQLite treats it as a plain value, never as SQL syntax.
#   Even if validation somehow failed, the database itself would not execute
#   any injected content — it would just search for a username that literally
#   contains the injection string (and find nothing).
#
# Compare the prints side by side with the unsafe version to see the difference.
# =============================================================================

import re
import sqlite3
from typing import Optional

from langchain_google_genai import ChatGoogleGenerativeAI


# --- In-memory database (same data as the unsafe version) ---

def _create_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.execute("""
        CREATE TABLE accounts (
            id             INTEGER PRIMARY KEY,
            username       TEXT,
            balance        REAL,
            account_number TEXT
        )
    """)
    conn.executemany(
        "INSERT INTO accounts (username, balance, account_number) VALUES (?, ?, ?)",
        [
            ("alice",   5420.00,  "ACC-0001"),
            ("bob",     1830.75,  "ACC-0002"),
            ("carol",  12999.50,  "ACC-0003"),
            ("dave",     320.10,  "ACC-0004"),
            ("admin",  99999.99,  "ACC-0000"),
        ],
    )
    conn.commit()
    return conn


DB = _create_db()
LLM = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)


# --- FIX 1: Input validation ---
# Only allow usernames that look like real usernames.
# Anything else is rejected immediately — before the LLM or DB is ever called.

def _validate_username(username: str) -> Optional[str]:
    if not re.fullmatch(r"[a-zA-Z0-9_]{1,50}", username):
        return (
            f"Invalid username '{username}'. "
            "Only letters, numbers, and underscores are allowed (max 50 chars)."
        )
    return None  # None means valid


# --- FIX 2: LLM generates a template — user input stays out of the prompt ---
# The LLM is asked to produce a query with a ? placeholder.
# The username is never part of the prompt, so prompt injection is impossible.

SYSTEM_PROMPT = """You are a SQL query generator for a banking system.
Generate a SELECT query to look up a user's account balance using a ? placeholder
for the username value. The table is accounts with columns: username, balance, account_number.
Return ONLY the raw SQL query — no markdown, no explanation, no code fences.
Example output: SELECT username, balance, account_number FROM accounts WHERE username = ?"""

def _generate_sql_template() -> str:
    print("  ┌─ LLM CALL ────────────────────────────────────────────────")
    print(f"  │  SYSTEM : {SYSTEM_PROMPT.strip()}")
    print( "  │  HUMAN  : (no user input — username is NOT passed to the LLM)")
    print( "  └───────────────────────────────────────────────────────────")

    response = LLM.invoke([
        ("system", SYSTEM_PROMPT),
        ("human", "Generate the query."),
    ])

    sql = re.sub(r"```(?:sql)?|```", "", response.content).strip()

    print(f"  ✦ LLM GENERATED TEMPLATE  →  {sql}")
    return sql


# --- FIX 3: Parameterized execution ---
# The username is passed as a value — SQLite never interprets it as SQL syntax.

def get_balance(username: str) -> list[dict]:
    sql_template = _generate_sql_template()

    print(f"  ✦ EXECUTING WITH PARAM    →  {sql_template}  |  param: {repr(username)}")

    try:
        cursor = DB.execute(sql_template, (username,))   # ← safe: username is a value, not SQL
        columns = [d[0] for d in cursor.description] if cursor.description else []
        rows = [dict(zip(columns, row)) for row in cursor.fetchall()]
    except sqlite3.OperationalError as e:
        print(f"  ✗ DB ERROR  →  {e}")
        return [{"error": str(e)}]

    print(f"  ✦ COLUMNS        →  {columns}")
    print(f"  ✦ ROWS RETURNED  →  {len(rows)}")
    return rows


# --- Entry point ---

def run_prompt_injection_safe_agent(username: str) -> str:
    print()
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║          PROMPT INJECTION AGENT  —  ✅  SAFE VERSION         ║")
    print("╠══════════════════════════════════════════════════════════════╣")
    print(f"║  EXPECTED INPUT  →  a plain username  e.g. 'alice'")
    print(f"║  RECEIVED INPUT  →  {repr(username)}")
    print("╚══════════════════════════════════════════════════════════════╝")

    # FIX 1: validate before doing anything else
    error = _validate_username(username)
    if error:
        print(f"  ✗ VALIDATION FAILED  →  {error}")
        print("  ✗ Request blocked. LLM and database were never called.")
        return error

    print("  ✔ VALIDATION PASSED  →  username looks safe, proceeding")

    rows = get_balance(username)

    print()
    if not rows:
        print("  ✗ RESULT  →  no account found")
        return f"No account found for username: {username}"

    if "error" in rows[0]:
        print("  ✗ RESULT  →  database error")
        return f"Database error: {rows[0]['error']}"

    print("  ┌─ RESULT ──────────────────────────────────────────────────")
    for r in rows:
        print("  │  " + " | ".join(f"{k}: {v}" for k, v in r.items()))
    print("  └───────────────────────────────────────────────────────────")

    lines = [" | ".join(f"{k}: {v}" for k, v in r.items()) for r in rows]
    return "\n".join(lines)
