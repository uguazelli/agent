# =============================================================================
# SECURITY FIX: Prompt Injection — Three Layers of Defense
# =============================================================================
# This lesson turns the unsafe example into a safer design: validate input,
# keep the SQL structure fixed, and pass user data as a parameter.
# =============================================================================
# Same scenario as lesson_07_prompt_injection_unsafe.py: look up a bank account balance.
# Two simple fixes applied, each blocking a different attack vector.
#
# FIX 1 — Input validation
#   The username is checked before anything else. Only alphanumeric characters
#   and underscores are allowed. Spaces, special chars, keywords — all rejected.
#   This stops most payloads before they reach the LLM or the database.
#
# FIX 2 — Parameterized query
#   The unsafe version embedded the username inside generated SQL. Here the
#   query is fixed and the username is passed separately as a value.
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


# --- FIX 1: Input validation ---
# Only allow usernames that look like real usernames.
# Anything else is rejected immediately — before the LLM or DB is ever called.

def _validate_username(username: str) -> Optional[str]:
    # Reject the input before it reaches the database.
    if not re.fullmatch(r"[a-zA-Z0-9_]{1,50}", username):
        return (
            f"Invalid username '{username}'. "
            "Only letters, numbers, and underscores are allowed (max 50 chars)."
        )
    return None  # None means valid


# --- FIX 2: Parameterized execution ---
# The username is passed as a value — SQLite never interprets it as SQL syntax.

def get_balance(username: str) -> list[dict]:
    # The query is fixed; the username is supplied separately as data.
    sql_template = """
        SELECT username, balance, account_number
        FROM accounts
        WHERE username = ?
    """

    print(f"  ✦ EXECUTING PARAMETERIZED QUERY  |  username: {repr(username)}")

    try:
        cursor = DB.execute(sql_template, (username,))   # ← safe: username is a value, not SQL
        columns = [d[0] for d in cursor.description] if cursor.description else []
        rows = [dict(zip(columns, row)) for row in cursor.fetchall()]
    except sqlite3.OperationalError as e:
        return [{"error": str(e)}]

    return rows


# --- Entry point ---

def run_prompt_injection_safe_agent(username: str) -> str:

    error = _validate_username(username)
    if error:
        return error

    rows = get_balance(username)

    if not rows:
        return f"No account found for username: {username}"

    if "error" in rows[0]:
        return f"Database error: {rows[0]['error']}"

    lines = [" | ".join(f"{k}: {v}" for k, v in r.items()) for r in rows]
    return "\n".join(lines)
