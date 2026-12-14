"""Safe, read-only, time-boxed access to the SQLite database.

Every query the LLM can influence passes through here: SELECT-only,
single statement, no DDL/DML keywords, hard time budget.
"""
from __future__ import annotations

import contextlib
import re
import sqlite3
import time
from pathlib import Path
from urllib.parse import quote

_COMMENTS = re.compile(r"--[^\n]*|/\*.*?\*/", re.S)
_FORBIDDEN = re.compile(
    r"\b(attach|detach|pragma|vacuum|reindex|insert|update|delete|drop|alter|"
    r"create|replace|begin|commit|rollback|savepoint)\b",
    re.I,
)
_LEADING = re.compile(r"^(select|with)\b", re.I)


class UnsafeSQLError(ValueError):
    """Raised when SQL is not a single read-only SELECT."""


class QueryTimeout(RuntimeError):
    """Raised when a query exceeds its time budget."""


def strip_comments(sql: str) -> str:
    return _COMMENTS.sub(" ", sql or "").strip()


def check_select(sql: str) -> str:
    """Return the statement body if it is a single read-only SELECT."""
    body = strip_comments(sql).rstrip().rstrip(";").strip()
    if not body:
        raise UnsafeSQLError("Empty SQL.")
    if ";" in body:
        raise UnsafeSQLError("Only a single statement is allowed.")
    if not _LEADING.match(body):
        raise UnsafeSQLError("Only SELECT (or WITH ... SELECT) statements are allowed.")
    hit = _FORBIDDEN.search(body)
    if hit:
        raise UnsafeSQLError(f"Keyword '{hit.group(1).upper()}' is not allowed here.")
    return body


def connect(path: str | Path, readonly: bool = True, timeout: float = 10.0) -> sqlite3.Connection:
    p = Path(path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"SQLite database not found: {p}")
    uri = f"file:{quote(p.as_posix())}?mode=ro" if readonly else f"file:{quote(p.as_posix())}"
    conn = sqlite3.connect(uri, uri=True, timeout=timeout, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


@contextlib.contextmanager
def time_limit(conn: sqlite3.Connection, seconds: float):
    """Abort the statement if it runs longer than `seconds`."""
    deadline = time.monotonic() + seconds
    conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
    try:
        yield
    except sqlite3.OperationalError as exc:  # interrupted by the handler
        if "interrupt" in str(exc).lower():
            raise QueryTimeout(f"Query exceeded the {seconds:g}s time budget.") from exc
        raise
    finally:
        conn.set_progress_handler(None, 0)


def run_select(conn: sqlite3.Connection, sql: str, params=(), max_seconds: float = 10.0):
    """Execute a checked SELECT and return (column_names, list_of_dicts)."""
    body = check_select(sql)
    with time_limit(conn, max_seconds):
        cur = conn.execute(body, tuple(params or ()))
        cols = [d[0] for d in cur.description]
        rows = [dict(zip(cols, r)) for r in cur.fetchall()]
    return cols, rows


def ensure_limit(sql: str, limit: int) -> str:
    """Append LIMIT when the statement has none."""
    body = strip_comments(sql).rstrip().rstrip(";").strip()
    if re.search(r"\blimit\b", body, re.I):
        return body
    return f"{body}\nLIMIT {int(limit)}"
