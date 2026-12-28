"""SQL parameter resolution for all five PEP 249 paramstyles.

Substitutes placeholder markers (``?``, ``:name``, ``%s``, etc.) with SQL
literal representations of the corresponding Python values.  The resolved
SQL is used only for AST analysis (predicate extraction) — it is never
sent to a database.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator
from decimal import Decimal
from typing import Any

# ---------------------------------------------------------------------------
# Value conversion
# ---------------------------------------------------------------------------


def _python_to_sql_literal(value: Any) -> str:
    """Convert a Python value to a SQL literal for AST analysis.

    The result must be syntactically valid SQL that sqlglot can parse.
    It does NOT need to be safe for execution.
    """
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite float cannot be formatted as SQL literal: {value!r}")
        return str(value)
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError(f"non-finite Decimal cannot be formatted as SQL literal: {value!r}")
        norm = value.normalize()
        if norm == 0:
            return "0"
        if norm == norm.to_integral_value():
            return str(int(norm))
        return format(norm, "f")
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"X'{bytes(value).hex()}'"
    # Default: string literal (double internal quotes)
    s = str(value).replace("'", "''")
    return f"'{s}'"


# ---------------------------------------------------------------------------
# Precompiled placeholder patterns
# ---------------------------------------------------------------------------

# Negative lookbehinds prevent matching escaped sequences
# (:: in PG casts, %% in psycopg2 literal-percent escapes).
_RE_QMARK = re.compile(r"\?")
_RE_NUMERIC = re.compile(r"(?<!:):(\d+)")
_RE_NAMED = re.compile(r"(?<!:):([A-Za-z_]\w*)")
_RE_FORMAT = re.compile(r"%%|%s")
_RE_PYFORMAT = re.compile(r"%%|%\(([^)]+)\)s")
_RE_DOLLAR = re.compile(r"\$(\d+)")
_RE_DOLLAR_QUOTE = re.compile(r"\$(?:[A-Za-z_]\w*)?\$")


# ---------------------------------------------------------------------------
# Literal-aware substitution
# ---------------------------------------------------------------------------


def _split_literal_segments(sql: str) -> list[tuple[str, bool]]:
    """Split *sql* into ``(text, is_protected)`` segments.

    Segments tagged ``is_protected=True`` are skipped by placeholder
    substitution and rewrite passes:
    - Single-quoted string literals (handling ``''``, ``E'...'``, and MySQL ``\\'`` / ``\\\\`` escapes)
    - Double-quoted and backtick-quoted identifiers (``""`` / ```` `` ```` escapes)
    - SQL Server bracket-quoted identifiers (``[...]`` with ``]]`` escapes)
    - Dollar-quoted strings (``$$...$$``, ``$tag$...$tag$``)
    - Line comments (``-- ...\\n``) and block comments (``/* ... */``)

    Everything outside those constructs is tagged ``is_protected=False``.
    """
    segments: list[tuple[str, bool]] = []
    i = 0
    n = len(sql)
    start = 0

    def _flush_plain(end: int) -> None:
        if end > start:
            segments.append((sql[start:end], False))

    while i < n:
        ch = sql[i]

        # Line comment: -- ... \n
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            _flush_plain(i)
            seg_start = i
            nl = sql.find("\n", i + 2)
            i = n if nl < 0 else nl + 1
            segments.append((sql[seg_start:i], True))
            start = i
            continue

        # Block comment: /* ... */
        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            _flush_plain(i)
            seg_start = i
            end_comment = sql.find("*/", i + 2)
            i = n if end_comment < 0 else end_comment + 2
            segments.append((sql[seg_start:i], True))
            start = i
            continue

        # Single-quoted string literal (optionally PostgreSQL E'...')
        if ch == "'":
            _flush_plain(i)
            seg_start = i
            allow_backslash = (
                i > 0 and sql[i - 1] in ("E", "e") and (i == 1 or not (sql[i - 2].isalnum() or sql[i - 2] == "_"))
            )
            i += 1
            while i < n:
                c = sql[i]
                if c == "\\" and i + 1 < n and (allow_backslash or sql[i + 1] in ("'", "\\")):
                    i += 2
                    continue
                if c == "'":
                    if i + 1 < n and sql[i + 1] == "'":
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            segments.append((sql[seg_start:i], True))
            start = i
            continue

        # Double-quoted or backtick-quoted identifier
        if ch in ('"', "`"):
            _flush_plain(i)
            seg_start = i
            quote = ch
            i += 1
            while i < n:
                if sql[i] == quote:
                    if i + 1 < n and sql[i + 1] == quote:
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            segments.append((sql[seg_start:i], True))
            start = i
            continue

        # SQL Server bracket-quoted identifier: [...] (]] escapes ]).
        # Skip when immediately preceded by an identifier char or closing bracket/paren
        # so PostgreSQL ARRAY[?, ?] and arr[?] remain eligible for parameter resolution.
        if ch == "[" and (i == 0 or not (sql[i - 1].isalnum() or sql[i - 1] in ("_", ")", "]"))):
            _flush_plain(i)
            seg_start = i
            i += 1
            while i < n:
                if sql[i] == "]":
                    if i + 1 < n and sql[i + 1] == "]":
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            segments.append((sql[seg_start:i], True))
            start = i
            continue

        # PostgreSQL dollar-quoted string: $$...$$ or $tag$...$tag$
        if ch == "$":
            m = _RE_DOLLAR_QUOTE.match(sql, i)
            if m is not None:
                tag = m.group(0)
                _flush_plain(i)
                seg_start = i
                end_tag = sql.find(tag, m.end())
                i = n if end_tag < 0 else end_tag + len(tag)
                segments.append((sql[seg_start:i], True))
                start = i
                continue

        i += 1

    if start < n:
        segments.append((sql[start:n], False))
    return segments


def _sub_outside_literals(pattern: re.Pattern[str], replacer: Any, sql: str) -> str:
    """Apply ``pattern.sub(replacer, ...)`` only outside single-quoted literals.

    *replacer* is invoked in left-to-right order across the non-literal
    segments, so stateful positional replacers (which advance an index per
    match) see placeholders in source order while ignoring those embedded in
    string literals.
    """
    out: list[str] = []
    for text, is_literal in _split_literal_segments(sql):
        if is_literal:
            out.append(text)
        else:
            out.append(pattern.sub(replacer, text))
    return "".join(out)


# ---------------------------------------------------------------------------
# Resolution functions
# ---------------------------------------------------------------------------


def resolve_parameters(sql: str, parameters: Any, paramstyle: str) -> str:
    """Substitute parameter placeholders with SQL literal values.

    Supports all five PEP 249 paramstyles plus '$1' style.
    Returns the original SQL unchanged if resolution fails.
    """
    if parameters is None or isinstance(parameters, Iterator):
        return sql
    try:
        if paramstyle == "qmark":
            return _resolve_positional(sql, parameters, _RE_QMARK)
        if paramstyle == "numeric":
            return _resolve_numeric(sql, parameters, _RE_NUMERIC)
        if paramstyle == "dollar":
            return _resolve_numeric(sql, parameters, _RE_DOLLAR)
        if paramstyle == "named":
            return _resolve_named(sql, parameters)
        if paramstyle in ("format", "pyformat"):
            # Detect actual style from parameter type:
            # dict → %(name)s or SQLAlchemy-style :name, sequence → %s
            if isinstance(parameters, dict):
                resolved = _resolve_named(sql, parameters, _RE_PYFORMAT)
                if resolved == sql:
                    resolved = _resolve_named(sql, parameters)
                return resolved
            return _resolve_positional(sql, parameters, _RE_FORMAT)
    except (IndexError, KeyError, TypeError, ValueError):
        pass
    return sql


def _resolve_positional(sql: str, parameters: Any, pattern: re.Pattern[str]) -> str:
    """Replace positional placeholders (? or %s) in left-to-right order."""
    params = tuple(parameters)
    idx = 0

    def replacer(m: re.Match[str]) -> str:
        nonlocal idx
        if m.group(0) == "%%":
            return "%%"
        if idx >= len(params):
            return m.group(0)  # more placeholders than params → leave as-is
        val = _python_to_sql_literal(params[idx])
        idx += 1
        return val

    return _sub_outside_literals(pattern, replacer, sql)


def _resolve_numeric(sql: str, parameters: Any, pattern: re.Pattern[str]) -> str:
    """Replace :N or $N placeholders (1-based index)."""
    params = tuple(parameters)

    def replacer(m: re.Match[str]) -> str:
        idx = int(m.group(1)) - 1
        if idx < 0:
            raise IndexError("placeholder index must be >= 1")
        return _python_to_sql_literal(params[idx])

    return _sub_outside_literals(pattern, replacer, sql)


def _resolve_named(sql: str, parameters: Any, pattern: re.Pattern[str] = _RE_NAMED) -> str:
    """Replace :name or %(name)s placeholders with named parameters."""
    params = dict(parameters)

    def replacer(m: re.Match[str]) -> str:
        if m.group(0) == "%%":
            return "%%"
        return _python_to_sql_literal(params[m.group(1)])

    return _sub_outside_literals(pattern, replacer, sql)
