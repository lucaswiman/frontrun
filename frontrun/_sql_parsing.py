"""SQL statement parsing for read/write table extraction.

Provides ``parse_sql_access(sql)`` which returns a :class:`SqlAccessResult`
for conflict detection. All statements go through sqlglot AST analysis;
string-based handling covers only constructs sqlglot cannot parse
(LOCK TABLE, SAVEPOINT, PREPARE, etc.).
"""

from __future__ import annotations

import enum
import functools
import re
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple

_RE_PYFORMAT_REWRITE = re.compile(r"%%|%(?:\([^)]+\))?s")
_RE_LOCK_TABLE_ONLY = re.compile(r"^ONLY\s+", re.I)
_RE_LOCK_TABLE_TRAILING_NOWAIT = re.compile(r"\s+NOWAIT\s*$", re.I)
_RE_LOCK_TABLE_TRAILING_STAR = re.compile(r"\s*\*\s*$")

# ---------------------------------------------------------------------------
# Typed enums for lock intent and transaction operations
# ---------------------------------------------------------------------------


class LockIntent(enum.Enum):
    """Lock mode extracted from SQL statements (FOR UPDATE, FOR SHARE, LOCK TABLE)."""

    UPDATE = "UPDATE"
    SHARE = "SHARE"
    UPDATE_SKIP_LOCKED = "UPDATE_SKIP_LOCKED"
    SHARE_SKIP_LOCKED = "SHARE_SKIP_LOCKED"


class TxOp(enum.Enum):
    """Simple transaction control operations."""

    BEGIN = "BEGIN"
    COMMIT = "COMMIT"
    ROLLBACK = "ROLLBACK"


@dataclass(frozen=True)
class SavepointOp:
    """Tagged SAVEPOINT / ROLLBACK TO / RELEASE operation."""

    op: Literal["savepoint", "rollback_to", "release"]
    name: str


TxControl = TxOp | SavepointOp


class SqlAccessResult(NamedTuple):
    """Result of parsing a SQL statement for read/write table extraction."""

    read_tables: set[str]
    write_tables: set[str]
    lock_intent: LockIntent | None
    tx_op: TxControl | None
    temporal_clauses: dict[str, str] | None
    ast: Any | None = None  # Pre-parsed sqlglot AST (when available from _sqlglot_parse)
    delete_tables: set[str] | None = None  # Tables targeted by DELETE (for phantom read detection)
    insert_tables: set[str] | None = None  # Explicit INSERT targets, including targets also read
    opaque: bool = False  # True if any sub-statement was opaque (CALL, EXECUTE, unparsed Command, etc.)
    statements: tuple[SqlAccessResult, ...] | None = None  # Ordered sub-statement results for compound SQL


class _CachedSqlAccessResult(NamedTuple):
    """Immutable internal cache entry behind :func:`parse_sql_access`."""

    read_tables: frozenset[str]
    write_tables: frozenset[str]
    lock_intent: LockIntent | None
    tx_op: TxControl | None
    temporal_clauses: tuple[tuple[str, str], ...] | None
    ast: Any | None = None
    delete_tables: frozenset[str] | None = None
    insert_tables: frozenset[str] | None = None
    opaque: bool = False
    statements: tuple[_CachedSqlAccessResult, ...] | None = None


_OPAQUE_CACHED = _CachedSqlAccessResult(frozenset(), frozenset(), None, None, None, None, None, None, True, None)


def _materialize_sql_access(entry: _CachedSqlAccessResult) -> SqlAccessResult:
    """Materialize a fresh ``SqlAccessResult`` with independent mutable sets."""
    return SqlAccessResult(
        set(entry.read_tables),
        set(entry.write_tables),
        entry.lock_intent,
        entry.tx_op,
        dict(entry.temporal_clauses) if entry.temporal_clauses is not None else None,
        entry.ast,
        set(entry.delete_tables) if entry.delete_tables is not None else None,
        set(entry.insert_tables) if entry.insert_tables is not None else None,
        entry.opaque,
        tuple(_materialize_sql_access(s) for s in entry.statements) if entry.statements is not None else None,
    )


def _strip_quotes(name: str) -> str:
    """Remove surrounding quotes/backticks and extract table from schema.table.

    Dots inside a quoted identifier belong to the identifier, so only an
    unquoted dot separates schema/catalog components.
    """
    component_start = 0
    close_quote: str | None = None
    i = 0
    while i < len(name):
        char = name[i]
        if close_quote is None:
            if char in ('"', "`"):
                close_quote = char
            elif char == "[":
                close_quote = "]"
            elif char == ".":
                component_start = i + 1
        elif char == close_quote:
            # SQL identifiers escape their closing delimiter by doubling it.
            if i + 1 < len(name) and name[i + 1] == close_quote:
                i += 1
            else:
                close_quote = None
        i += 1

    last = name[component_start:]
    for open_quote, closing_quote in (('"', '"'), ("`", "`"), ("[", "]")):
        if len(last) >= 2 and last[0] == open_quote and last[-1] == closing_quote:
            return last[1:-1].replace(closing_quote * 2, closing_quote)
    return last


def _merge_lock_intent(a: LockIntent | None, b: LockIntent | None) -> LockIntent | None:
    """Merge two lock intents, preferring UPDATE > UPDATE_SKIP_LOCKED > SHARE > SHARE_SKIP_LOCKED."""
    if a is LockIntent.UPDATE or b is LockIntent.UPDATE:
        return LockIntent.UPDATE
    if a is LockIntent.UPDATE_SKIP_LOCKED or b is LockIntent.UPDATE_SKIP_LOCKED:
        return LockIntent.UPDATE_SKIP_LOCKED
    if a is LockIntent.SHARE or b is LockIntent.SHARE:
        return LockIntent.SHARE
    if a is LockIntent.SHARE_SKIP_LOCKED or b is LockIntent.SHARE_SKIP_LOCKED:
        return LockIntent.SHARE_SKIP_LOCKED
    return None


def _has_unquoted_backtick(sql: str) -> bool:
    """Return True if *sql* contains a backtick outside string literals/comments."""
    if "`" not in sql:
        return False
    from frontrun._sql_params import _split_literal_segments

    return any("`" in text for text, is_lit in _split_literal_segments(sql) if not is_lit)


def _strip_sql_comments(sql: str) -> str:
    """Strip SQL comments (``-- ...`` and ``/* ... */``) outside quotes/literals."""
    out: list[str] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            nl = sql.find("\n", i + 2)
            if nl < 0:
                break
            out.append("\n")
            i = nl + 1
            continue
        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            end_c = sql.find("*/", i + 2)
            if end_c < 0:
                break
            out.append(" ")
            i = end_c + 2
            continue
        if ch in ("'", '"', "`"):
            quote = ch
            out.append(ch)
            i += 1
            while i < n:
                c = sql[i]
                out.append(c)
                if quote == "'" and c == "\\" and i + 1 < n and sql[i + 1] in ("'", "\\"):
                    i += 1
                    out.append(sql[i])
                    i += 1
                    continue
                if c == quote:
                    if i + 1 < n and sql[i + 1] == quote:
                        i += 1
                        out.append(sql[i])
                        i += 1
                        continue
                    i += 1
                    break
                i += 1
            continue
        if ch == "[":
            out.append(ch)
            i += 1
            while i < n:
                c = sql[i]
                out.append(c)
                if c == "]":
                    if i + 1 < n and sql[i + 1] == "]":
                        i += 1
                        out.append(sql[i])
                        i += 1
                        continue
                    i += 1
                    break
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _advance_quoted(text: str, i: int) -> int:
    """Given ``text[i]`` opening a double-quoted, backtick, or bracket identifier, return index past its close."""
    n = len(text)
    close_ch = "]" if text[i] == "[" else text[i]
    i += 1
    while i < n:
        if text[i] == close_ch:
            if i + 1 < n and text[i + 1] == close_ch:
                i += 2
                continue
            return i + 1
        i += 1
    return n


def _split_top_level_commas(text: str) -> list[str]:
    """Split *text* on commas outside double-quoted, backtick, or bracket identifiers."""
    parts: list[str] = []
    start = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in ('"', "`", "["):
            i = _advance_quoted(text, i)
            continue
        if ch == ",":
            parts.append(text[start:i])
            start = i + 1
        i += 1
    parts.append(text[start:])
    return parts


def _tokenize_outside_quotes(text: str) -> list[str]:
    """Split *text* on whitespace outside quoted identifiers."""
    tokens: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        while i < n and text[i].isspace():
            i += 1
        if i >= n:
            break
        start = i
        while i < n and not text[i].isspace():
            if text[i] in ('"', "`", "["):
                i = _advance_quoted(text, i)
            else:
                i += 1
        tokens.append(text[start:i])
    return tokens


def _find_keyword_outside_quotes(text: str, keyword: str) -> int:
    """Return index of case-insensitive *keyword* outside quoted identifiers, or -1."""
    upper_kw = keyword.upper()
    kw_len = len(upper_kw)
    i = 0
    n = len(text)
    while i <= n - kw_len:
        ch = text[i]
        if ch in ('"', "`", "["):
            i = _advance_quoted(text, i)
            continue
        if text[i : i + kw_len].upper() == upper_kw:
            return i
        i += 1
    return -1


def _outer_alias_to_table(node: Any) -> dict[str, str]:
    """Build alias -> physical table map using only *node*'s outer target/FROM/JOIN clauses.

    Never descends into subqueries or CTE bodies so an inner alias (e.g.
    ``FROM c AS b`` inside ``WHERE EXISTS (...)``) cannot shadow an outer table.
    """
    from sqlglot import exp  # type: ignore[import-untyped]

    alias_to_table: dict[str, str] = {}

    def _record(tbl: Any) -> None:
        if isinstance(tbl, exp.Table):
            if tbl.alias:
                alias_to_table[tbl.alias] = tbl.name
            alias_to_table.setdefault(tbl.name, tbl.name)
        if hasattr(tbl, "args"):
            for join in tbl.args.get("joins") or []:
                join_target = getattr(join, "this", None)
                if isinstance(join_target, exp.Table):
                    _record(join_target)

    _record(node.this)
    from_clause = node.args.get("from_") or node.args.get("from")
    if from_clause is not None:
        _record(getattr(from_clause, "this", None))
        for expr in from_clause.args.get("expressions") or []:
            _record(expr)
    for join in node.args.get("joins") or []:
        join_target = getattr(join, "this", None)
        if isinstance(join_target, exp.Table):
            _record(join_target)
    return alias_to_table


def _update_write_tables(node: Any) -> set[str]:
    """Tables written by an UPDATE, including MySQL multi-table updates.

    ``node.this`` is only the first table; a ``UPDATE t1 JOIN t2 ... SET
    t1.a=1, t2.b=2`` writes every table named on the left-hand side of a SET
    assignment.  We union those qualifying tables with ``node.this`` so multi-
    table writes are not demoted to reads (finding 8).
    """
    from sqlglot import exp  # type: ignore[import-untyped]

    tables: set[str] = set()
    if isinstance(node.this, exp.Table):
        tables.add(node.this.name)
    # Resolve SET-target column tables (aliases) back to physical table names.
    alias_to_table = _outer_alias_to_table(node)
    for assignment in node.args.get("expressions", []) or []:
        col = assignment.this if isinstance(assignment, exp.EQ) else None
        if isinstance(col, exp.Column) and col.table:
            tables.add(alias_to_table.get(col.table, col.table))
    return tables


def _delete_write_tables(node: Any) -> set[str]:
    """Tables deleted by a DELETE, including MySQL multi-table deletes.

    ``node.this`` is only the first target table; a ``DELETE t1, t2 FROM t1
    JOIN t2 ...`` deletes rows from every table listed before FROM, which
    sqlglot places in ``node.args['tables']``.  Resolve any aliases (e.g.
    ``DELETE a, b FROM accounts AS a JOIN ledger AS b ...``) back to physical
    table names so aliased multi-table deletes are not under-merged.
    """
    from sqlglot import exp  # type: ignore[import-untyped]

    alias_to_table = _outer_alias_to_table(node)

    tables: set[str] = set()
    if isinstance(node.this, exp.Table):
        tables.add(alias_to_table.get(node.this.name, node.this.name))
    for tbl in node.args.get("tables", []) or []:
        if isinstance(tbl, exp.Table):
            tables.add(alias_to_table.get(tbl.name, tbl.name))
    return tables


def _is_descendant(node: Any, ancestor: Any) -> bool:
    """Whether *node* is contained in *ancestor* in a sqlglot AST."""
    current = node
    while current is not None:
        if current is ancestor:
            return True
        current = current.parent
    return False


def _has_visible_cte_binding(table: Any, name: str, with_nodes: list[Any]) -> bool:
    """Whether an unqualified table occurrence is definitely a CTE reference.

    CTE visibility is lexical and belongs to one ``WITH`` node, not to the
    statement as a whole.  The main query sees every alias in its own ``WITH``;
    a CTE body sees earlier siblings and, under ``WITH RECURSIVE``, itself.
    Forward sibling visibility differs between supported SQL dialects, so it is
    deliberately not treated as proof of a query-local reference.
    """
    for with_node in with_nodes:
        query = with_node.parent
        if query is None or not _is_descendant(table, query):
            continue
        ctes = list(with_node.expressions)
        aliases = [cte.alias for cte in ctes]
        if name not in aliases:
            continue

        containing_index = next((i for i, cte in enumerate(ctes) if _is_descendant(table, cte)), None)
        if containing_index is None:
            return True
        if name in aliases[:containing_index]:
            return True
        if with_node.args.get("recursive") and name == aliases[containing_index]:
            return True
    return False


def _query_local_cte_aliases(ast: Any, cte_aliases: set[str], write_tables: set[str]) -> set[str]:
    """Return aliases proven to have no physical table occurrence.

    Access sets store unqualified names, so subtracting a CTE alias is safe only
    when *every* occurrence of that name is proven query-local.  Qualified
    references, DML targets, non-recursive self references, and dialect-
    ambiguous forward references all retain the name.  This may over-merge two
    scopes that reuse an alias, but can never erase a real dependency.
    """
    from sqlglot import exp  # type: ignore[import-untyped]

    physical_names = cte_aliases & write_tables
    with_nodes = list(ast.find_all(exp.With))
    for table in ast.find_all(exp.Table):
        name = table.name
        if name not in cte_aliases or name in physical_names:
            continue
        if table.catalog or table.db or not _has_visible_cte_binding(table, name, with_nodes):
            physical_names.add(name)
    return cte_aliases - physical_names


def _sqlglot_parse(sql: str) -> _CachedSqlAccessResult | None:
    """Parse a SQL statement and return table access information.

    Handles all statement types:
    - DML (SELECT/INSERT/UPDATE/DELETE), CTEs, UNION, MERGE via sqlglot AST
    - COPY, ROLLBACK TO SAVEPOINT, SET AUTOCOMMIT via sqlglot AST
    - Constructs sqlglot cannot parse (LOCK TABLE, SAVEPOINT, RELEASE,
      DEALLOCATE, PREPARE, EXECUTE, START TRANSACTION, END) via string checks

    Returns a single merged SqlAccessResult, or None if parsing fails entirely
    (endpoint-level I/O detection remains as fallback).
    The ``ast`` field is populated for single-statement SQL from the sqlglot parse.
    """
    try:
        import sqlglot  # type: ignore[import-untyped]
        from sqlglot import errors as sqlglot_errors  # type: ignore[import-untyped]
        from sqlglot import exp  # type: ignore[import-untyped]
    except ImportError:
        return None

    # ---------------------------------------------------------------------------
    # Pre-checks: constructs sqlglot cannot parse, handled via string operations.
    # Only applies to single-statement SQL (no interior semicolons).
    # ---------------------------------------------------------------------------
    stripped = _strip_sql_comments(sql).strip().rstrip(";").strip()
    if ";" not in stripped:
        upper = stripped.upper()

        # START TRANSACTION — sqlglot misparses as Alias
        if upper == "START TRANSACTION" or upper.startswith("START TRANSACTION "):
            return _CachedSqlAccessResult(frozenset(), frozenset(), None, TxOp.BEGIN, None)

        # END / END TRANSACTION / END WORK — PostgreSQL aliases for COMMIT.
        # sqlglot parses bare ``END`` as a Column identifier and
        # ``END TRANSACTION`` / ``END WORK`` as an Alias, so none of them
        # reach the normal ``exp.Commit`` path.
        if upper == "END" or upper in ("END TRANSACTION", "END WORK"):
            return _CachedSqlAccessResult(frozenset(), frozenset(), None, TxOp.COMMIT, None)

        # ABORT / ABORT TRANSACTION / ABORT WORK — PostgreSQL aliases for
        # ROLLBACK.  sqlglot parses bare ``ABORT`` as a Column identifier
        # and the multi-word variants as Alias.
        if upper == "ABORT" or upper in ("ABORT TRANSACTION", "ABORT WORK"):
            return _CachedSqlAccessResult(frozenset(), frozenset(), None, TxOp.ROLLBACK, None)

        # SAVEPOINT <name> — sqlglot misparses as Alias
        if upper.startswith("SAVEPOINT "):
            parts = _tokenize_outside_quotes(stripped[10:].strip())
            if parts:
                return _CachedSqlAccessResult(
                    frozenset(), frozenset(), None, SavepointOp("savepoint", _strip_quotes(parts[0])), None
                )

        # RELEASE [SAVEPOINT] <name> — sqlglot ERROR
        if upper.startswith("RELEASE "):
            rest = stripped[8:].strip()
            if rest.upper().startswith("SAVEPOINT "):
                rest = rest[10:].strip()
            parts = _tokenize_outside_quotes(rest)
            if parts:
                return _CachedSqlAccessResult(
                    frozenset(), frozenset(), None, SavepointOp("release", _strip_quotes(parts[0])), None
                )

        # MySQL: LOCK TABLES <tbl> [AS alias] <READ|WRITE> [, ...] — sqlglot ERROR.
        # Distinct grammar from the PostgreSQL "LOCK TABLE ... IN ... MODE" form
        # handled below: here each table carries its own trailing lock type.
        if upper.startswith("LOCK TABLES "):
            rest = stripped[12:].strip()
            read_tables: set[str] = set()
            write_tables: set[str] = set()
            mysql_lock_intent: LockIntent = LockIntent.SHARE
            mysql_ambiguous = False
            for entry in _split_top_level_commas(rest):
                tokens = _tokenize_outside_quotes(entry.strip())
                if not tokens:
                    continue
                upper_tokens = [t.upper() for t in tokens]
                has_write = "WRITE" in upper_tokens
                has_read = "READ" in upper_tokens
                if not (has_write or has_read):
                    mysql_ambiguous = True
                    break
                # Drop trailing READ / WRITE / "LOW_PRIORITY WRITE" / "READ LOCAL".
                lock_words = {"READ", "WRITE", "LOCAL", "LOW_PRIORITY"}
                name_tokens = [t for t in tokens if t.upper() not in lock_words]
                if not name_tokens:
                    mysql_ambiguous = True
                    break
                tbl_name = _strip_quotes(name_tokens[0])
                if not tbl_name:
                    mysql_ambiguous = True
                    break
                if has_write:
                    write_tables.add(tbl_name)
                    mysql_lock_intent = LockIntent.UPDATE
                else:
                    read_tables.add(tbl_name)
            if mysql_ambiguous or not (read_tables or write_tables):
                return _CachedSqlAccessResult(frozenset(), frozenset(), mysql_lock_intent, None, None, opaque=True)
            return _CachedSqlAccessResult(
                frozenset(read_tables), frozenset(write_tables), mysql_lock_intent, None, None
            )

        # LOCK TABLE [ONLY] <table> [*] [, ...] [IN <mode> MODE] [NOWAIT] — sqlglot ERROR
        if upper.startswith("LOCK TABLE "):
            rest = stripped[11:].strip()
            in_idx = _find_keyword_outside_quotes(rest, " IN ")
            tbl_raw = rest[:in_idx].strip() if in_idx > 0 else _RE_LOCK_TABLE_TRAILING_NOWAIT.sub("", rest).strip()
            tables: set[str] = set()
            ambiguous = False
            for raw_item in _split_top_level_commas(tbl_raw):
                cleaned = _RE_LOCK_TABLE_ONLY.sub("", raw_item.strip())
                cleaned = _RE_LOCK_TABLE_TRAILING_STAR.sub("", cleaned).strip()
                cleaned = _RE_LOCK_TABLE_TRAILING_NOWAIT.sub("", cleaned).strip()
                tokens = _tokenize_outside_quotes(cleaned)
                if len(tokens) != 1:
                    ambiguous = True
                    break
                tables.add(_strip_quotes(tokens[0]))
            table_lock_intent: LockIntent = LockIntent.UPDATE
            if in_idx > 0:
                mode_part = rest[in_idx + 4 :].upper()
                mode_end = mode_part.find(" MODE")
                mode = mode_part[:mode_end] if mode_end > 0 else mode_part
                if "SHARE" in mode and "EXCLUSIVE" not in mode:
                    table_lock_intent = LockIntent.SHARE
            if ambiguous or not tables:
                return _CachedSqlAccessResult(frozenset(), frozenset(), table_lock_intent, None, None, opaque=True)
            return _CachedSqlAccessResult(frozenset(), frozenset(tables), table_lock_intent, None, None)

        # DEALLOCATE [PREPARE] <name> | DEALLOCATE ALL — sqlglot misparses
        if upper.startswith("DEALLOCATE "):
            return _CachedSqlAccessResult(frozenset(), frozenset(), None, None, None)

        # PREPARE <name> AS <sql> — sqlglot treats as opaque Command
        if upper.startswith("PREPARE "):
            as_idx = upper.find(" AS ")
            if as_idx > 0:
                inner_sql = stripped[as_idx + 4 :].strip()
                if inner_sql:
                    inner = _sqlglot_parse(inner_sql)
                    if inner is not None:
                        return inner
            return _CachedSqlAccessResult(frozenset(), frozenset(), None, None, None, opaque=True)

        # EXECUTE <name> [(params)] — opaque without a prepared stmt registry
        if upper.startswith("EXECUTE "):
            return _CachedSqlAccessResult(frozenset(), frozenset(), None, None, None, opaque=True)

    # Pre-process pyformat parameter placeholders (%s, %(name)s) which
    # sqlglot default dialect chokes on (misinterprets % as modulo).  Skip
    # string literals, comments, and quoted identifiers so a literal like
    # ``'a%sb'`` is left untouched and yields the same resource ID via the
    # parameterized and literal paths (finding 7).
    if "%" in sql:
        from frontrun._sql_params import _split_literal_segments

        def _rewrite_match(m: re.Match[str]) -> str:
            return "%" if m.group(0) == "%%" else "?"

        sql = "".join(
            text if is_lit else _RE_PYFORMAT_REWRITE.sub(_rewrite_match, text)
            for text, is_lit in _split_literal_segments(sql)
        )

    expressions: list[Any] | None = None
    # Skip the default dialect parse when backticks are present (mysql handles
    # backtick identifiers directly, avoiding a wasted parse pass).
    if _has_unquoted_backtick(sql):
        try:
            expressions = sqlglot.parse(sql, read="mysql")
        except (sqlglot_errors.ParseError, sqlglot_errors.TokenError):
            expressions = None
        if not expressions:
            try:
                expressions = sqlglot.parse(sql)
            except (sqlglot_errors.ParseError, sqlglot_errors.TokenError):
                expressions = None
    else:
        try:
            expressions = sqlglot.parse(sql)
        except (sqlglot_errors.ParseError, sqlglot_errors.TokenError):
            expressions = None
        if not expressions:
            try:
                expressions = sqlglot.parse(sql, read="mysql")
            except (sqlglot_errors.ParseError, sqlglot_errors.TokenError):
                expressions = None
        if not expressions and "FOR SYSTEM_TIME" in sql.upper():
            try:
                expressions = sqlglot.parse(sql, read="tsql")
            except (sqlglot_errors.ParseError, sqlglot_errors.TokenError):
                expressions = None
    if not expressions:
        return None  # unparseable → fall back to endpoint-level

    all_write: set[str] = set()
    all_read: set[str] = set()
    all_delete: set[str] = set()
    all_insert: set[str] = set()
    all_lock_intent: LockIntent | None = None
    all_tx_op: TxControl | None = None
    all_temporal: dict[str, str] | None = None
    all_opaque = False
    first_ast: Any | None = None
    non_null_exprs = [e for e in expressions if e is not None]
    per_stmt_results: list[_CachedSqlAccessResult] = []

    def _extract_lock_intent_from_ast(root: Any) -> LockIntent | None:
        """Extract merged lock intent across all ``exp.Lock`` clauses in *root*."""
        merged: LockIntent | None = None
        for lock_node in root.find_all(exp.Lock):
            skip_locked = lock_node.args.get("wait") is False
            if lock_node.args.get("update"):
                intent = LockIntent.UPDATE_SKIP_LOCKED if skip_locked else LockIntent.UPDATE
            else:
                intent = LockIntent.SHARE_SKIP_LOCKED if skip_locked else LockIntent.SHARE
                kind_val = lock_node.args.get("kind")
                if kind_val:
                    kind_upper = str(kind_val).upper()
                    if "UPDATE" in kind_upper:
                        intent = LockIntent.UPDATE_SKIP_LOCKED if skip_locked else LockIntent.UPDATE
                    elif "SHARE" in kind_upper:
                        intent = LockIntent.SHARE_SKIP_LOCKED if skip_locked else LockIntent.SHARE
            merged = _merge_lock_intent(merged, intent)
        return merged

    for ast in non_null_exprs:
        if first_ast is None:
            first_ast = ast

        write: set[str] = set()
        read: set[str] = set()
        stmt_delete: set[str] = set()
        stmt_insert: set[str] = set()
        stmt_temporal: dict[str, str] | None = None
        lock_intent: LockIntent | None = None
        tx_op: TxControl | None = None
        stmt_opaque = False

        # Transaction control
        if isinstance(ast, exp.Transaction):
            tx_op = TxOp.BEGIN
        elif isinstance(ast, (exp.Commit, exp.EndStatement)) or (
            isinstance(ast, exp.Alias)
            and isinstance(ast.this, exp.Column)
            and ast.this.name.upper() == "END"
            and ast.alias.upper() in ("TRANSACTION", "WORK")
        ):
            tx_op = TxOp.COMMIT
        elif isinstance(ast, exp.Rollback):
            sp = ast.args.get("savepoint")
            if sp:
                tx_op = SavepointOp("rollback_to", sp.name)
            else:
                tx_op = TxOp.ROLLBACK
        elif (isinstance(ast, exp.Column) and ast.name.upper() == "ABORT") or (
            isinstance(ast, exp.Alias)
            and isinstance(ast.this, exp.Column)
            and ast.this.name.upper() == "ABORT"
            and ast.alias.upper() in ("TRANSACTION", "WORK")
        ):
            tx_op = TxOp.ROLLBACK
        elif isinstance(ast, exp.Set):
            # SET AUTOCOMMIT = 0/OFF/FALSE → BEGIN, 1/ON/TRUE → COMMIT
            for item in ast.find_all(exp.SetItem):
                eq = item.this
                if eq and isinstance(eq, exp.EQ) and isinstance(eq.this, exp.Column):
                    if eq.this.name.upper() == "AUTOCOMMIT":
                        rhs = eq.expression
                        if isinstance(rhs, exp.Literal):
                            val_upper = str(rhs.this).upper()
                            if val_upper in ("0", "OFF", "FALSE"):
                                tx_op = TxOp.BEGIN
                            elif val_upper in ("1", "ON", "TRUE"):
                                tx_op = TxOp.COMMIT
                        elif isinstance(rhs, exp.Boolean):
                            tx_op = TxOp.COMMIT if rhs.this else TxOp.BEGIN
                        elif isinstance(rhs, (exp.Var, exp.Column)):
                            val_upper = rhs.name.upper()
                            if val_upper in ("OFF", "FALSE", "0"):
                                tx_op = TxOp.BEGIN
                            elif val_upper in ("ON", "TRUE", "1"):
                                tx_op = TxOp.COMMIT
            if tx_op is None:
                stmt_opaque = True
        elif isinstance(ast, exp.Copy):
            # COPY table FROM (write) / TO (read); COPY (subquery) TO → no table name
            tbl_node = ast.this
            if isinstance(tbl_node, exp.Schema):
                tbl_node = tbl_node.this  # COPY table(cols) → Schema wraps Table
            if isinstance(tbl_node, exp.Table):
                tbl_name = tbl_node.name
                if ast.args.get("kind"):  # kind=True means FROM (write into table)
                    write.add(tbl_name)
                else:
                    read.add(tbl_name)
            else:
                stmt_opaque = True
        elif isinstance(ast, exp.Command):
            # Unparsed/opaque statement (e.g. CALL proc(), DO ..., etc.)
            stmt_opaque = True
        else:
            # Collect lock intent across the entire statement (SELECT, UNION/set-op
            # branches, CTEs, subqueries).
            lock_intent = _extract_lock_intent_from_ast(ast)

            # CTE nodes are needed for alias filtering and data-modifying classification.
            ctes = list(ast.find_all(exp.CTE))

            # Advisory locks (PostgreSQL, MySQL)
            for call in ast.find_all(exp.Anonymous):
                name = str(call.this).lower()
                if name in (
                    "pg_advisory_lock",
                    "pg_advisory_xact_lock",
                    "pg_advisory_lock_shared",
                    "pg_advisory_xact_lock_shared",
                    "pg_try_advisory_lock",
                    "pg_try_advisory_xact_lock",
                    "pg_try_advisory_lock_shared",
                    "pg_try_advisory_xact_lock_shared",
                    "get_lock",
                ):
                    # Extract lock ID/name if it's a literal
                    if call.expressions:
                        lock_ids: list[str] = []
                        # For get_lock, the second argument is a timeout, not part of the ID
                        args_to_use = call.expressions[:1] if name == "get_lock" else call.expressions
                        for arg in args_to_use:
                            if isinstance(arg, exp.Literal):
                                lock_ids.append(str(arg.this))
                            elif isinstance(arg, exp.Neg) and isinstance(arg.this, exp.Literal):
                                lock_ids.append(f"-{arg.this.this}")
                            else:
                                lock_ids.append("?")
                        lock_id_str = ":".join(lock_ids)
                        write.add(f"advisory_lock:{lock_id_str}")
                        # Also emit a shared coarse advisory-lock resource so literal IDs
                        # (e.g. pg_advisory_lock(42)) always conflict with dynamic expressions
                        # (e.g. pg_advisory_lock(hashtext('foo')) or pg_advisory_lock(1 + 41)).
                        write.add("advisory_lock:__any__")
                        if "shared" in name:
                            lock_intent = _merge_lock_intent(lock_intent, LockIntent.SHARE)
                        else:
                            lock_intent = _merge_lock_intent(lock_intent, LockIntent.UPDATE)

            # Shared table visitor logic
            for t in ast.find_all(exp.Table):
                # Check for system versioning (FOR SYSTEM_TIME)
                version = t.find(exp.Version)
                if version:
                    clause = str(version)
                    # Standardize: sqlglot often translates to "FOR TIMESTAMP" in its internal representation
                    clause = clause.replace("FOR TIMESTAMP ", "FOR SYSTEM_TIME ")
                    # Extract only the predicate part
                    clause = clause.replace("FOR SYSTEM_TIME ", "").strip()
                    if stmt_temporal is None:
                        stmt_temporal = {}
                    stmt_temporal[t.name] = clause
                    if all_temporal is None:
                        all_temporal = {}
                    all_temporal[t.name] = clause

            # CTE alias occurrences that are proven query-local must not be
            # reported as tables (finding 1).  The same unqualified name may
            # still denote a physical table in another lexical scope.
            cte_aliases = {c.alias for c in ctes if c.alias}

            def _classify_node(node: Any, *, top_level: bool) -> None:
                """Add reads/writes for a single DML node into the shared sets."""
                if isinstance(node, exp.Insert):
                    tbl = node.this
                    if isinstance(tbl, exp.Schema):
                        tbl = tbl.this  # INSERT INTO t(cols) → Schema wraps Table
                    target_node = tbl if isinstance(tbl, exp.Table) else None
                    if target_node is not None:
                        write.add(target_node.name)
                        stmt_insert.add(target_node.name)
                        alt = node.args.get("alternative")
                        if alt is not None and str(alt).upper() == "REPLACE":
                            stmt_delete.add(target_node.name)
                    # Source tables: read every table except the INSERT target
                    # node itself.  Identity comparison (not name) preserves
                    # self-table INSERT...SELECT (read AND write of the same
                    # name), while still picking up sources referenced via a CTE
                    # (WITH src AS ... INSERT ... SELECT * FROM src).
                    for t in node.find_all(exp.Table):
                        if t is not target_node:
                            read.add(t.name)
                elif isinstance(node, (exp.Update, exp.Delete)):
                    if isinstance(node, exp.Update):
                        targets = _update_write_tables(node)
                    else:
                        targets = _delete_write_tables(node)
                    for name in targets:
                        write.add(name)
                        read.add(name)
                    if isinstance(node, exp.Delete):
                        stmt_delete.update(targets)
                    else:
                        alt = node.args.get("alternative")
                        if alt is not None and str(alt).upper() == "REPLACE":
                            stmt_delete.update(targets)
                    for t in node.find_all(exp.Table):
                        if t.name not in write:
                            read.add(t.name)
                elif isinstance(node, exp.Merge):
                    target = node.this
                    if isinstance(target, exp.Table):
                        write.add(target.name)
                        read.add(target.name)
                        for when in node.find_all(exp.When):
                            action = when.args.get("then")
                            if isinstance(action, exp.Insert):
                                stmt_insert.add(target.name)
                            elif isinstance(action, exp.Var) and action.name.upper() == "DELETE":
                                stmt_delete.add(target.name)
                    for t in node.find_all(exp.Table):
                        if t.name not in write:
                            read.add(t.name)
                elif isinstance(node, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
                    # SELECT ... INTO <table> creates and populates the target
                    # table — a write, not a read (classifying it as a read
                    # under-merges).  The INTO clause may sit on the top-level
                    # SELECT or on a SELECT inside a set operation.
                    into_target_ids: set[int] = set()
                    selects = [node] if isinstance(node, exp.Select) else node.find_all(exp.Select)
                    for select_node in selects:
                        into = select_node.args.get("into")
                        into_tbl = into.this if into is not None else None
                        if isinstance(into_tbl, exp.Table):
                            write.add(into_tbl.name)
                            into_target_ids.add(id(into_tbl))
                    for t in node.find_all(exp.Table):
                        if id(t) not in into_target_ids:
                            read.add(t.name)
                elif top_level:
                    # DDL, GRANT, etc. — conservatively treat as write.
                    for t in node.find_all(exp.Table):
                        write.add(t.name)

            # Classify data-modifying CTEs first so their write targets are in
            # the write set before the top-level node's source-read pass runs.
            for cte_node in ctes:
                inner = cte_node.this
                if isinstance(inner, (exp.Update, exp.Delete, exp.Insert, exp.Merge)):
                    _classify_node(inner, top_level=False)

            _classify_node(ast, top_level=True)

            # Drop only aliases whose every occurrence is proven query-local.
            # Writes are always physical targets (CTEs cannot be mutated by
            # INSERT/UPDATE/DELETE/MERGE), so a colliding write name survives.
            query_local = _query_local_cte_aliases(ast, cte_aliases, write)
            read -= query_local

            if not read and not write and tx_op is None:
                stmt_opaque = True

        all_read.update(read)
        all_write.update(write)
        all_delete.update(stmt_delete)
        all_insert.update(stmt_insert)
        all_lock_intent = _merge_lock_intent(all_lock_intent, lock_intent)
        if tx_op:
            all_tx_op = tx_op  # Take the last tx_op
        if stmt_opaque:
            all_opaque = True

        if len(non_null_exprs) > 1:
            per_stmt_results.append(
                _CachedSqlAccessResult(
                    frozenset(read),
                    frozenset(write),
                    lock_intent,
                    tx_op,
                    tuple(sorted(stmt_temporal.items())) if stmt_temporal else None,
                    ast,
                    frozenset(stmt_delete) if stmt_delete else None,
                    frozenset(stmt_insert) if stmt_insert else None,
                    stmt_opaque,
                    None,
                )
            )

    # For single-statement SQL, attach AST so callers can avoid re-parsing
    result_ast = first_ast if len(non_null_exprs) == 1 else None
    return _CachedSqlAccessResult(
        frozenset(all_read),
        frozenset(all_write),
        all_lock_intent,
        all_tx_op,
        tuple(sorted(all_temporal.items())) if all_temporal else None,
        result_ast,
        frozenset(all_delete) if all_delete else None,
        frozenset(all_insert) if all_insert else None,
        all_opaque,
        tuple(per_stmt_results) if len(per_stmt_results) > 1 else None,
    )


@functools.lru_cache(maxsize=1024)
def _parse_sql_access_cached(sql: str) -> _CachedSqlAccessResult:
    result = _sqlglot_parse(sql)
    return result if result is not None else _OPAQUE_CACHED


def parse_sql_access(sql: str) -> SqlAccessResult:
    """Extract table access info from a SQL statement (bounded LRU-cached).

    Returns fresh mutable sets materialized from the immutable cache so callers
    can rely on ``isinstance(r, set)`` without mutating cached entries.
    """
    return _materialize_sql_access(_parse_sql_access_cached(sql))


def _extract_single_insert_table(  # pyright: ignore[reportUnusedFunction]  # imported by SQL cursor modules
    operation: str,
) -> str | None:
    """Return the target table name for a single-statement INSERT, or None.

    Uses the cached sqlglot AST so leading comments, CTEs (``WITH ... INSERT``),
    and quoted/hyphenated identifiers are handled accurately.
    """
    access = _parse_sql_access_cached(operation)
    if access.statements is not None or access.ast is None or not access.insert_tables:
        return None
    if len(access.insert_tables) != 1:
        return None
    try:
        from sqlglot import exp  # type: ignore[import-untyped]
    except ImportError:
        return None
    if not isinstance(access.ast, exp.Insert):
        return None
    return next(iter(access.insert_tables))


def _extract_single_update_table(  # pyright: ignore[reportUnusedFunction]  # imported by SQL cursor modules
    operation: str,
) -> str | None:
    """Return the target table name for a single-statement UPDATE, or None.

    Returns ``None`` for compound/multi-statement SQL so callers never release
    locks on 0-row reports from a compound batch.
    """
    access = _parse_sql_access_cached(operation)
    if access.statements is not None or access.ast is None or not access.write_tables:
        return None
    if len(access.write_tables) != 1:
        return None
    try:
        from sqlglot import exp  # type: ignore[import-untyped]
    except ImportError:
        return None
    if not isinstance(access.ast, exp.Update):
        return None
    return next(iter(access.write_tables))
