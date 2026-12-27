"""Row-level predicate extraction for SQL conflict detection.

Extracts WHERE clause equality predicates and IN-list predicates from SQL
statements. Provides functions to determine if two operations on the same
table target disjoint rows (enabling finer-grained conflict detection than
table-level).

Requires sqlglot for SQL parsing; returns empty results if unavailable.

Design note (z3/SMT): We use simple value comparison and set disjointness
rather than an SMT solver like z3 because:
  1. ORM SQL is overwhelmingly equality lookups (WHERE id = ?) and IN-lists
     (WHERE id IN (?, ?, ?)) — the 95% case needs no solver.
  2. z3 adds ~50ms per check vs nanoseconds for set operations, which matters
     on the hot path (every SQL execute call).
  3. z3-solver is a ~200MB dependency, heavy for a testing library.
  4. Encoding SQL types (VARCHAR, DECIMAL, timestamps, NULL three-valued logic)
     into z3 sorts is error-prone and a maintenance burden.
  5. The fallback is safe: unhandled predicates (ranges, OR, subqueries) fall
     back to table-level conflict detection, which is conservative but sound.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

# Strict ASCII numeric pattern so strings like '01', '1.00', '-5', '1e0'
# canonicalize consistently with numeric literals (e.g. SQLite affinity
# coerces WHERE id = '01' to integer 1), without matching Python underscores.
_RE_NUMERIC_STR = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")

# Maximum number of values in an IN-list before falling back to table-level.
_MAX_IN_LIST_SIZE = 32

# Maximum total expansion (cross-product of all IN-lists) before falling back.
_MAX_EXPANSION = 64


@dataclass(frozen=True)
class EqualityPredicate:
    """A simple WHERE column = literal predicate."""

    column: str
    value: str  # string representation of the literal


@dataclass(frozen=True)
class InListPredicate:
    """A WHERE column IN (v1, v2, ...) predicate."""

    column: str
    values: frozenset[str]


Predicate = EqualityPredicate | InListPredicate


def _parse_sqlglot_one(sql: str) -> Any | None:
    """Parse a single SQL statement with dialect fallbacks matching ``_sql_parsing``."""
    try:
        import sqlglot  # type: ignore[import-untyped]
        from sqlglot import errors as sqlglot_errors  # type: ignore[import-untyped]
    except ImportError:
        return None

    from frontrun._sql_parsing import _has_unquoted_backtick

    dialects: tuple[str | None, ...]
    if _has_unquoted_backtick(sql):
        dialects = ("mysql", None)
    elif "FOR SYSTEM_TIME" in sql.upper():
        dialects = (None, "tsql", "mysql")
    else:
        dialects = (None, "mysql")

    for dialect in dialects:
        try:
            return sqlglot.parse_one(sql, read=dialect) if dialect is not None else sqlglot.parse_one(sql)
        except (sqlglot_errors.ParseError, sqlglot_errors.TokenError):
            continue
    return None


def extract_equality_predicates(sql: str, *, ast: Any | None = None) -> list[Predicate]:
    """Extract equality and IN-list predicates from a SQL WHERE clause.

    Extracts conjuncts (ANDed together) of these forms:
    - ``column = literal`` → :class:`EqualityPredicate`
    - ``column IN (lit1, lit2, ...)`` → :class:`InListPredicate`

    Returns empty list for OR, BETWEEN, subqueries, function calls, etc.
    IN-lists with non-literal values or exceeding :data:`_MAX_IN_LIST_SIZE`
    are skipped (falls back to table-level).

    If *ast* is provided (a pre-parsed sqlglot AST), it is used directly
    instead of re-parsing *sql*.
    """
    if ast is not None:
        return _extract_from_ast(ast)

    parsed = _parse_sqlglot_one(sql)
    if parsed is None:
        return []
    return _extract_from_ast(parsed)


def _canonicalize_numeric_literal(raw: str) -> str:
    """Canonicalize numeric SQL literals so ``1``, ``01``, and ``1.00`` match."""
    stripped = raw.strip()
    if not _RE_NUMERIC_STR.match(stripped):
        return raw
    try:
        dec = Decimal(stripped)
        if not dec.is_finite():
            return raw
        if dec == 0:
            return "0"
        # Avoid unbounded memory expansion on huge exponents like '1e999999'.
        exp_val = dec.as_tuple().exponent
        if isinstance(exp_val, int) and abs(exp_val) > 1000:
            return raw
        dec = dec.normalize()
        if dec == dec.to_integral_value():
            return str(int(dec))
        return format(dec, "f")
    except (InvalidOperation, OverflowError, ValueError):
        return raw


def _literal_value(node: Any) -> str | None:
    """Return a canonical literal string value, unwrapping a leading unary minus.

    sqlglot parses ``-5`` as ``Neg(Literal(5))`` rather than ``Literal("-5")``.
    Treating only bare ``Literal`` nodes as values silently drops negative keys
    (negative balances, offsets, sentinel ids), collapsing disjoint negative
    rows to a table-level resource.  Also canonicalizes numeric-looking string
    literals (e.g. ``'01'`` -> ``'1'``) to stay sound under database type
    coercion (SQLite integer affinity).  Returns ``None`` for non-literal
    values so callers fall back to table-level as before.
    """
    from sqlglot import exp  # type: ignore[import-untyped]

    if isinstance(node, exp.Neg) and isinstance(node.this, exp.Literal):
        raw = "-" + str(node.this.this)
        if node.this.is_number or _RE_NUMERIC_STR.match(raw.strip()):
            return _canonicalize_numeric_literal(raw)
        return raw
    if isinstance(node, exp.Literal):
        raw = str(node.this)
        if node.is_number or _RE_NUMERIC_STR.match(raw.strip()):
            return _canonicalize_numeric_literal(raw)
        return raw
    return None


def _extract_from_ast(ast: object) -> list[Predicate]:
    """Internal helper to extract predicates from a parsed AST."""
    try:
        from sqlglot import exp  # type: ignore[import-untyped]
    except ImportError:
        return []

    if not hasattr(ast, "find"):
        return []
    # Only consider a WHERE clause attached directly to the top-level
    # statement.  Using ``ast.find(exp.Where)`` (a whole-tree DFS) would pick
    # up WHERE clauses nested inside subqueries — e.g.
    # ``UPDATE counters SET value = (SELECT value FROM counters WHERE id = 1)``
    # is a full-table write, but the subquery's ``id = 1`` would wrongly be
    # reported as the outer statement's row identity (finding 2).  Reading the
    # statement node's own ``where`` arg keeps subquery predicates from leaking.
    where = ast.args.get("where") if hasattr(ast, "args") else None  # type: ignore[union-attr]
    if not isinstance(where, exp.Where):
        return []

    predicates: list[Predicate] = []
    predicate_expr = where.this

    # Flatten ANDs into individual conjuncts
    conjuncts: Sequence[exp.Expr]
    if isinstance(predicate_expr, exp.And):
        conjuncts = list(predicate_expr.flatten())
    else:
        conjuncts = [predicate_expr]

    for conjunct in conjuncts:
        if isinstance(conjunct, exp.EQ):
            left, right = conjunct.this, conjunct.expression
            # Normalize: column on left, literal on right; fold column case
            if isinstance(left, exp.Column):
                value = _literal_value(right)
                if value is not None:
                    predicates.append(EqualityPredicate(left.name.lower(), value))
            elif isinstance(right, exp.Column):
                value = _literal_value(left)
                if value is not None:
                    predicates.append(EqualityPredicate(right.name.lower(), value))
        elif isinstance(conjunct, exp.In):
            col = conjunct.this
            if not isinstance(col, exp.Column):
                continue
            expressions = conjunct.expressions
            if not expressions or len(expressions) > _MAX_IN_LIST_SIZE:
                continue
            values: set[str] = set()
            all_literals = True
            for expr in expressions:
                value = _literal_value(expr)
                if value is not None:
                    values.add(value)
                else:
                    all_literals = False
                    break
            if all_literals and values:
                predicates.append(InListPredicate(col.name.lower(), frozenset(values)))

    return predicates


def _has_complex_structure(ast: Any, exp: Any) -> bool:
    """Return True if *ast* contains constructs unsafe for single-table row narrowing."""
    if isinstance(ast, (exp.Union, exp.Intersect, exp.Except)):
        return True
    if any(
        ast.find(node_type) is not None
        for node_type in (exp.Subquery, exp.Join, exp.With, exp.CTE, exp.Union, exp.Intersect, exp.Except)
    ):
        return True
    # More than one table reference (e.g. implicit comma-join ``FROM a, b`` or self-join)
    table_count = 0
    for _ in ast.find_all(exp.Table):
        table_count += 1
        if table_count > 1:
            return True
    return False


def extract_row_level_access(sql: str, *, ast: Any | None = None) -> list[list[EqualityPredicate]] | None:
    """Extract row-level access patterns from a SQL statement.

    Handles:
    - SELECT/UPDATE/DELETE with WHERE clauses (via ``extract_equality_predicates``)
    - INSERT INTO ... VALUES (...) with multiple rows.

    Returns a list of rows, where each row is a list of :class:`EqualityPredicate`
    representing column values for that row. Returns ``None`` if row-level
    access could not be extracted (falls back to table-level).

    If *ast* is provided (a pre-parsed sqlglot AST), it is used directly
    instead of re-parsing *sql*.
    """
    try:
        from sqlglot import exp  # type: ignore[import-untyped]
    except ImportError:
        return None

    if ast is None:
        ast = _parse_sqlglot_one(sql)
        if ast is None:
            return None

    # Refuse row-level narrowing for joins, subqueries, CTEs, set-ops, or multi-table queries.
    if _has_complex_structure(ast, exp):
        return None

    # 1. Handle INSERT INTO ... VALUES (...)
    if isinstance(ast, exp.Insert) and isinstance(ast.expression, exp.Values):
        # INSERT OR REPLACE / REPLACE INTO may delete an arbitrary conflicting
        # row matching any UNIQUE constraint.  Fall back to table-level access.
        alt = ast.args.get("alternative")
        if alt is not None and str(alt).upper() == "REPLACE":
            return None
        # ON CONFLICT ... DO UPDATE / ON DUPLICATE KEY UPDATE may mutate rows
        # outside the inserted key tuple (e.g. changing a conflict/unique column).
        # Fall back conservatively to table-level access.
        conflict = ast.args.get("conflict")
        if conflict is not None and conflict.args.get("expressions"):
            return None
        # Extract columns from Schema if available
        if isinstance(ast.this, exp.Schema):
            columns = [c.name.lower() for c in ast.this.expressions]
        else:
            # Table without explicit columns — cannot reliably map values to columns
            return None

        rows: list[list[EqualityPredicate]] = []
        expected_colset: tuple[str, ...] | None = None
        for tuple_expr in ast.expression.expressions:
            if not isinstance(tuple_expr, exp.Tuple):
                return None
            if len(tuple_expr.expressions) != len(columns):
                return None

            row_preds: list[EqualityPredicate] = []
            for col, val_expr in zip(columns, tuple_expr.expressions, strict=True):
                # Non-literal values (e.g. function call NOW()) are skipped for row-level
                value = _literal_value(val_expr)
                if value is not None:
                    row_preds.append(EqualityPredicate(col, value))
            if not row_preds:
                # Any row without literal predicates makes partial narrowing unsound.
                return None
            row_colset = tuple(sorted(p.column for p in row_preds))
            if expected_colset is None:
                expected_colset = row_colset
            elif row_colset != expected_colset:
                # Mismatched predicate column sets across rows: fall back to table-level.
                return None
            rows.append(row_preds)

        return rows if rows else None

    # 2. Handle WHERE clauses (SELECT, UPDATE, DELETE)
    preds = _extract_from_ast(ast)
    if preds:
        # An UPDATE that mutates a column referenced in its own WHERE predicate
        # changes which row-key bucket the row occupies (e.g. status='pending' ->
        # status='done'), so narrowing to the old WHERE key would miss conflicts
        # with readers/writers targeting the new value. Fall back to table-level.
        if isinstance(ast, exp.Update):
            # UPDATE OR REPLACE may delete an arbitrary conflicting row matching
            # any UNIQUE constraint.  Fall back to table-level access.
            alt = ast.args.get("alternative")
            if alt is not None and str(alt).upper() == "REPLACE":
                return None
            mutated_cols: set[str] = set()
            for assignment in ast.args.get("expressions") or []:
                if isinstance(assignment, exp.EQ):
                    lhs = assignment.this
                    if isinstance(lhs, exp.Column):
                        mutated_cols.add(lhs.name.lower())
                    elif isinstance(lhs, exp.Tuple):
                        for elem in lhs.expressions:
                            if isinstance(elem, exp.Column):
                                mutated_cols.add(elem.name.lower())
            if any(p.column in mutated_cols for p in preds):
                return None
        return expand_predicate_rows(preds)

    return None


def expand_predicate_rows(preds: list[Predicate]) -> list[list[EqualityPredicate]] | None:
    """Expand IN-list predicates into per-row equality predicate sets.

    Returns a list of predicate combinations, each representing one row.
    Each combination is suitable for passing to ``_sql_resource_id()``.

    Returns ``None`` if expansion would exceed :data:`_MAX_EXPANSION`
    (caller should fall back to table-level).

    Examples::

        WHERE id = 1           → [[(id, 1)]]
        WHERE id IN (1, 2)     → [[(id, 1)], [(id, 2)]]
        WHERE id IN (1, 2) AND region = 'us'
            → [[(region, us), (id, 1)], [(region, us), (id, 2)]]
    """
    equalities = [p for p in preds if isinstance(p, EqualityPredicate)]
    in_lists = [p for p in preds if isinstance(p, InListPredicate)]

    if not in_lists:
        return [equalities] if equalities else None

    # Check expansion size before computing cross product
    total = 1
    for il in in_lists:
        total *= len(il.values)
        if total > _MAX_EXPANSION:
            return None

    # Generate cross product of IN-list values
    from itertools import product

    value_lists = [sorted(il.values) for il in in_lists]
    columns = [il.column for il in in_lists]

    rows: list[list[EqualityPredicate]] = []
    for combo in product(*value_lists):
        row = list(equalities)
        for col, val in zip(columns, combo, strict=True):
            row.append(EqualityPredicate(col, val))
        rows.append(row)

    return rows


def can_use_row_level(
    table: str,
    predicates_a: list[Predicate],
    predicates_b: list[Predicate],
    pk_columns: set[str] | None,
) -> bool:
    """Can we safely use row-level ObjectIds for these two operations?

    Row-level is sound when both operations have equality or IN-list
    predicates on ALL primary key columns.  Falls back to table-level
    otherwise.
    """
    if not predicates_a or not predicates_b:
        return False  # one has no WHERE → full table scan
    if pk_columns is None:
        return False  # unknown schema → conservative

    cols_a = {p.column for p in predicates_a}
    cols_b = {p.column for p in predicates_b}

    # Both must have predicates on ALL primary key columns
    return pk_columns <= cols_a and pk_columns <= cols_b


def pk_predicates_disjoint(
    preds_a: list[Predicate],
    preds_b: list[Predicate],
) -> bool:
    """Are two sets of PK predicates provably disjoint?

    Handles both equality predicates (single value) and IN-list predicates
    (set of values). True if any shared column's value sets are disjoint.

    E.g., ``(id=1)`` vs ``(id=2)`` → True.
         ``(id IN (1,2,3))`` vs ``(id IN (4,5,6))`` → True.
         ``(id IN (1,2,3))`` vs ``(id=2)`` → False (2 overlaps).
         ``(id=1)`` vs ``(id=1)`` → False (same row).
    """

    def _values_set(preds: list[Predicate]) -> dict[str, set[str]]:
        m: dict[str, set[str]] = {}
        for p in preds:
            if isinstance(p, EqualityPredicate):
                m.setdefault(p.column, set()).add(p.value)
            else:
                m.setdefault(p.column, set()).update(p.values)
        return m

    a_map = _values_set(preds_a)
    b_map = _values_set(preds_b)
    for col in a_map:
        if col in b_map and a_map[col].isdisjoint(b_map[col]):
            return True
    return False
