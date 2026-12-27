---- MODULE SuppressionSafety ----
(***************************************************************************
 Verifies the endpoint-suppression and conservative database-write fallback
 mechanism in frontrun/_sql_cursor.py is safe.

 When cursor.execute() fires:
   1. parse_sql_access(sql) runs.
   2. For every non-TX statement:
      - If parsing succeeds with tables: reports read on __database__ plus
        table/row accesses, and suppresses coarser socket-level endpoint I/O.
      - If parsing fails or is opaque (no tables): reports a conservative
        database-wide WRITE on __database__ (which conflicts with every other
        statement's __database__ read/write), and suppresses endpoint I/O.
   3. For TX control (BEGIN/COMMIT/ROLLBACK): handled by transaction state
      machinery and suppresses endpoint I/O.
   4. The original execute() runs while endpoint suppression is active.
   5. Endpoint suppression is reset in the finally block.

 This spec models ground-truth operations (stmt + target table) separately
 from arbitrary parser outputs and verifies:
   - SuppressionSafe: when the parser classifies both operations accurately,
     effective conflict detection catches every ground-truth conflict.
   - OpaqueFallbackConflictsAll: when either operation fails to parse or is
     opaque (reports database-wide write), effective conflict detection
     conservatively reports a conflict with every other SQL operation.
 ***************************************************************************)

EXTENDS FiniteSets, TLC

CONSTANTS
    Tables,
    StmtTypes

(* --------------------------------------------------------------------------
   Parser output model (matching _sql_cursor.py:_report_single_sql_access)
   -------------------------------------------------------------------------- *)

ParserOutputs == [
    tables_read  : SUBSET Tables,
    tables_write : SUBSET Tables,
    parsed       : BOOLEAN
]

\* Ground-truth operations (stmt type + true table) and parser outputs
VARIABLES op1_stmt, op1_table, op1_parse, op2_stmt, op2_table, op2_parse, checked

vars == <<op1_stmt, op1_table, op1_parse, op2_stmt, op2_table, op2_parse, checked>>

(* --------------------------------------------------------------------------
   Correct parse output for each statement type and true table (ground truth)
   -------------------------------------------------------------------------- *)

CorrectReads(stmt, table) ==
    IF stmt \in {"SELECT", "UPDATE", "DELETE"} THEN {table} ELSE {}

CorrectWrites(stmt, table) ==
    IF stmt \in {"INSERT", "UPDATE", "DELETE"} THEN {table} ELSE {}

(* --------------------------------------------------------------------------
   SQL-level reporting + conservative __database__ write fallback
   -------------------------------------------------------------------------- *)

\* Is this parse opaque (failed to parse or extracted no tables)?
IsOpaque(parse) ==
    ~parse.parsed \/ (parse.tables_read \union parse.tables_write) = {}

\* _sql_cursor.py reports __database__ as "write" when opaque, "read" otherwise.
\* Two operations conflict on __database__ iff at least one is opaque.
DatabaseResourceConflict(parse1, parse2) ==
    IsOpaque(parse1) \/ IsOpaque(parse2)

\* Table-level conflict: same table with at least one write
TableLevelConflict(parse1, parse2) ==
    \E t \in Tables :
        /\ (t \in parse1.tables_read \/ t \in parse1.tables_write)
        /\ (t \in parse2.tables_read \/ t \in parse2.tables_write)
        /\ (t \in parse1.tables_write \/ t \in parse2.tables_write)

\* Effective conflict detection after endpoint suppression
EffectiveConflict ==
    DatabaseResourceConflict(op1_parse, op2_parse)
    \/ TableLevelConflict(op1_parse, op2_parse)

(* --------------------------------------------------------------------------
   State Machine
   -------------------------------------------------------------------------- *)

Init ==
    /\ op1_stmt  \in StmtTypes
    /\ op1_table \in Tables
    /\ op2_stmt  \in StmtTypes
    /\ op2_table \in Tables
    /\ op1_parse \in ParserOutputs
    /\ op2_parse \in ParserOutputs
    /\ checked = FALSE

Check ==
    /\ checked = FALSE
    /\ checked' = TRUE
    /\ UNCHANGED <<op1_stmt, op1_table, op1_parse, op2_stmt, op2_table, op2_parse>>

Next == Check

Spec == Init /\ [][Next]_vars

(* --------------------------------------------------------------------------
   INVARIANTS
   -------------------------------------------------------------------------- *)

IsCorrectParse(parse, stmt, table) ==
    /\ parse.parsed
    /\ parse.tables_read  = CorrectReads(stmt, table)
    /\ parse.tables_write = CorrectWrites(stmt, table)

\* Ground truth conflict derived strictly from the true operations (never from parser output)
GroundTruthConflict ==
    /\ op1_table = op2_table
    /\ (CorrectWrites(op1_stmt, op1_table) /= {} \/ CorrectWrites(op2_stmt, op2_table) /= {})

\* INVARIANT 1: Accurate parses catch every ground-truth conflict even with endpoint suppressed
SuppressionSafe ==
    (IsCorrectParse(op1_parse, op1_stmt, op1_table) /\ IsCorrectParse(op2_parse, op2_stmt, op2_table))
    => (GroundTruthConflict => EffectiveConflict)

\* INVARIANT 2: Parse failure or empty-table-set parse conservatively conflicts
\* with all operations. Stated directly from parser fields (not reusing
\* `IsOpaque`) so weakening `IsOpaque` cannot satisfy this invariant vacuously.
ParseUnusable(parse) ==
    ~parse.parsed \/ (parse.tables_read \union parse.tables_write) = {}

OpaqueFallbackConflictsAll ==
    (ParseUnusable(op1_parse) \/ ParseUnusable(op2_parse))
    => EffectiveConflict

AllInvariants ==
    /\ SuppressionSafe
    /\ OpaqueFallbackConflictsAll

====
