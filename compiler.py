"""
stage3/compiler.py
──────────────────
Stage 3 — Rule-Based SQL Compiler

Consumes the clean_ir produced by stage2.pipeline.run() and compiles
it deterministically into executable SQL. No model inference occurs here.

WHERE IT SITS
─────────────
  stage2.pipeline.run()
        ↓ result.clean_ir   ← guaranteed complete, all fields present
  [ stage3.compiler.compile() ]
        ↓
  SQLResult.sql             ← executable SQL string
  SQLResult.params          ← bound parameter values (safe, no injection)


CLEAN IR CONTRACT (what Stage 3 expects from Stage 2)
──────────────────────────────────────────────────────
  {
    "intent":     str,           SELECT | AGGREGATION | EXISTS
    "relations":  list[str],     table names, first = primary
    "projection": list[str],     column names or COUNT(ALL) or *
    "filters":    list[dict],    {column, op, value}
    "group_by":   list[str],     GROUP BY columns
    "having":     dict | None,   {metric, column, op, value}
    "order_by":   dict | None,   {column, direction}
    "joins":      list[dict],    {table_a, col_a, table_b, col_b, on}
    "distinct":   bool,
    "limit":      int | None,
  }


USAGE
─────
  from stage2.pipeline import run as stage2_run
  from stage2.dataset_adapter import adapt
  from stage3.compiler import compile_ir

  adapted   = adapt(dataset_record)
  s2_result = stage2_run(adapted.nl_query, adapted.canonical_ir)

  if s2_result.is_valid and s2_result.confidence >= 0.60:
      sql_result = compile_ir(s2_result.clean_ir)
      print(sql_result.sql)
      print(sql_result.params)
"""

from dataclasses import dataclass, field
from typing import Any
import re


# ── Operator → SQL mapping ────────────────────────────────────────────────────

_OP_SQL = {
    "EQ":          "= ?",
    "NEQ":         "!= ?",
    "GT":          "> ?",
    "GTE":         ">= ?",
    "LT":          "< ?",
    "LTE":         "<= ?",
    "LIKE":        "LIKE ?",
    "IN":          "IN (?)",           # expanded at render time
    "NOT_IN":      "NOT IN (?)",
    "IS_NULL":     "IS NULL",
    "IS_NOT_NULL": "IS NOT NULL",
    "BETWEEN":     "BETWEEN ? AND ?",
    "LAST_N":      ">= ?",             # resolved to date arithmetic
    "IN_YEAR":     "BETWEEN ? AND ?",  # resolved to year boundaries
}

_METRIC_SQL = {
    "COUNT": "COUNT",
    "SUM":   "SUM",
    "AVG":   "AVG",
    "MIN":   "MIN",
    "MAX":   "MAX",
}


# ── Output ────────────────────────────────────────────────────────────────────

@dataclass
class SQLResult:
    """
    Output of Stage 3 compilation.

    Attributes
    ----------
    sql        : str        Executable SQL with ? placeholders.
    params     : list[Any]  Bound values in placeholder order.
    clean_ir   : dict       The clean_ir that was compiled (for tracing).
    warnings   : list[str]  Non-fatal issues detected during compilation.
    success    : bool       False if compilation was blocked (invalid IR gate).
    error      : str | None Reason if success is False.
    """
    sql:      str
    params:   list[Any]
    clean_ir: dict
    warnings: list[str]
    success:  bool        = True
    error:    str | None  = None


# ── Clause builders ───────────────────────────────────────────────────────────

def _build_select(clean_ir: dict) -> tuple[str, list]:
    """Build SELECT ... clause."""
    distinct   = clean_ir["distinct"]
    projection = clean_ir["projection"]
    intent     = clean_ir["intent"]

    kw = "SELECT DISTINCT" if distinct else "SELECT"

    if not projection or projection == ["*"]:
        return f"{kw} *", []

    cols = []
    for col in projection:
        # COUNT(ALL) → COUNT(*)
        if col.upper() in ("COUNT(ALL)", "COUNT(*)"):
            cols.append("COUNT(*)")
        else:
            cols.append(col)

    # For AGGREGATION intent with group_by, wrap non-grouped projections
    group_by = clean_ir.get("group_by", [])
    if intent == "AGGREGATION" and group_by:
        wrapped = []
        for col in cols:
            if col in group_by or col.startswith("COUNT("):
                wrapped.append(col)
            else:
                # Default: include as-is; Stage 2 should have caught mismatches
                wrapped.append(col)
        cols = wrapped

    return f"{kw} {', '.join(cols)}", []


def _build_from(clean_ir: dict) -> str:
    """Build FROM clause using primary relation (first in relations list)."""
    relations = clean_ir["relations"]
    if not relations:
        return "FROM unknown_table"    # should never reach here if Stage 2 is correct
    return f"FROM {relations[0]}"


def _build_joins(clean_ir: dict) -> tuple[str, list]:
    """Build JOIN ... ON clauses from joins list."""
    joins   = clean_ir["joins"]
    clauses = []

    for j in joins:
        on = j.get("on", "")
        if not on:
            # Reconstruct from col_a / col_b if 'on' missing
            ta   = j.get("table_a", "")
            ca   = j.get("col_a", "")
            tb   = j.get("table_b", "")
            cb   = j.get("col_b", "")
            on   = f"{ta}.{ca} = {tb}.{cb}" if ta and tb else ""

        # Determine which table is NOT the primary table
        primary   = clean_ir["relations"][0] if clean_ir["relations"] else ""
        join_tbl  = j.get("table_b") or j.get("table_a", "")
        if join_tbl == primary:
            join_tbl = j.get("table_a") or j.get("table_b", "")

        if join_tbl and on:
            clauses.append(f"JOIN {join_tbl} ON {on}")

    return "\n".join(clauses), []


def _build_where(clean_ir: dict) -> tuple[str, list]:
    """Build WHERE clause from filters list."""
    filters = clean_ir["filters"]
    if not filters:
        return "", []

    conditions = []
    params     = []

    for f in filters:
        col = f.get("column", "")
        op  = f.get("op", "EQ").upper()
        val = f.get("value")

        if op == "IS_NULL":
            conditions.append(f"{col} IS NULL")

        elif op == "IS_NOT_NULL":
            conditions.append(f"{col} IS NOT NULL")

        elif op == "IN":
            if isinstance(val, list):
                placeholders = ", ".join(["?"] * len(val))
                conditions.append(f"{col} IN ({placeholders})")
                params.extend(val)
            else:
                conditions.append(f"{col} = ?")
                params.append(val)

        elif op == "NOT_IN":
            if isinstance(val, list):
                placeholders = ", ".join(["?"] * len(val))
                conditions.append(f"{col} NOT IN ({placeholders})")
                params.extend(val)
            else:
                conditions.append(f"{col} != ?")
                params.append(val)

        elif op == "BETWEEN":
            if isinstance(val, list) and len(val) == 2:
                conditions.append(f"{col} BETWEEN ? AND ?")
                params.extend(val)
            else:
                conditions.append(f"{col} = ?")
                params.append(val)

        elif op == "LAST_N":
            # val = {"n": int, "unit": str}
            if isinstance(val, dict):
                n    = val.get("n", 1)
                unit = val.get("unit", "DAY").upper()
                # Standard SQL date arithmetic
                conditions.append(f"{col} >= DATE('now', '-{n} {unit}')")
            else:
                conditions.append(f"{col} >= ?")
                params.append(val)

        elif op == "IN_YEAR":
            year = int(val) if val else 2000
            conditions.append(f"{col} BETWEEN ? AND ?")
            params.append(f"{year}-01-01 00:00:00")
            params.append(f"{year}-12-31 23:59:59")

        else:
            sql_op = _OP_SQL.get(op, "= ?")
            conditions.append(f"{col} {sql_op}")
            if "?" in sql_op:
                params.append(val)

    if not conditions:
        return "", []

    return "WHERE " + "\n  AND ".join(conditions), params


def _build_group_by(clean_ir: dict) -> str:
    """Build GROUP BY clause."""
    group_by = clean_ir["group_by"]
    if not group_by:
        return ""
    return "GROUP BY " + ", ".join(group_by)


def _build_having(clean_ir: dict) -> tuple[str, list]:
    """Build HAVING clause from having dict."""
    having = clean_ir["having"]
    if not having:
        return "", []

    metric = _METRIC_SQL.get(having.get("metric", "COUNT"), "COUNT")
    col    = having.get("column", "*")
    op     = having.get("op", "GTE")
    val    = having.get("value")

    # COUNT(ALL) → COUNT(*)
    if col.upper() in ("ALL", "*"):
        col = "*"

    sql_op_map = {
        "EQ": "=", "NEQ": "!=",
        "GT": ">", "GTE": ">=",
        "LT": "<", "LTE": "<=",
    }
    sql_op = sql_op_map.get(op, ">=")

    return f"HAVING {metric}({col}) {sql_op} ?", [val]


def _build_order_by(clean_ir: dict) -> str:
    """Build ORDER BY clause."""
    order_by = clean_ir["order_by"]
    if not order_by:
        return ""

    col       = order_by.get("column", "")
    direction = order_by.get("direction", "ASC").upper()

    if not col:
        return ""

    # COUNT(*) in ORDER BY is valid for aggregation queries
    return f"ORDER BY {col} {direction}"


def _build_limit(clean_ir: dict) -> str:
    """Build LIMIT clause."""
    limit = clean_ir["limit"]
    if limit is None:
        return ""
    return f"LIMIT {int(limit)}"


# ── Assembler ─────────────────────────────────────────────────────────────────

def _assemble(clauses: list[str]) -> str:
    """Join non-empty clauses into a formatted SQL string."""
    return "\n".join(c for c in clauses if c.strip()) + ";"


# ── Gate check ────────────────────────────────────────────────────────────────

def _gate_check(clean_ir: dict, confidence: float) -> str | None:
    """
    Hard gate before compilation.
    Returns an error string if compilation should be blocked, else None.
    """
    if not clean_ir.get("relations"):
        return "Cannot compile: no relations in clean_ir."
    if confidence < 0.40:
        return f"Cannot compile: confidence {confidence:.2f} is below minimum threshold 0.40."
    return None


# ── Public API ────────────────────────────────────────────────────────────────

def compile_ir(clean_ir: dict, confidence: float = 1.0) -> SQLResult:
    """
    Compile a validated clean_ir dict from Stage 2 into executable SQL.

    Parameters
    ----------
    clean_ir   : dict
        The clean_ir field from Stage2Result. Must have all guaranteed fields.
    confidence : float
        The confidence score from Stage2Result. Used for gate checking.

    Returns
    -------
    SQLResult
        .sql     — formatted SQL string with ? placeholders
        .params  — list of bound parameter values in order
        .success — False if gate check failed
        .error   — reason string if success is False
    """
    warnings: list[str] = []

    # ── Gate ─────────────────────────────────────────────────────────────────
    gate_error = _gate_check(clean_ir, confidence)
    if gate_error:
        return SQLResult(sql="", params=[], clean_ir=clean_ir,
                         warnings=warnings, success=False, error=gate_error)

    params: list[Any] = []

    # ── SELECT ────────────────────────────────────────────────────────────────
    select_clause, _ = _build_select(clean_ir)

    # ── FROM ─────────────────────────────────────────────────────────────────
    from_clause = _build_from(clean_ir)

    # ── JOINs ────────────────────────────────────────────────────────────────
    join_clause, _ = _build_joins(clean_ir)

    # ── WHERE ────────────────────────────────────────────────────────────────
    where_clause, where_params = _build_where(clean_ir)
    params.extend(where_params)

    # ── GROUP BY ─────────────────────────────────────────────────────────────
    group_clause = _build_group_by(clean_ir)

    # ── HAVING ───────────────────────────────────────────────────────────────
    having_clause, having_params = _build_having(clean_ir)
    params.extend(having_params)

    # ── Warn: HAVING without GROUP BY ────────────────────────────────────────
    if having_clause and not group_clause:
        warnings.append("HAVING clause compiled without GROUP BY — "
                         "valid only for global aggregation.")

    # ── ORDER BY ─────────────────────────────────────────────────────────────
    order_clause = _build_order_by(clean_ir)

    # ── LIMIT ────────────────────────────────────────────────────────────────
    limit_clause = _build_limit(clean_ir)

    # ── EXISTS wrapper ───────────────────────────────────────────────────────
    intent = clean_ir.get("intent", "SELECT")
    if intent == "EXISTS":
        inner = _assemble([
            select_clause, from_clause, join_clause,
            where_clause, group_clause, having_clause,
            order_clause, limit_clause,
        ])
        sql = f"SELECT EXISTS (\n  {inner.replace(chr(10), chr(10) + '  ')}\n);"
    else:
        sql = _assemble([
            select_clause, from_clause, join_clause,
            where_clause, group_clause, having_clause,
            order_clause, limit_clause,
        ])

    return SQLResult(
        sql      = sql,
        params   = params,
        clean_ir = clean_ir,
        warnings = warnings,
        success  = True,
        error    = None,
    )


# ── Convenience: run full pipeline from dataset record ────────────────────────

def compile_from_stage2(stage2_result, min_confidence: float = 0.60) -> SQLResult:
    """
    Convenience wrapper: compile directly from a Stage2Result object.

    Parameters
    ----------
    stage2_result  : Stage2Result from stage2.pipeline.run()
    min_confidence : float  Gate threshold (default 0.60)

    Returns
    -------
    SQLResult
    """
    if not stage2_result.is_valid:
        return SQLResult(
            sql="", params=[], clean_ir=stage2_result.clean_ir,
            warnings=[], success=False,
            error="Stage 2 marked IR as invalid — cannot compile."
        )
    if stage2_result.confidence < min_confidence:
        return SQLResult(
            sql="", params=[], clean_ir=stage2_result.clean_ir,
            warnings=[], success=False,
            error=f"Confidence {stage2_result.confidence:.2f} below "
                  f"threshold {min_confidence:.2f} — cannot compile."
        )
    return compile_ir(stage2_result.clean_ir, stage2_result.confidence)
