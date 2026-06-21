"""
repairer.py
───────────
Repair engine for Stage 2.

Takes the raw LLM IR, the NLSignals from the re-parser, and the
ValidationReport from the validator, then produces a repaired canonical IR.

Repair strategy (in order):
  1. For each fatal issue: attempt targeted repair using NL signals
  2. For each missing field: fill from NL signals if signal exists
  3. For each warning: annotate in _meta but do not block output
  4. Build repair_log recording every action taken
  5. Compute final confidence score (0.0 – 1.0)

No LLM calls are made here — purely rule-based symbolic repair.
"""

import copy
from dataclasses import dataclass, field
from typing import Any

from .nl_reparser  import NLSignals
from .validator    import ValidationReport, FieldIssue
from . import schema_registry as schema


# ── Repair log entry ──────────────────────────────────────────────────────────

@dataclass
class RepairAction:
    field:       str
    action:      str   # FILLED | REPLACED | REMOVED | COERCED | FLAGGED
    reason:      str
    old_value:   Any = None
    new_value:   Any = None


# ── Operator normalization table ──────────────────────────────────────────────

_OP_NORMALISE = {
    ">=": "GTE", "=>": "GTE", "≥": "GTE",
    "<=": "LTE", "=<": "LTE", "≤": "LTE",
    ">":  "GT",
    "<":  "LT",
    "=":  "EQ",  "==": "EQ",
    "!=": "NEQ", "<>": "NEQ",
}

_METRIC_ALIASES = {
    "COUNT(*)": "COUNT",
    "COUNT(1)": "COUNT",
    "TOTAL":    "SUM",
    "AVERAGE":  "AVG",
}


# ── Individual repair routines ────────────────────────────────────────────────

def _repair_intent(ir: dict, signals: NLSignals, report: ValidationReport,
                   log: list[RepairAction]) -> dict:
    issues = {i.code for i in report.issues if i.field == "intent"}
    missing = "intent" in report.missing_fields

    if not missing and not issues:
        return ir

    if signals.intent:
        old = ir.get("intent")
        ir["intent"] = signals.intent
        log.append(RepairAction("intent", "FILLED" if missing else "REPLACED",
                                "Recovered from NL re-parser signal.",
                                old_value=old, new_value=signals.intent))
    else:
        # Default fallback
        old = ir.get("intent")
        ir["intent"] = "SELECT"
        log.append(RepairAction("intent", "FILLED",
                                "No NL signal — defaulted to SELECT.",
                                old_value=old, new_value="SELECT"))
    return ir


def _repair_relations(ir: dict, signals: NLSignals, report: ValidationReport,
                      log: list[RepairAction]) -> dict:
    missing = "relations" in report.missing_fields
    bad_rels = [i for i in report.issues
                if i.field == "relations" and i.code == "UNKNOWN_RELATION"]

    if not missing and not bad_rels:
        return ir

    if signals.relations:
        old = ir.get("relations", [])
        ir["relations"] = signals.relations
        log.append(RepairAction("relations", "FILLED" if missing else "REPLACED",
                                "Recovered from NL entity matching.",
                                old_value=old, new_value=signals.relations))
    # If no signal, leave as-is; will surface as warning in _meta
    return ir


def _repair_projection(ir: dict, report: ValidationReport,
                       log: list[RepairAction]) -> dict:
    missing  = "projection" in report.missing_fields
    bad_cols = {i.field.split(".")[-1] for i in report.issues
                if i.field.startswith("projection.") and i.code == "UNKNOWN_FIELD"}

    if missing:
        ir["projection"] = ["*"]
        log.append(RepairAction("projection", "FILLED",
                                "Missing projection — defaulted to SELECT *.",
                                new_value=["*"]))
        return ir

    if bad_cols:
        cleaned = [c for c in ir.get("projection", []) if c not in bad_cols]
        if not cleaned:
            cleaned = ["*"]
        old = ir["projection"]
        ir["projection"] = cleaned
        log.append(RepairAction("projection", "REMOVED",
                                f"Removed hallucinated columns: {bad_cols}.",
                                old_value=old, new_value=cleaned))
    return ir


def _repair_filters(ir: dict, signals: NLSignals, report: ValidationReport,
                    log: list[RepairAction]) -> dict:
    filters   = ir.get("filters", [])
    relations = ir.get("relations", [])

    repaired = []
    for i, f in enumerate(filters):
        prefix = f"filters[{i}]"
        f = dict(f)  # shallow copy

        # Normalise operator aliases
        op = f.get("op", "")
        if op in _OP_NORMALISE:
            norm = _OP_NORMALISE[op]
            log.append(RepairAction(f"{prefix}.op", "COERCED",
                                    f"Normalised operator '{op}' → '{norm}'.",
                                    old_value=op, new_value=norm))
            f["op"] = norm

        # Remove filter if column is hallucinated and unrecoverable
        col  = f.get("column", "")
        found = any(schema.field_exists(rel, col) for rel in relations)
        if col and not found:
            log.append(RepairAction(f"{prefix}.column", "REMOVED",
                                    f"Removed filter — column '{col}' not in schema.",
                                    old_value=f))
            continue  # skip this filter

        repaired.append(f)

    # Inject temporal filters recovered from NL
    for temporal in signals.temporals:
        # Find a timestamp field in the current relations
        ts_field = None
        for rel in relations:
            for fname, meta in schema.RELATIONS.get(rel, {}).items():
                if meta["type"] == schema.TS:
                    ts_field = fname
                    break
            if ts_field:
                break

        if ts_field is None:
            continue

        kind = temporal["kind"]
        if kind == "BETWEEN":
            new_f = {"column": ts_field, "op": "BETWEEN",
                     "value": [temporal["start"], temporal["end"]]}
        elif kind == "AFTER":
            new_f = {"column": ts_field, "op": "GT", "value": temporal["value"]}
        elif kind == "BEFORE":
            new_f = {"column": ts_field, "op": "LT", "value": temporal["value"]}
        elif kind == "LAST_N":
            new_f = {"column": ts_field, "op": "LAST_N",
                     "value": {"n": temporal["n"], "unit": temporal["unit"]}}
        elif kind == "IN_YEAR":
            new_f = {"column": ts_field, "op": "IN_YEAR", "value": temporal["year"]}
        else:
            continue

        # Only inject if not already present
        already = any(ff.get("column") == ts_field for ff in repaired)
        if not already:
            repaired.append(new_f)
            log.append(RepairAction("filters", "FILLED",
                                    f"Injected temporal filter ({kind}) from NL.",
                                    new_value=new_f))

    ir["filters"] = repaired
    return ir


def _repair_group_by(ir: dict, signals: NLSignals, report: ValidationReport,
                     log: list[RepairAction]) -> dict:
    missing  = "group_by" in report.missing_fields
    intent   = ir.get("intent")
    having   = ir.get("having")

    if not missing:
        # Remove bad columns
        relations = ir.get("relations", [])
        group_by  = ir.get("group_by", [])
        cleaned   = [c for c in group_by if any(schema.field_exists(r, c) for r in relations)]
        if len(cleaned) != len(group_by):
            old = group_by
            ir["group_by"] = cleaned
            log.append(RepairAction("group_by", "REMOVED",
                                    "Removed unknown columns from group_by.",
                                    old_value=old, new_value=cleaned))
        return ir

    # Try to fill from projection (non-aggregated columns)
    projection = ir.get("projection", [])
    if intent == "AGGREGATION" and projection and projection != ["*"]:
        ir["group_by"] = projection[:]
        log.append(RepairAction("group_by", "FILLED",
                                "Inferred group_by from projection for AGGREGATION intent.",
                                new_value=ir["group_by"]))
    elif signals.group_by:
        ir["group_by"] = signals.group_by
        log.append(RepairAction("group_by", "FILLED",
                                "Filled group_by from NL re-parser signal.",
                                new_value=signals.group_by))
    return ir


def _repair_having(ir: dict, signals: NLSignals, report: ValidationReport,
                   log: list[RepairAction]) -> dict:
    having  = ir.get("having")
    issues  = {i.code for i in report.issues if i.field.startswith("having")}

    # Normalise metric aliases
    if having:
        metric = having.get("metric", "")
        if metric in _METRIC_ALIASES:
            norm = _METRIC_ALIASES[metric]
            log.append(RepairAction("having.metric", "COERCED",
                                    f"Normalised metric '{metric}' → '{norm}'.",
                                    old_value=metric, new_value=norm))
            having["metric"] = norm
            ir["having"] = having

    # If having is missing but NL signals suggest it, fill from signals
    if not having and signals.having:
        ir["having"] = signals.having
        log.append(RepairAction("having", "FILLED",
                                "Injected HAVING clause from NL comparative + aggregation signals.",
                                new_value=signals.having))

    # If HAVING present but GROUP BY empty → warn (handled in _meta, not fatal repair)
    if ir.get("having") and not ir.get("group_by"):
        # For global aggregations (e.g. COUNT(*) >= 6 with no grouping) this is valid;
        # we leave it and surface a warning.
        pass

    return ir


def _repair_order_by(ir: dict, signals: NLSignals, report: ValidationReport,
                     log: list[RepairAction]) -> dict:
    order_by = ir.get("order_by")
    issues   = {i.code for i in report.issues if i.field.startswith("order_by")}

    if order_by and "INVALID_DIRECTION" in issues:
        # Default to ASC
        old = order_by.get("direction")
        order_by["direction"] = "ASC"
        ir["order_by"] = order_by
        log.append(RepairAction("order_by.direction", "COERCED",
                                f"Invalid direction '{old}' → defaulted to ASC.",
                                old_value=old, new_value="ASC"))

    if order_by and "UNKNOWN_FIELD" in issues:
        # Remove the bad column reference
        old = order_by.get("column")
        order_by.pop("column", None)
        ir["order_by"] = order_by
        log.append(RepairAction("order_by.column", "REMOVED",
                                f"Removed unknown ORDER BY column '{old}'.",
                                old_value=old))

    if not order_by and signals.order_by:
        ir["order_by"] = signals.order_by
        log.append(RepairAction("order_by", "FILLED",
                                "Filled order_by from NL ordering signal.",
                                new_value=signals.order_by))

    return ir


def _repair_joins(ir: dict, report: ValidationReport,
                  log: list[RepairAction]) -> dict:
    relations = ir.get("relations", [])
    joins     = ir.get("joins", [])

    if len(relations) <= 1:
        return ir

    # Auto-infer missing join paths from schema registry
    needed_joins = []
    for i in range(len(relations)):
        for j in range(i + 1, len(relations)):
            a, b = relations[i], relations[j]
            path = schema.join_path(a, b)
            if path:
                # Check if already in joins
                already = any(
                    set([jn.get("table_a"), jn.get("table_b")]) == {a, b}
                    for jn in joins
                )
                if not already:
                    needed_joins.append({"table_a": a, "table_b": b, "on": path})
                    log.append(RepairAction("joins", "FILLED",
                                           f"Inferred join path {a} ↔ {b}: {path}",
                                           new_value={"table_a": a, "table_b": b, "on": path}))

    if needed_joins:
        ir["joins"] = joins + needed_joins

    return ir


def _repair_limit(ir: dict, signals: NLSignals, log: list[RepairAction]) -> dict:
    if ir.get("limit") is None and signals.limit is not None:
        ir["limit"] = signals.limit
        log.append(RepairAction("limit", "FILLED",
                                "Filled LIMIT from NL re-parser signal.",
                                new_value=signals.limit))
    return ir


# ── Confidence scoring ────────────────────────────────────────────────────────

def _compute_confidence(ir: dict, report: ValidationReport,
                        log: list[RepairAction]) -> float:
    """
    Simple confidence heuristic:
      - Start at 1.0
      - Each fatal issue that was repaired: -0.05
      - Each fatal issue that is unrepaired: -0.15
      - Each warning: -0.02
      - Each missing field filled: -0.03
    """
    score = 1.0
    repair_fields = {a.field for a in log}

    for issue in report.issues:
        if issue.fatal:
            if issue.field in repair_fields:
                score -= 0.05
            else:
                score -= 0.15
        else:
            score -= 0.02

    for field in report.missing_fields:
        if field in repair_fields:
            score -= 0.03
        else:
            score -= 0.10

    return round(max(0.0, min(1.0, score)), 3)


# ── Public API ────────────────────────────────────────────────────────────────

def repair(raw_ir: dict, signals: NLSignals, report: ValidationReport) -> tuple[dict, list[RepairAction], float]:
    """
    Repair the raw LLM IR using NL signals and validation report.

    Parameters
    ----------
    raw_ir   : dict             Raw IR dict from Stage 1 LLM.
    signals  : NLSignals        Signals from the NL re-parser.
    report   : ValidationReport From the validator.

    Returns
    -------
    (repaired_ir, repair_log, confidence_score)
      repaired_ir      : dict  — fully repaired canonical IR
      repair_log       : list[RepairAction] — every change made
      confidence_score : float — 0.0 (unusable) to 1.0 (perfect)
    """
    ir  = copy.deepcopy(raw_ir)
    log: list[RepairAction] = []

    ir = _repair_intent(ir, signals, report, log)
    ir = _repair_relations(ir, signals, report, log)
    ir = _repair_projection(ir, report, log)
    ir = _repair_filters(ir, signals, report, log)
    ir = _repair_group_by(ir, signals, report, log)
    ir = _repair_having(ir, signals, report, log)
    ir = _repair_order_by(ir, signals, report, log)
    ir = _repair_joins(ir, report, log)
    ir = _repair_limit(ir, signals, log)

    confidence = _compute_confidence(ir, report, log)
    return ir, log, confidence
