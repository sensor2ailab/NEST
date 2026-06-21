"""
pipeline.py
───────────
Stage 2 — Semantic Validation & Repair Layer
Main orchestration entrypoint.

Usage
-----
    from stage2.pipeline import run

    result = run(
        nl_query = "Show me all notices in WEIRD_LOG with at least 6 occurrences",
        raw_ir   = {
            "intent":     "AGGREGATION",
            "relations":  ["WEIRD_LOG"],
            "projection": ["NOTICE"],
            "filters":    [],
            "group_by":   ["NOTICE"],
            "having": {
                "metric": "COUNT",
                "column": "*",
                "op":     "GTE",
                "value":  6
            }
        }
    )

    print(result.canonical_ir)   # validated + repaired IR → feed to Stage 3
    print(result.confidence)     # float 0.0–1.0
    print(result.warnings)       # non-fatal issues
    print(result.repair_log)     # every change made, as RepairAction list
"""

from dataclasses import dataclass, field
from typing import Any

from .nl_reparser import reparse, NLSignals
from .validator   import validate, ValidationReport
from .repairer    import repair, RepairAction


# ── Output container ──────────────────────────────────────────────────────────

@dataclass
class Stage2Result:
    """
    The output of the Stage 2 pipeline.

    Attributes
    ----------
    canonical_ir   : dict
        The repaired, validated canonical IR ready for Stage 3 compilation.
        Always present. If confidence is very low, inspect warnings and repair_log.

    confidence     : float
        Score from 0.0 (severely degraded) to 1.0 (fully valid, no repairs needed).
        Recommended threshold for Stage 3: >= 0.70.
        Below 0.50: flag for human review or re-try Stage 1 with a refined prompt.

    is_valid       : bool
        True if no unresolvable fatal issues remain after repair.

    warnings       : list[dict]
        Non-fatal semantic issues. IR is still usable but may have edge-case
        behaviour. Each dict: {field, code, message}.

    repair_log     : list[RepairAction]
        Ordered list of every change made to the LLM IR during repair.
        Useful for debugging, auditing, and Stage 1 fine-tuning signal generation.

    missing_fields : list[str]
        Fields that were absent from the LLM IR and could not be recovered
        from NL signals. These are absent from canonical_ir.

    nl_signals     : NLSignals
        The raw NL re-parser output, for inspection / debugging.
    """
    canonical_ir:   dict
    confidence:     float
    is_valid:       bool
    warnings:       list[dict]
    repair_log:     list[RepairAction]
    missing_fields: list[str]
    nl_signals:     NLSignals


# ── Helpers ───────────────────────────────────────────────────────────────────

def _serialise_repair_log(log: list[RepairAction]) -> list[dict]:
    return [
        {
            "field":     a.field,
            "action":    a.action,
            "reason":    a.reason,
            "old_value": a.old_value,
            "new_value": a.new_value,
        }
        for a in log
    ]


def _build_warnings(report: ValidationReport) -> list[dict]:
    return [
        {
            "field":   w.field,
            "code":    w.code,
            "message": w.message,
        }
        for w in report.warnings
    ]


def _unresolved_fatals(report: ValidationReport, log: list[RepairAction]) -> list[str]:
    """Return fatal issue fields that have no corresponding repair action."""
    repaired_fields = {a.field for a in log}
    unresolved = []
    for issue in report.fatal_issues:
        # An issue field like "filters[0].column" is resolved if any repair
        # action targets the same prefix.
        resolved = any(
            issue.field.startswith(rf) or rf.startswith(issue.field)
            for rf in repaired_fields
        )
        if not resolved:
            unresolved.append(issue.field)
    return unresolved


# ── Public API ────────────────────────────────────────────────────────────────

def run(nl_query: str, raw_ir: dict) -> Stage2Result:
    """
    Run the Stage 2 Semantic Validation & Repair pipeline.

    Parameters
    ----------
    nl_query : str
        The original natural language query from the user.
    raw_ir   : dict
        The raw IR dict produced by the Stage 1 LLM.

    Returns
    -------
    Stage2Result
        Contains the repaired canonical IR, confidence score, warnings,
        repair log, and other diagnostic fields.
    """
    # ── Step 1: Re-parse NL query independently ──────────────────────────────
    signals = reparse(nl_query)

    # ── Step 2: Validate the raw LLM IR ─────────────────────────────────────
    report = validate(raw_ir)

    # ── Step 3: Repair using signals + report ────────────────────────────────
    canonical_ir, repair_log, confidence = repair(raw_ir, signals, report)

    # ── Step 4: Re-validate repaired IR ─────────────────────────────────────
    #    Run a second pass to catch any issues introduced or left by repair.
    final_report = validate(canonical_ir)

    # ── Step 5: Determine overall validity ───────────────────────────────────
    unresolved = _unresolved_fatals(final_report, repair_log)
    is_valid   = len(unresolved) == 0

    # ── Step 6: Assemble result ──────────────────────────────────────────────
    #    Attach _meta block to canonical_ir for Stage 3 / downstream consumers.
    canonical_ir["_meta"] = {
        "confidence":     confidence,
        "is_valid":       is_valid,
        "repairs_made":   len(repair_log),
        "warnings":       _build_warnings(final_report),
        "unresolved":     unresolved,
        "repair_log":     _serialise_repair_log(repair_log),
    }

    return Stage2Result(
        canonical_ir   = canonical_ir,
        confidence     = confidence,
        is_valid       = is_valid,
        warnings       = _build_warnings(final_report),
        repair_log     = repair_log,
        missing_fields = final_report.missing_fields,
        nl_signals     = signals,
    )
