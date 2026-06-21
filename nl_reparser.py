"""
nl_reparser.py
──────────────
Rule-based NL grammar engine for Stage 2.

Independently re-parses the raw NL query using regex patterns and keyword
heuristics to extract semantic signals. These signals are used to:
  1. Fill fields missing from the LLM-generated IR
  2. Validate / contradict fields present in the LLM IR
  3. Recover from hallucinated or incorrect LLM output

No model inference occurs here — purely deterministic symbolic rules.
"""

import re
from typing import Any
from dataclasses import dataclass, field

# ── Output container ─────────────────────────────────────────────────────────

@dataclass
class NLSignals:
    """Structured semantic signals extracted from the NL query."""
    intent:       str | None              = None   # SELECT | AGGREGATION | EXISTS | DELETE
    relations:    list[str]               = field(default_factory=list)
    projection:   list[str]               = field(default_factory=list)
    filters:      list[dict]              = field(default_factory=list)
    group_by:     list[str]               = field(default_factory=list)
    having:       dict | None             = None
    order_by:     dict | None             = None
    limit:        int | None              = None
    temporals:    list[dict]              = field(default_factory=list)
    aggregations: list[dict]              = field(default_factory=list)
    comparatives: list[dict]              = field(default_factory=list)
    # confidence per signal (0.0 – 1.0)
    confidence:   dict[str, float]        = field(default_factory=dict)


# ── Keyword tables ────────────────────────────────────────────────────────────

_INTENT_PATTERNS = [
    # AGGREGATION signals
    (r"\bhow many\b",                             "AGGREGATION", 0.95),
    (r"\bcount\b",                                "AGGREGATION", 0.90),
    (r"\btotal\b",                                "AGGREGATION", 0.85),
    (r"\bsum\b",                                  "AGGREGATION", 0.90),
    (r"\baverage\b|\bavg\b",                      "AGGREGATION", 0.90),
    (r"\bmaximum\b|\bmax\b|\bhighest\b",          "AGGREGATION", 0.85),
    (r"\bminimum\b|\bmin\b|\blowest\b",           "AGGREGATION", 0.85),
    # EXISTS signals
    (r"\bexists?\b|\bany\b|\bhas\b|\bhave\b",     "EXISTS",      0.70),
    # SELECT (default fallback)
    (r"\bshow\b|\blist\b|\bget\b|\bfetch\b|\bfind\b|\bselect\b", "SELECT", 0.75),
]

_AGG_METRIC_PATTERNS = [
    (r"\bhow many\b|\bcount\b|\bnumber of\b",    "COUNT",  "*"),
    (r"\btotal\b|\bsum\b",                        "SUM",    None),
    (r"\baverage\b|\bavg\b",                      "AVG",    None),
    (r"\bmaximum\b|\bmax\b|\bhighest\b",          "MAX",    None),
    (r"\bminimum\b|\bmin\b|\blowest\b",           "MIN",    None),
]

_COMPARATIVE_PATTERNS = [
    (r"(?:at least|>=|≥)\s*(\d+(?:\.\d+)?)",     "GTE"),
    (r"(?:more than|greater than|>)\s*(\d+(?:\.\d+)?)", "GT"),
    (r"(?:at most|<=|≤|no more than)\s*(\d+(?:\.\d+)?)", "LTE"),
    (r"(?:fewer than|less than|<)\s*(\d+(?:\.\d+)?)",    "LT"),
    (r"(?:exactly|=)\s*(\d+(?:\.\d+)?)",          "EQ"),
    (r"(?:not equal|!=|<>)\s*(\d+(?:\.\d+)?)",    "NEQ"),
]

_ORDERING_PATTERNS = [
    (r"\bhighest\b|\bmost\b|\bdescending\b|\bdesc\b|\btop\b",    "DESC"),
    (r"\blowest\b|\bfewest\b|\bascending\b|\basc\b|\bbottom\b",  "ASC"),
    (r"\blatest\b|\bnewest\b|\bmost recent\b",                   "DESC"),
    (r"\boldest\b|\bearliest\b",                                 "ASC"),
]

_LIMIT_PATTERN = re.compile(
    r"\b(?:top|first|last)\s+(\d+)\b|(\d+)\s+(?:results?|rows?|records?)",
    re.IGNORECASE,
)

_TEMPORAL_PATTERNS = [
    # between X and Y
    (
        re.compile(
            r"between\s+['\"]?([\w\s\-/:]+?)['\"]?\s+and\s+['\"]?([\w\s\-/:]+?)['\"]?(?:\s|$)",
            re.IGNORECASE,
        ),
        "BETWEEN",
    ),
    # after / since X
    (
        re.compile(r"(?:after|since)\s+['\"]?([\w\s\-/:]+?)['\"]?(?:\s|$)", re.IGNORECASE),
        "AFTER",
    ),
    # before X
    (
        re.compile(r"(?:before|until)\s+['\"]?([\w\s\-/:]+?)['\"]?(?:\s|$)", re.IGNORECASE),
        "BEFORE",
    ),
    # last N days/weeks/months
    (
        re.compile(r"last\s+(\d+)\s+(day|week|month|year)s?", re.IGNORECASE),
        "LAST_N",
    ),
    # in YEAR
    (
        re.compile(r"\bin\s+(20\d{2}|19\d{2})\b", re.IGNORECASE),
        "IN_YEAR",
    ),
]

# ── Known relation aliases ────────────────────────────────────────────────────
# Maps surface forms → canonical relation name.
# Extend with domain-specific aliases.
_RELATION_ALIASES: dict[str, str] = {
    "log":       "WEIRD_LOG",
    "logs":      "WEIRD_LOG",
    "weird log": "WEIRD_LOG",
    "weird_log": "WEIRD_LOG",
    "user":      "USER",
    "users":     "USER",
    "event":     "EVENT",
    "events":    "EVENT",
}


# ── Internal helpers ──────────────────────────────────────────────────────────

def _find_intent(text: str) -> tuple[str | None, float]:
    best_intent, best_conf = None, 0.0
    for pattern, intent, conf in _INTENT_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            if conf > best_conf:
                best_intent, best_conf = intent, conf
    return best_intent, best_conf


def _find_relations(text: str) -> list[str]:
    found = []
    lower = text.lower()
    for alias, canonical in _RELATION_ALIASES.items():
        if alias in lower and canonical not in found:
            found.append(canonical)
    return found


def _find_aggregations(text: str) -> list[dict]:
    results = []
    for pattern, metric, default_col in _AGG_METRIC_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            results.append({
                "metric": metric,
                "column": default_col or "*",
            })
            break  # take first / strongest match
    return results


def _find_comparatives(text: str) -> list[dict]:
    results = []
    for pattern, op in _COMPARATIVE_PATTERNS:
        for m in re.finditer(pattern, text, re.IGNORECASE):
            results.append({
                "op":    op,
                "value": float(m.group(1)),
            })
    return results


def _find_ordering(text: str) -> dict | None:
    for pattern, direction in _ORDERING_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            return {"direction": direction}
    return None


def _find_limit(text: str) -> int | None:
    m = _LIMIT_PATTERN.search(text)
    if m:
        return int(m.group(1) or m.group(2))
    return None


def _find_temporals(text: str) -> list[dict]:
    results = []
    for compiled_re, kind in _TEMPORAL_PATTERNS:
        m = compiled_re.search(text)
        if not m:
            continue
        if kind == "BETWEEN":
            results.append({"kind": "BETWEEN", "start": m.group(1).strip(), "end": m.group(2).strip()})
        elif kind in ("AFTER", "BEFORE"):
            results.append({"kind": kind, "value": m.group(1).strip()})
        elif kind == "LAST_N":
            results.append({"kind": "LAST_N", "n": int(m.group(1)), "unit": m.group(2).upper()})
        elif kind == "IN_YEAR":
            results.append({"kind": "IN_YEAR", "year": int(m.group(1))})
    return results


def _infer_group_by(text: str, aggregations: list[dict], projection: list[str]) -> list[str]:
    """
    If an aggregation is detected, group_by should mirror the non-aggregated
    projection fields. Since we don't know projection at NL-parse time,
    we return an empty list and let the merger fill it in from the LLM IR
    or validated projection.
    """
    if aggregations:
        return projection[:]   # best-effort: group by whatever was projected
    return []


def _build_having(comparatives: list[dict], aggregations: list[dict]) -> dict | None:
    """
    If an aggregation + comparative are both present, they likely form a HAVING clause.
    """
    if not comparatives or not aggregations:
        return None
    agg   = aggregations[0]
    comp  = comparatives[0]
    return {
        "metric": agg["metric"],
        "column": agg["column"],
        "op":     comp["op"],
        "value":  comp["value"],
    }


# ── Public API ────────────────────────────────────────────────────────────────

def reparse(nl_query: str) -> NLSignals:
    """
    Re-parse a raw NL query using rule-based grammar and return NLSignals.

    Parameters
    ----------
    nl_query : str
        The original natural language query as provided by the user.

    Returns
    -------
    NLSignals
        All semantic signals extractable from the NL query via rules.
        Fields with no signal remain None / empty.
    """
    text = nl_query.strip()

    intent, intent_conf    = _find_intent(text)
    relations              = _find_relations(text)
    aggregations           = _find_aggregations(text)
    comparatives           = _find_comparatives(text)
    temporals              = _find_temporals(text)
    order_by               = _find_ordering(text)
    limit                  = _find_limit(text)
    having                 = _build_having(comparatives, aggregations)
    group_by               = _infer_group_by(text, aggregations, [])

    confidence: dict[str, float] = {}
    if intent:
        confidence["intent"] = intent_conf
    if relations:
        confidence["relations"] = 0.80
    if aggregations:
        confidence["aggregations"] = 0.85
    if comparatives:
        confidence["comparatives"] = 0.90
    if temporals:
        confidence["temporals"] = 0.88
    if having:
        confidence["having"] = 0.87
    if order_by:
        confidence["order_by"] = 0.75
    if limit:
        confidence["limit"] = 0.95

    return NLSignals(
        intent=intent,
        relations=relations,
        aggregations=aggregations,
        comparatives=comparatives,
        temporals=temporals,
        having=having,
        order_by=order_by,
        limit=limit,
        group_by=group_by,
        confidence=confidence,
    )
