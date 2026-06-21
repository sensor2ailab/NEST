"""
validator.py
────────────
Field-by-field semantic validator for Stage 2.

Takes a raw IR dict and validates each field against:
  - Schema registry (relations, fields, types)
  - Semantic grammar rules (operator validity, aggregation structure)
  - Cross-field consistency (HAVING requires GROUP BY, etc.)

Returns a ValidationReport with:
  - valid fields (pass through unchanged)
  - invalid fields (with reason codes)
  - missing fields detected via heuristics
  - warnings for ambiguous / unresolvable issues
"""

from dataclasses import dataclass, field
from typing import Any
from . import schema_registry as schema

# ── Operator sets ─────────────────────────────────────────────────────────────

VALID_OPS          = {"EQ", "NEQ", "GT", "GTE", "LT", "LTE", "LIKE", "IN", "NOT_IN",
                      "IS_NULL", "IS_NOT_NULL", "BETWEEN"}
NUMERIC_ONLY_OPS   = {"GT", "GTE", "LT", "LTE", "BETWEEN"}
TEXT_ONLY_OPS      = {"LIKE"}
VALID_METRICS      = {"COUNT", "SUM", "AVG", "MIN", "MAX"}
VALID_INTENTS      = {"SELECT", "AGGREGATION", "EXISTS", "DELETE", "UPDATE"}
VALID_DIRECTIONS   = {"ASC", "DESC"}


# ── Result containers ─────────────────────────────────────────────────────────

@dataclass
class FieldIssue:
    field:   str        # IR field path  e.g. "filters[0].op"
    code:    str        # machine-readable code e.g. "INVALID_OPERATOR"
    message: str        # human-readable explanation
    fatal:   bool       # True → must be repaired; False → warning only


@dataclass
class ValidationReport:
    issues:          list[FieldIssue] = field(default_factory=list)
    missing_fields:  list[str]        = field(default_factory=list)
    valid_fields:    list[str]        = field(default_factory=list)

    def add_issue(self, fld: str, code: str, msg: str, fatal: bool = True):
        self.issues.append(FieldIssue(fld, code, msg, fatal))

    def add_missing(self, fld: str):
        if fld not in self.missing_fields:
            self.missing_fields.append(fld)

    def add_valid(self, fld: str):
        if fld not in self.valid_fields:
            self.valid_fields.append(fld)

    @property
    def has_fatal(self) -> bool:
        return any(i.fatal for i in self.issues)

    @property
    def fatal_issues(self) -> list[FieldIssue]:
        return [i for i in self.issues if i.fatal]

    @property
    def warnings(self) -> list[FieldIssue]:
        return [i for i in self.issues if not i.fatal]


# ── Individual validators ─────────────────────────────────────────────────────

def _validate_intent(ir: dict, report: ValidationReport):
    intent = ir.get("intent")
    if intent is None:
        report.add_missing("intent")
    elif intent not in VALID_INTENTS:
        report.add_issue("intent", "INVALID_INTENT",
                         f"'{intent}' is not a valid intent. Expected one of {VALID_INTENTS}.")
    else:
        report.add_valid("intent")


def _validate_relations(ir: dict, report: ValidationReport):
    relations = ir.get("relations")
    if not relations:
        report.add_missing("relations")
        return
    for rel in relations:
        if not schema.relation_exists(rel):
            report.add_issue("relations", "UNKNOWN_RELATION",
                             f"Relation '{rel}' does not exist in schema.")
        else:
            report.add_valid("relations")


def _validate_projection(ir: dict, report: ValidationReport):
    projection = ir.get("projection")
    relations  = ir.get("relations", [])

    if not projection:
        report.add_missing("projection")
        return

    for col in projection:
        if col == "*":
            report.add_valid("projection")
            continue
        found = any(schema.field_exists(rel, col) for rel in relations)
        if not found:
            report.add_issue(
                f"projection.{col}", "UNKNOWN_FIELD",
                f"Column '{col}' not found in any of {relations}.",
            )
        else:
            report.add_valid("projection")


def _validate_filters(ir: dict, report: ValidationReport):
    filters   = ir.get("filters", [])
    relations = ir.get("relations", [])

    if not isinstance(filters, list):
        report.add_issue("filters", "MALFORMED_FILTERS", "filters must be a list.")
        return

    for i, f in enumerate(filters):
        prefix = f"filters[{i}]"

        col = f.get("column")
        op  = f.get("op")
        val = f.get("value")

        # Column check
        if col is None:
            report.add_issue(f"{prefix}.column", "MISSING_COLUMN", "Filter has no column.")
        else:
            found = any(schema.field_exists(rel, col) for rel in relations)
            if not found:
                report.add_issue(f"{prefix}.column", "UNKNOWN_FIELD",
                                 f"Filter column '{col}' not in schema.")
            else:
                # Operator / type compatibility
                if op in NUMERIC_ONLY_OPS:
                    col_type = next(
                        (schema.get_field_type(rel, col) for rel in relations
                         if schema.field_exists(rel, col)), None
                    )
                    if col_type and col_type not in (schema.INTEGER, schema.FLOAT, schema.TS):
                        report.add_issue(
                            f"{prefix}.op", "OPERATOR_TYPE_MISMATCH",
                            f"Operator '{op}' used on non-numeric field '{col}' (type={col_type}).",
                        )
                if op in TEXT_ONLY_OPS:
                    col_type = next(
                        (schema.get_field_type(rel, col) for rel in relations
                         if schema.field_exists(rel, col)), None
                    )
                    if col_type and col_type != schema.TEXT:
                        report.add_issue(
                            f"{prefix}.op", "OPERATOR_TYPE_MISMATCH",
                            f"Operator LIKE used on non-text field '{col}' (type={col_type}).",
                        )

        # Operator check
        if op is None:
            report.add_issue(f"{prefix}.op", "MISSING_OPERATOR", "Filter has no operator.")
        elif op not in VALID_OPS:
            report.add_issue(f"{prefix}.op", "INVALID_OPERATOR",
                             f"'{op}' is not a valid operator.")

        # Value check (null-safety)
        if op not in ("IS_NULL", "IS_NOT_NULL") and val is None:
            # Check if the field is nullable before warning
            col_nullable = any(schema.is_nullable(rel, col or "") for rel in relations)
            if not col_nullable:
                report.add_issue(f"{prefix}.value", "NULL_ON_NON_NULLABLE",
                                 f"Null value on non-nullable field '{col}'.", fatal=False)


def _validate_group_by(ir: dict, report: ValidationReport):
    group_by   = ir.get("group_by", [])
    projection = ir.get("projection", [])
    intent     = ir.get("intent")
    relations  = ir.get("relations", [])

    if intent == "AGGREGATION" and not group_by:
        # group_by may be legitimately absent (e.g. global COUNT(*))
        # Only flag if projection contains non-aggregate columns
        if projection and projection != ["*"]:
            report.add_missing("group_by")
        return

    for col in group_by:
        found = any(schema.field_exists(rel, col) for rel in relations)
        if not found:
            report.add_issue(f"group_by.{col}", "UNKNOWN_FIELD",
                             f"GROUP BY column '{col}' not in schema.")
        else:
            report.add_valid("group_by")


def _validate_having(ir: dict, report: ValidationReport):
    having   = ir.get("having")
    group_by = ir.get("group_by", [])
    intent   = ir.get("intent")

    if having is None:
        return  # optional — not missing

    metric = having.get("metric")
    col    = having.get("column")
    op     = having.get("op")
    val    = having.get("value")

    if metric not in VALID_METRICS:
        report.add_issue("having.metric", "INVALID_METRIC",
                         f"'{metric}' is not a valid aggregation metric.")
    else:
        report.add_valid("having.metric")

    if op not in VALID_OPS:
        report.add_issue("having.op", "INVALID_OPERATOR",
                         f"'{op}' is not a valid HAVING operator.")
    else:
        report.add_valid("having.op")

    if val is None:
        report.add_issue("having.value", "MISSING_VALUE",
                         "HAVING clause has no threshold value.")

    # Structural: HAVING without GROUP BY is semantically invalid unless
    # it's a global aggregation (group_by intentionally empty).
    if intent == "AGGREGATION" and not group_by:
        report.add_issue("having", "HAVING_WITHOUT_GROUP_BY",
                         "HAVING clause present but group_by is empty. "
                         "Add group_by or verify this is a global aggregation.",
                         fatal=False)


def _validate_order_by(ir: dict, report: ValidationReport):
    order_by  = ir.get("order_by")
    relations = ir.get("relations", [])

    if order_by is None:
        return  # optional

    col       = order_by.get("column")
    direction = order_by.get("direction", "ASC")

    if direction not in VALID_DIRECTIONS:
        report.add_issue("order_by.direction", "INVALID_DIRECTION",
                         f"'{direction}' is not ASC or DESC.")

    if col and col != "*":
        found = any(schema.field_exists(rel, col) for rel in relations)
        if not found:
            report.add_issue("order_by.column", "UNKNOWN_FIELD",
                             f"ORDER BY column '{col}' not in schema.")
        else:
            report.add_valid("order_by")


def _validate_joins(ir: dict, report: ValidationReport):
    relations = ir.get("relations", [])
    joins     = ir.get("joins", [])

    if len(relations) <= 1:
        return  # no join needed

    # Check every pair of relations has a join path available
    for i in range(len(relations)):
        for j in range(i + 1, len(relations)):
            a, b = relations[i], relations[j]
            if schema.join_path(a, b) is None:
                report.add_issue(
                    "joins", "MISSING_JOIN_PATH",
                    f"No known join path between '{a}' and '{b}'.",
                    fatal=False,
                )

    # Validate any explicit joins supplied in IR
    for k, join in enumerate(joins):
        on_col_a = join.get("on_a")
        on_col_b = join.get("on_b")
        rel_a    = join.get("table_a")
        rel_b    = join.get("table_b")
        if rel_a and on_col_a and not schema.field_exists(rel_a, on_col_a):
            report.add_issue(f"joins[{k}].on_a", "UNKNOWN_FIELD",
                             f"Join field '{on_col_a}' not in '{rel_a}'.")
        if rel_b and on_col_b and not schema.field_exists(rel_b, on_col_b):
            report.add_issue(f"joins[{k}].on_b", "UNKNOWN_FIELD",
                             f"Join field '{on_col_b}' not in '{rel_b}'.")


# ── Cross-field consistency ───────────────────────────────────────────────────

def _validate_consistency(ir: dict, report: ValidationReport):
    intent     = ir.get("intent")
    having     = ir.get("having")
    group_by   = ir.get("group_by", [])
    projection = ir.get("projection", [])

    # AGGREGATION intent should have at least one of: having / group_by
    if intent == "AGGREGATION" and not having and not group_by:
        report.add_issue(
            "consistency", "WEAK_AGGREGATION",
            "Intent is AGGREGATION but no GROUP BY or HAVING found. "
            "Verify this is a global aggregate (e.g. COUNT(*) with no grouping).",
            fatal=False,
        )

    # SELECT intent should not have HAVING without GROUP BY
    if intent == "SELECT" and having:
        report.add_issue(
            "consistency", "HAVING_ON_SELECT",
            "HAVING clause found on SELECT intent — likely should be AGGREGATION.",
            fatal=False,
        )


# ── Public API ────────────────────────────────────────────────────────────────

def validate(ir: dict) -> ValidationReport:
    """
    Validate a raw IR dict against schema and semantic rules.

    Parameters
    ----------
    ir : dict
        The IR dict as produced by the Stage 1 LLM (may be incomplete / incorrect).

    Returns
    -------
    ValidationReport
        Contains fatal issues (must repair), warnings (flag but pass),
        missing fields, and valid fields.
    """
    report = ValidationReport()

    _validate_intent(ir, report)
    _validate_relations(ir, report)
    _validate_projection(ir, report)
    _validate_filters(ir, report)
    _validate_group_by(ir, report)
    _validate_having(ir, report)
    _validate_order_by(ir, report)
    _validate_joins(ir, report)
    _validate_consistency(ir, report)

    return report
