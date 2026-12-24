"""Stage 2: rule-based semantic validation and repair of the approximate IR.

Phase 1  validation : schema grounding + operator/type checks + independent NL re-parse
Phase 2  repair     : intent, relations, columns, operators, HAVING, temporal, comparative,
                      GROUP BY, joins, ORDER BY / LIMIT, aggregate-wildcard repair
Output   : clean IR + confidence  c = max(0, 1 - 0.05 R - 0.15 U - 0.02 W)
"""
from __future__ import annotations

import copy
import difflib
import re
from dataclasses import dataclass, field
from typing import Optional

from . import schema as S
from .stage3 import IR_KEYS

ALPHA, BETA, GAMMA = 0.05, 0.15, 0.02
VALID_INTENTS = {"SELECT", "AGGREGATION", "EXISTS"}
CANON_OPS = {"EQ", "NEQ", "GT", "GTE", "LT", "LTE", "LIKE", "NOT_LIKE", "IN", "NOT_IN",
             "BETWEEN", "IS_NULL", "IS_NOT_NULL"}
OP_ALIASES = {"=": "EQ", "==": "EQ", "!=": "NEQ", "<>": "NEQ", ">": "GT", ">=": "GTE", "=>": "GTE",
              "<": "LT", "<=": "LTE", "=<": "LTE", "NOT LIKE": "NOT_LIKE", "NOT IN": "NOT_IN",
              "IS NULL": "IS_NULL", "IS NOT NULL": "IS_NOT_NULL", "NE": "NEQ", "GE": "GTE", "LE": "LTE",
              "NOTEQ": "NEQ", "EQUAL": "EQ", "EQUALS": "EQ"}
COUNT_ALIASES = {"FREQUENCY", "FREQ", "COUNT", "CNT", "TOTAL", "NUM", "OCCURRENCES"}

# ----------------------------------------------------------------------------
# NL re-parser (regex grammar)
# ----------------------------------------------------------------------------
_NUM = r"(\d+(?:\.\d+)?)(?!\d|\.\d)"          # not the head of an IP like 104.248.230.87
_DATE = r"\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2})?)?"
_TS = rf"(?:{_DATE}|\d{{9,10}}(?:\.\d+)?)"
_COMPARATIVES = [
    (rf"at least {_NUM}", "GTE"), (rf"(?:at most|no more than|up to) {_NUM}", "LTE"),
    (rf"(?<!no )(?:more than|greater than|over|exceed(?:s|ing)?) {_NUM}", "GT"),
    (rf"(?:fewer than|less than|under|below) {_NUM}", "LT"),
    (rf"(?:exactly|equal to) {_NUM}", "EQ"),
]


@dataclass
class NLSignals:
    intent: Optional[str] = None
    count_cue: bool = False
    comparative: Optional[tuple] = None
    freq_cue: bool = False
    temporal: list = field(default_factory=list)      # [(op, val)]
    order_dir: Optional[str] = None
    freq_order: Optional[str] = None                  # DESC / ASC for "most/least common"
    limit: Optional[int] = None
    relations: list = field(default_factory=list)


def _num(x):
    try:
        return float(x) if "." in str(x) else int(x)
    except ValueError:
        return x


def parse_nl(q: str) -> NLSignals:
    ql = " ".join(q.lower().split())
    sig = NLSignals()
    sig.count_cue = bool(re.search(r"\b(how many|number of|count of|count|total number)\b", ql))
    exists = re.search(r"\b(is there|are there any|does any|do any|exists?|is any)\b", ql)
    freq = bool(re.search(r"\b(times|appears?|occurs?|occurrences?|frequen\w+|recorded)\b", ql))
    sig.freq_cue = freq
    for pat, op in _COMPARATIVES:
        m = re.search(pat, ql)
        if m:
            sig.comparative = (op, _num(m.group(1)))
            break
    agg_cue = re.search(r"\b(average|mean|avg|sum of|total (?:bytes|duration)|each|per|grouped by)\b", ql)
    if exists:
        sig.intent = "EXISTS"
    elif sig.count_cue or agg_cue or (sig.comparative and freq):
        sig.intent = "AGGREGATION"
    else:
        sig.intent = "SELECT"

    m = re.search(rf"between ({_TS}) and ({_TS})", ql)
    if m:
        sig.temporal.append(("BETWEEN", [_num(m.group(1)), _num(m.group(2))]))
    else:
        for pat, op in ((rf"(?:after|later than) ({_TS})", "GT"), (rf"since ({_TS})", "GTE"),
                        (rf"(?:before|earlier than) ({_TS})", "LT"), (rf"until ({_TS})", "LTE")):
            m = re.search(pat, ql)
            if m:
                sig.temporal.append((op, _num(m.group(1))))

    q2 = ql.replace("at least", "").replace("at most", "")
    if re.search(r"\b(highest|most|largest|biggest|top|descending|greatest|latest|newest)\b", q2):
        sig.order_dir = "DESC"
    if re.search(r"\b(lowest|fewest|least|smallest|ascending|earliest|oldest|bottom)\b", q2):
        sig.order_dir = "ASC" if sig.order_dir is None else sig.order_dir
    if re.search(r"most (?:common|frequent|often|popular)", ql):
        sig.freq_order = "DESC"
    elif re.search(r"(?:least|rarest) (?:common|frequent)|fewest", ql):
        sig.freq_order = "ASC"
    m = re.search(r"\b(?:top|first|last) (\d+)\b|\b(\d+) (?:most|highest|lowest|fewest)\b", ql)
    if m:
        sig.limit = int(m.group(1) or m.group(2))

    hits = []
    for t in S.TABLES:
        for v in (t.lower(), t.lower().replace("_", " "), t.lower().replace("_log", " logs")):
            i = ql.find(v)
            if i >= 0:
                hits.append((i, t))
                break
    sig.relations = [t for _, t in sorted(hits)]
    return sig


# ----------------------------------------------------------------------------
@dataclass
class Stage2Result:
    ir: dict
    confidence: float
    repairs: list = field(default_factory=list)
    unresolved: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    @property
    def R(self): return len(self.repairs)
    @property
    def U(self): return len(self.unresolved)
    @property
    def W(self): return len(self.warnings)


class SymbolicEngine:
    def __init__(self, join_inference: bool = True, fuzzy_cutoff: float = 0.75):
        self.join_inference = join_inference
        self.cutoff = fuzzy_cutoff

    # ---------------------------------------------------------------- public
    def run(self, q: str, ir_hat) -> Stage2Result:
        self.rep, self.unres, self.warn = [], [], []
        self._aliases = set()
        ir = self._repair(self._coerce(ir_hat), parse_nl(q))
        c = max(0.0, 1 - ALPHA * len(self.rep) - BETA * len(self.unres) - GAMMA * len(self.warn))
        return Stage2Result(ir, round(min(1.0, c), 4), self.rep, self.unres, self.warn)

    def _repair(self, ir: dict, sig) -> dict:
        saved = self._aliases
        self._aliases = {str(j["source"].get("alias", "")).upper() for j in ir["joins"]
                         if isinstance(j.get("source"), dict)}
        self._intent(ir, sig)
        self._relations(ir, sig)
        self._projection(ir, sig)
        self._columns(ir)
        self._operators(ir)
        self._having(ir, sig)
        self._comparative(ir, sig)
        self._temporal(ir, sig)
        self._group_by(ir)
        if self.join_inference:
            self._joins(ir)
        self._order_limit(ir, sig)
        self._agg_wildcard(ir)
        self._type_check(ir)
        self._aliases = saved
        return ir

    def _nested(self, sub_ir) -> dict:
        """Validate/repair a subquery IR with structural rules only (no NL signals apply to it)."""
        return self._repair(self._coerce(sub_ir), NLSignals())

    def _r(self, msg): self.rep.append(msg)
    def _u(self, msg): self.unres.append(msg)
    def _w(self, msg): self.warn.append(msg)

    def _coerce(self, ir) -> dict:
        """Make sure every IR key exists with the right container type."""
        if not isinstance(ir, dict):
            self._r("IR missing/unparseable: rebuilt from NL")
            ir = {}
        ir = copy.deepcopy(ir)
        out = {}
        for k in IR_KEYS:
            v = ir.get(k)
            if k in ("relations", "projection", "group_by"):
                if isinstance(v, str):
                    v = [v]
                v = [str(x).strip() for x in v if isinstance(x, (str, int))] if isinstance(v, list) else []
            elif k in ("filters", "having", "order_by", "joins"):
                v = [x for x in v if isinstance(x, dict)] if isinstance(v, list) else []
            elif k == "distinct":
                v = bool(v)
            elif k == "limit":
                v = v if (isinstance(v, int) and not isinstance(v, bool)) else (int(v) if isinstance(v, str) and v.isdigit() else None)
            elif k == "intent":
                v = str(v).upper() if v else None
            out[k] = v
        return out

    def _intent(self, ir, sig):
        if ir["intent"] not in VALID_INTENTS:
            guess = sig.intent or ("AGGREGATION" if any(S.parse_expr(p)[0] for p in ir["projection"]) else "SELECT")
            self._r(f"intent {ir['intent']!r} -> {guess}")
            ir["intent"] = guess

    def _relations(self, ir, sig):
        fixed = []
        for r in ir["relations"]:
            c = S.canon_table(r)
            if c not in S.TABLES:
                m = difflib.get_close_matches(c, list(S.TABLES), n=1, cutoff=0.7)
                if m:
                    self._r(f"relation {r} -> {m[0]}")
                    c = m[0]
                else:
                    self._r(f"dropped unknown relation {r}")
                    continue
            elif c != r:
                pass                                   # pure case normalisation, free
            if c not in fixed:
                fixed.append(c)
        if not fixed and sig.relations:
            fixed = sig.relations[:]
            self._r(f"relations recovered from NL: {fixed}")
        ir["relations"] = fixed

    def _projection(self, ir, sig):
        if not ir["projection"]:
            ir["projection"] = ["COUNT(*)"] if sig.count_cue else ["*"]
            self._r(f"empty projection -> {ir['projection']}")
        has_agg = any(S.parse_expr(p)[0] for p in ir["projection"])
        if ir["intent"] == "SELECT" and has_agg:
            ir["intent"] = "AGGREGATION"
            self._r("intent SELECT -> AGGREGATION (aggregate in projection)")

    # -- column grounding -------------------------------------------------
    def _candidates(self, ir):
        rels = ir["relations"] or list(S.TABLES)
        return sorted({c for r in rels for c in S.fields(r)})

    def _fix_col(self, expr: str, ir, where: str, allow_alias=False) -> Optional[str]:
        if "." in expr and expr.split(".", 1)[0].upper() in self._aliases:
            return expr.upper()
        tf, tinner = S.unwrap_time(expr)
        if tf:
            f = self._fix_col(tinner, ir, where)
            return f"{tf}({f})" if f else None
        func, distinct, col = S.parse_expr(expr)
        wrap = (lambda c: f"{func}({'DISTINCT ' if distinct else ''}{c})") if func else (lambda c: c)
        if col in ("*", "ALL", ""):
            return wrap("*" if col != "" else "*")
        tbl = None
        if "." in col:
            t, c = col.split(".", 1)
            t, c = S.canon_table(t), S.canon_col(c)
            if t in S.TABLES and t not in ir["relations"]:
                ir["relations"].append(t)
                self._r(f"added relation {t} (referenced by {col})")
            tbl = t if t in S.TABLES else None
        else:
            c = S.canon_col(col)
        rels = ir["relations"]
        known = (tbl and c in S.fields(tbl)) or (not tbl and S.col_owner(c, rels))
        if not known:
            m = difflib.get_close_matches(c, self._candidates(ir), n=1, cutoff=self.cutoff)
            if m:
                self._r(f"{where}: column {col} -> {m[0]}")
                c = m[0]
                tbl = None if tbl and c not in S.fields(tbl) else tbl
            else:
                self._u(f"{where}: unresolved column {col}")
                return None
        out = f"{tbl}.{c}" if tbl else c
        if out != col.upper():
            if "." in col and out.split(".")[-1] == col.split(".")[-1].upper():
                pass
            elif S.canon_col(col) != c:
                pass                                  # fuzzy repair already counted above
        return wrap(out)

    def _fix_items(self, items, ir, where):
        keep = []
        for f in items:
            if isinstance(f.get("or"), list):
                inner = self._fix_items([x for x in f["or"] if isinstance(x, dict)], ir, where)
                if inner:
                    keep.append({"or": inner})
                continue
            c = self._fix_col(str(f.get("col", "")), ir, where)
            if c:
                keep.append(dict(f, col=c))
        return keep

    def _columns(self, ir):
        proj = []
        for p in ir["projection"]:
            f = self._fix_col(p, ir, "projection")
            if f:
                proj.append(f)
        ir["projection"] = proj or ["*"]

        ir["group_by"] = [g for g in (self._fix_col(x, ir, "group_by") for x in ir["group_by"]) if g]
        ir["filters"] = self._fix_items(ir["filters"], ir, "filters")
        ir["having"] = self._fix_items(ir["having"], ir, "having")

        keep = []
        for o in ir["order_by"]:
            col = str(o.get("col", "")).strip()
            if col.upper() in COUNT_ALIASES:
                self._r(f"order_by {col} -> COUNT(*)")
                col = "COUNT(*)"
            c = self._fix_col(col, ir, "order_by")
            if c:
                keep.append({"col": c, "dir": o.get("dir")})
        ir["order_by"] = keep

        keep = []
        for j in ir["joins"]:
            l, r = self._fix_col(str(j.get("left", "")), ir, "join"), self._fix_col(str(j.get("right", "")), ir, "join")
            if l and r and "." in l and "." in r:
                entry = {"left": l, "right": r}
                if str(j.get("type", "")).upper() in ("LEFT", "RIGHT"):
                    entry["type"] = str(j["type"]).upper()
                if isinstance(j.get("source"), dict) and isinstance(j["source"].get("subquery"), dict):
                    entry["source"] = {"subquery": self._nested(j["source"]["subquery"]),
                                       "alias": str(j["source"].get("alias", "")).upper(),
                                       "as": j["source"].get("as") or {}}
                keep.append(entry)
            elif l and r:
                self._w("join side without table qualifier dropped")
        ir["joins"] = keep

    def _ops_list(self, items, key):
        keep = []
        for f in items:
            if isinstance(f.get("or"), list):
                inner = self._ops_list([x for x in f["or"] if isinstance(x, dict)], key)
                if inner:
                    keep.append({"or": inner})
                continue
            raw = str(f.get("op", "")).strip()
            op = raw.upper()
            if op not in CANON_OPS:
                op = OP_ALIASES.get(op) or OP_ALIASES.get(raw)
                if op:
                    self._r(f"operator {raw} -> {op}")
            if op not in CANON_OPS:
                self._u(f"{key}: unknown operator {raw!r}")
                continue
            val = f.get("val")
            if isinstance(val, dict) and isinstance(val.get("subquery"), dict):
                if op in ("LIKE", "NOT_LIKE", "BETWEEN", "IS_NULL", "IS_NOT_NULL"):
                    self._u(f"{key}: operator {op} cannot take a subquery")
                    continue
                keep.append({"col": f["col"], "op": op, "val": {"subquery": self._nested(val["subquery"])}})
                continue
            if op in ("IN", "NOT_IN") and not isinstance(val, list):
                val = [val]
                self._r(f"{op} value wrapped in list")
            if op == "BETWEEN" and not (isinstance(val, list) and len(val) == 2):
                self._u(f"{key}: BETWEEN needs two values")
                continue
            if isinstance(val, dict) and not (op == "EQ" and val.get("extreme") in ("MIN", "MAX")):
                self._u(f"{key}: bad dict value for {op}")
                continue
            if op not in ("IN", "NOT_IN", "BETWEEN", "IS_NULL", "IS_NOT_NULL") and isinstance(val, list):
                self._u(f"{key}: non-scalar value for {op}")
                continue
            keep.append({"col": f["col"], "op": op, "val": self._coerce_val(f["col"], val)})
        return keep

    def _operators(self, ir):
        for key in ("filters", "having"):
            ir[key] = self._ops_list(ir[key], key)

    @staticmethod
    def _coerce_val(col, val):
        _, _, c = S.parse_expr(col)
        typ = next((S.field_type(t, c.split(".")[-1]) for t in S.TABLES if c.split(".")[-1] in S.fields(t)), None)
        def conv(v):
            if typ in ("INTEGER",) and isinstance(v, str) and re.fullmatch(r"-?\d+", v):
                return int(v)
            if typ in ("FLOAT", "TIMESTAMP") and isinstance(v, str) and re.fullmatch(r"-?\d+(\.\d+)?", v):
                return float(v)
            return v
        return [conv(v) for v in val] if isinstance(val, list) else conv(val)

    # -- HAVING / comparatives -------------------------------------------
    def _having(self, ir, sig):
        keep = []
        for f in ir["filters"]:
            if "col" in f and S.parse_expr(f["col"])[0]:
                ir["having"].append(f)
                self._r(f"moved aggregate filter {f['col']} to having")
            else:
                keep.append(f)
        ir["filters"] = keep
        fixed = []
        for h in ir["having"]:
            if "col" in h and not S.parse_expr(h["col"])[0] and h["col"] not in ir["group_by"]:
                self._r(f"having column {h['col']} -> COUNT(*)")
                h = dict(h, col="COUNT(*)")
            fixed.append(h)
        ir["having"] = fixed
        if ir["having"] and ir["intent"] != "AGGREGATION":
            ir["intent"] = "AGGREGATION"
            self._r("intent -> AGGREGATION (HAVING present)")

    def _comparative(self, ir, sig):
        if not sig.comparative:
            return
        op, val = sig.comparative
        def leaves(items):
            for x in items:
                if isinstance(x.get("or"), list):
                    yield from leaves([y for y in x["or"] if isinstance(y, dict)])
                else:
                    yield x
        allf = list(leaves(ir["having"])) + list(leaves(ir["filters"]))
        present = any(_num(x.get("val")) == val for x in allf if isinstance(x.get("val"), (int, float, str)))
        present = present or any(isinstance(x.get("val"), dict) for x in allf)
        if present:
            return
        if sig.freq_cue or ir["intent"] == "AGGREGATION":
            ir["having"].append({"col": "COUNT(*)", "op": op, "val": val})
            ir["intent"] = "AGGREGATION"
            self._r(f"comparative '{op} {val}' injected into having")
        else:
            self._w(f"comparative '{op} {val}' not placed (no aggregation context)")

    def _temporal(self, ir, sig):
        if not sig.temporal or not ir["relations"]:
            return
        ts = next((c for c, t in S.fields(ir["relations"][0]).items() if t == "TIMESTAMP"), None)
        if ts is None:
            self._w("temporal constraint in NL but relation has no TIMESTAMP field")
            return
        if any(S.unwrap_time(S.parse_expr(f["col"])[2])[1].split(".")[-1] == ts for f in ir["filters"] if "col" in f):
            return
        col = f"{ir['relations'][0]}.{ts}" if len(ir["relations"]) > 1 else ts
        for op, val in sig.temporal:
            ir["filters"].append({"col": col, "op": op, "val": val})
            self._r(f"temporal filter injected: {ts} {op} {val}")

    # -- structure --------------------------------------------------------
    def _group_by(self, ir):
        nonagg = [p for p in ir["projection"] if S.parse_expr(p)[0] is None and p != "*"]
        has_agg = (any(S.parse_expr(p)[0] for p in ir["projection"]) or ir["having"]
                   or any(S.parse_expr(o["col"])[0] for o in ir["order_by"]))
        if ir["intent"] == "AGGREGATION" and not ir["group_by"] and nonagg and has_agg:
            ir["group_by"] = nonagg[:]
            self._r(f"group_by inferred: {nonagg}")

    def _joins(self, ir):
        rels = ir["relations"]
        for r in rels[1:]:
            linked = any(r in (j["left"].split(".")[0], j["right"].split(".")[0]) for j in ir["joins"])
            if linked:
                continue
            for d in rels[:rels.index(r)]:
                p = S.join_path(d, r)
                if p:
                    ir["joins"].append({"left": f"{d}.{p[0]}", "right": f"{r}.{p[1]}"})
                    self._r(f"join inferred: {d}.{p[0]} = {r}.{p[1]}")
                    break
            else:
                self._w(f"no join path for {r}")

    def _order_limit(self, ir, sig):
        for o in ir["order_by"]:
            d = str(o.get("dir") or "").upper()
            if d not in ("ASC", "DESC"):
                o["dir"] = sig.order_dir or ("DESC" if S.parse_expr(o["col"])[0] else "ASC")
                self._r(f"order direction filled: {o['dir']}")
            else:
                o["dir"] = d
        has_extreme = any(isinstance(h.get("val"), dict) for h in ir["having"])
        if not ir["order_by"] and sig.freq_order and ir["group_by"] and not has_extreme:
            ir["order_by"] = [{"col": "COUNT(*)", "dir": sig.freq_order}]
            self._r("order_by inferred from 'most/least common'")
        if ir["limit"] is None and sig.limit:
            ir["limit"] = sig.limit
            self._r(f"limit recovered from NL: {sig.limit}")
        if ir["limit"] is not None and ir["limit"] < 0:
            ir["limit"] = None
            self._r("negative limit removed")

    def _agg_wildcard(self, ir):
        nonagg = [p for p in ir["projection"] if S.parse_expr(p)[0] is None and p != "*"]
        fcols = [S.parse_expr(f["col"])[2] for f in ir["filters"] if "col" in f]
        def pick():
            for c in nonagg + fcols:
                bare = c.split(".")[-1]
                if any(S.field_type(t, bare) in S.NUMERIC_TYPES for t in ir["relations"]):
                    return c
            return (nonagg + fcols or [None])[0]
        def fix(e):
            func, dist, col = S.parse_expr(e)
            if func in ("SUM", "AVG", "MIN", "MAX") and col in ("*", "ALL"):
                c = pick()
                if c:
                    self._r(f"{func}(*) -> {func}({c})")
                    return f"{func}({'DISTINCT ' if dist else ''}{c})"
            return e
        ir["projection"] = [fix(p) for p in ir["projection"]]
        for h in ir["having"]:
            h["col"] = fix(h["col"])
        for o in ir["order_by"]:
            o["col"] = fix(o["col"])

    def _type_check(self, ir):
        for f in ir["filters"]:
            if "col" not in f:
                continue
            c = f["col"].split(".")[-1]
            if f["op"] in ("GT", "GTE", "LT", "LTE") and any(S.field_type(t, c) == "TEXT" for t in ir["relations"]):
                self._u(f"numeric operator {f['op']} on TEXT field {c}")
