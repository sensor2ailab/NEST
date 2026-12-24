"""Stage 0 (offline): dataset canonicalisation.

Raw (NL, SQL) pairs -> one deterministic canonical IR per intent:
  * operator normalisation        (= -> EQ, >= -> GTE, ...)
  * join normalisation            (comma / INNER JOIN / JOIN ... -> explicit joins list)
  * aggregation/order norm.       (COUNT(1)/COUNT(id) -> COUNT(*), ORDER BY alias -> expression)
  * temporal normalisation        (>= lo AND <= hi on TIMESTAMP -> BETWEEN [lo, hi])
  * schema pollution removal      (raw Zeek names -> canonical names, aliases removed)
"""
from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Optional

import sqlglot
from sqlglot import exp

from . import schema as S
from .stage3 import IR_KEYS

OPS = [(exp.EQ, "EQ"), (exp.NEQ, "NEQ"), (exp.GTE, "GTE"), (exp.GT, "GT"),
       (exp.LTE, "LTE"), (exp.LT, "LT")]
AGGS = [(exp.Count, "COUNT"), (exp.Sum, "SUM"), (exp.Avg, "AVG"), (exp.Min, "MIN"), (exp.Max, "MAX")]


class UnsupportedSQL(Exception):
    """SQL uses a construct the IR cannot express (UNION, FULL JOIN, self-join, arithmetic, ...)."""


def parse(sql: str) -> exp.Expression:
    stmts = [x for x in sqlglot.parse(sql.strip().rstrip(";"), read="mysql") if x is not None]
    if len(stmts) > 1:
        # "DROP TABLE ..; CREATE TEMPORARY TABLE t (..); SELECT .. FROM t": the temp table is a schema table
        # (BUILDING_AVG_TEMP), so only the final SELECT is translated.
        if not all(isinstance(x, (exp.Drop, exp.Create)) for x in stmts[:-1]):
            raise UnsupportedSQL("multiple statements")
    return stmts[-1]


def _from_node(sel):
    return sel.args.get("from_") or sel.args.get("from")


def _conjuncts(n):
    if n is None:
        return []
    if isinstance(n, exp.Paren):
        return _conjuncts(n.this)
    if isinstance(n, exp.And):
        return _conjuncts(n.this) + _conjuncts(n.expression)
    return [n]


def _disjuncts(n):
    if isinstance(n, exp.Paren):
        return _disjuncts(n.this)
    if isinstance(n, exp.Or):
        return _disjuncts(n.this) + _disjuncts(n.expression)
    return [n]


def _extreme(c, tree):
    """HAVING COUNT(x) = (SELECT MIN|MAX(cnt) FROM (SELECT COUNT(*) AS cnt FROM <same> GROUP BY <same>) AS a)
    -> 'MIN' / 'MAX' (the 'most / least frequent group' idiom), else None."""
    if not (isinstance(c, exp.EQ) and isinstance(c.this, exp.Count) and isinstance(c.expression, exp.Subquery)):
        return None
    sub = c.expression.this
    if not (isinstance(sub, exp.Select) and len(sub.expressions) == 1):
        return None
    agg = sub.expressions[0]
    agg = agg.this if isinstance(agg, exp.Alias) else agg
    if not isinstance(agg, (exp.Min, exp.Max)):
        return None
    frm = _from_node(sub)
    if frm is None or not isinstance(frm.this, exp.Subquery):
        return None
    inner = frm.this.this
    if not (isinstance(inner, exp.Select) and len(inner.expressions) == 1):
        return None
    ie = inner.expressions[0]
    ie = ie.this if isinstance(ie, exp.Alias) else ie
    if not isinstance(ie, exp.Count):
        return None
    same = lambda k: (inner.args.get(k).sql(dialect="mysql").lower() if inner.args.get(k) else None) == \
                     (tree.args.get(k).sql(dialect="mysql").lower() if tree.args.get(k) else None)
    if not (same("where") and same("group")):
        return None
    if _from_node(inner).this.name.lower() != _from_node(tree).this.name.lower():
        return None
    return "MIN" if isinstance(agg, exp.Min) else "MAX"


def _lit(n):
    if isinstance(n, exp.Paren):
        return _lit(n.this)
    if isinstance(n, exp.Neg):
        return -_lit(n.this)
    if isinstance(n, exp.Boolean):
        return bool(n.this)
    if isinstance(n, exp.Literal):
        if n.is_string:
            return n.this
        s = n.this
        return float(s) if any(c in s for c in ".eE") else int(s)
    raise UnsupportedSQL(f"non-literal value: {n.sql()}")


_TIME_FNS = ((exp.Year, "YEAR"), (exp.Month, "MONTH"), (exp.Day, "DAY"), (exp.DayOfWeek, "DAYOFWEEK"))
_DATEISH = (exp.TsOrDsToDate, exp.Date, exp.TsOrDsToTimestamp)


def _compact(ir: dict) -> dict:
    """Nested (sub)query IR omits empty fields: shorter targets for the SLM; Stage 2 refills the defaults."""
    keep = ("intent", "relations", "projection")
    return {k: v for k, v in ir.items() if k in keep or v not in (None, False, [], "")}


class _Ctx:
    """Resolves aliases / qualifiers for one SELECT."""

    def __init__(self, sel, alias_exprs=None, depth=0):
        self.depth, self.extra = depth, []
        frm = _from_node(sel)
        if frm is None or not isinstance(frm.this, exp.Table):
            raise UnsupportedSQL("FROM must be a plain table")
        exprs = list(sel.expressions) + list(alias_exprs or [])
        self.select_alias = {e.alias.lower(): e.this for e in exprs if isinstance(e, exp.Alias)}
        self.rel, self.alias, self.derived = [], {}, {}
        for t in [frm.this] + [j.this for j in sel.args.get("joins") or []]:
            if isinstance(t, exp.Subquery):
                if not t.alias or not isinstance(t.this, exp.Select) or depth >= 2:
                    raise UnsupportedSQL("derived table")
                ir, as_map = _build(t.this, depth=depth + 1)
                self.derived[t.alias.lower()] = (t.alias.upper(), _compact(ir), as_map)
                continue
            if not isinstance(t, exp.Table):
                raise UnsupportedSQL("join target must be a table")
            ct = S.canon_table(t.name)
            if ct in self.rel:
                raise UnsupportedSQL("self-join")
            self.rel.append(ct)
            self.alias[t.name.lower()] = ct
            if t.alias:
                self.alias[t.alias.lower()] = ct

    @property
    def n_sources(self):
        return len(self.rel) + len(self.derived)

    def order_idx(self, qualified: str) -> int:
        t = qualified.split(".")[0]
        return self.rel.index(t) if t in self.rel else 99

    def derived_cols(self, key):
        alias, ir, as_map = self.derived[key]
        return {p.split(".")[-1] for p in ir["projection"] if S.parse_expr(p)[0] is None and p != "*"} | set(as_map)

    def source_of(self, sub):
        alias, ir, as_map = self.derived[sub.alias.lower()]
        return {"subquery": ir, "alias": alias, "as": as_map}

    def sub(self, select) -> dict:
        if self.depth >= 2:
            raise UnsupportedSQL("nesting too deep")
        return {"subquery": _compact(_build(select, depth=self.depth + 1)[0])}

    def col(self, c: exp.Column) -> str:
        name = S.canon_col(c.name)
        q = c.table.lower() if c.table else None
        if q and q in self.derived:
            return f"{self.derived[q][0]}.{name}"
        if self.n_sources == 1:
            return name
        if q:
            t = self.alias.get(q)
            if t is None:
                raise UnsupportedSQL(f"unknown qualifier {c.table}")
        else:
            t = S.col_owner(name, self.rel)
            if t is None:
                for k in self.derived:
                    if name in self.derived_cols(k):
                        return f"{self.derived[k][0]}.{name}"
        return f"{t}.{name}" if t else name

    def expr(self, e) -> str:
        if isinstance(e, exp.Alias):
            e = e.this
        if isinstance(e, exp.Paren):
            return self.expr(e.this)
        if isinstance(e, exp.Star):
            return "*"
        if isinstance(e, exp.Column):
            if not e.table and e.name.lower() in self.select_alias:      # HAVING avg_co2 > 350 -> AVG(CO2_CONCENTRATION)
                return self.expr(self.select_alias[e.name.lower()])
            return "*" if isinstance(e.this, exp.Star) else self.col(e)
        if isinstance(e, (exp.Date, exp.TsOrDsToDate)):
            return f"DATE({self.expr(e.this)})"
        if isinstance(e, exp.Time):
            return f"TIME({self.expr(e.this)})"
        for cls, fn in _TIME_FNS:
            if isinstance(e, cls):
                a = e.this.this if isinstance(e.this, _DATEISH) else e.this
                return f"{fn}({self.expr(a)})"
        if isinstance(e, exp.Extract) and str(e.this.name).upper() in ("YEAR", "MONTH", "DAY"):
            return f"{str(e.this.name).upper()}({self.expr(e.expression)})"
        for cls, fn in AGGS:
            if isinstance(e, cls):
                arg = e.this
                if isinstance(arg, exp.Case):      # AGG(CASE WHEN c THEN x END) == AGG(x) WHERE c  (single-aggregate selects)
                    ifs = arg.args.get("ifs") or []
                    if len(ifs) != 1 or arg.args.get("default") is not None or arg.this is not None:
                        raise UnsupportedSQL("complex CASE")
                    for c in _conjuncts(ifs[0].this):
                        self.extra.append(self.cond(c))
                    arg = ifs[0].args["true"]
                if isinstance(arg, exp.Distinct):
                    return f"{fn}(DISTINCT {self.expr(arg.expressions[0])})"
                if fn == "COUNT":
                    return "COUNT(*)"                   # COUNT(1) / COUNT(id) -> COUNT(*)
                return f"{fn}({self.expr(arg)})"
        raise UnsupportedSQL(f"unsupported expression: {e.sql()}")

    def cond(self, n) -> dict:
        if isinstance(n, exp.Paren):
            return self.cond(n.this)
        for cls, op in OPS:
            if isinstance(n, cls):
                col = self.expr(n.this)
                if isinstance(n.expression, exp.Subquery):
                    return {"col": col, "op": op, "val": self.sub(n.expression.this)}
                return {"col": col, "op": op, "val": _lit(n.expression)}
        if isinstance(n, exp.Or):
            ds = _disjuncts(n)
            if all(isinstance(d, exp.EQ) and not isinstance(d.expression, exp.Subquery) for d in ds) \
                    and len({self.expr(d.this) for d in ds}) == 1:
                return {"col": self.expr(ds[0].this), "op": "IN", "val": [_lit(d.expression) for d in ds]}
            if any(isinstance(d, exp.And) for d in ds):
                raise UnsupportedSQL("AND inside OR")
            return {"or": [self.cond(d) for d in ds]}
        if isinstance(n, exp.Like):
            return {"col": self.expr(n.this), "op": "LIKE", "val": _lit(n.expression)}
        if isinstance(n, exp.In):
            q = n.args.get("query")
            if q is not None:
                sel = q.this if isinstance(q, exp.Subquery) else q
                return {"col": self.expr(n.this), "op": "IN", "val": self.sub(sel)}
            return {"col": self.expr(n.this), "op": "IN", "val": [_lit(x) for x in n.expressions]}
        if isinstance(n, exp.Between):
            return {"col": self.expr(n.this), "op": "BETWEEN",
                    "val": [_lit(n.args["low"]), _lit(n.args["high"])]}
        if isinstance(n, exp.Is) and isinstance(n.expression, exp.Null):
            return {"col": self.expr(n.this), "op": "IS_NULL", "val": None}
        if isinstance(n, exp.Not):
            i = n.this
            if isinstance(i, exp.Is) and isinstance(i.expression, exp.Null):
                return {"col": self.expr(i.this), "op": "IS_NOT_NULL", "val": None}
            if isinstance(i, exp.Like):
                return {"col": self.expr(i.this), "op": "NOT_LIKE", "val": _lit(i.expression)}
            if isinstance(i, exp.In) and i.args.get("query") is None:
                return {"col": self.expr(i.this), "op": "NOT_IN", "val": [_lit(x) for x in i.expressions]}
        raise UnsupportedSQL(f"unsupported condition: {n.sql()}")


def _sort_key(d):
    return (d.get("col", "~or"), d.get("op", ""), json.dumps(d.get("val", d.get("or")), sort_keys=True))


def _merge_temporal(filters: list[dict]) -> list[dict]:
    """col >= lo AND col <= hi on a TIMESTAMP column -> BETWEEN [lo, hi]."""
    out, used = [], set()
    for i, a in enumerate(filters):
        if i in used or a.get("op") != "GTE":
            continue
        for j, b in enumerate(filters):
            if j != i and j not in used and b.get("op") == "LTE" and b["col"] == a["col"] \
                    and a["col"].split(".")[-1] == "TIMESTAMP":
                out.append({"col": a["col"], "op": "BETWEEN", "val": [a["val"], b["val"]]})
                used |= {i, j}
                break
    return out + [f for k, f in enumerate(filters) if k not in used]


def _inline_derived(tree, intent, depth):
    """SELECT cols FROM (SELECT ... ) t  ==>  the inner SELECT narrowed to `cols` (no outer clauses allowed)."""
    sub = _from_node(tree).this
    if any(tree.args.get(k) for k in ("where", "group", "having", "order", "limit", "joins", "distinct")) \
            or not isinstance(sub.this, exp.Select):
        raise UnsupportedSQL("derived table with outer clauses")
    inner = sub.this.copy()
    by_name = {}
    for e in inner.expressions:
        key = e.alias if isinstance(e, exp.Alias) else (e.name if isinstance(e, exp.Column) else None)
        if key:
            by_name[key.lower()] = e
    outs = []
    for e in tree.expressions:
        if isinstance(e, exp.Star):
            outs = list(inner.expressions)
            break
        if isinstance(e, exp.Column) and e.name.lower() in by_name:
            outs.append(by_name[e.name.lower()])
        else:
            raise UnsupportedSQL("derived table projection")
    originals = list(inner.expressions)
    inner.set("expressions", outs)
    return _build(inner, intent, depth, originals)[0]


def _build(tree, intent=None, depth=0, alias_exprs=None):
    """SELECT node -> (canonical IR, {output alias: expression})."""
    tree = tree.copy()
    if tree.args.get("with_") or tree.args.get("with"):
        raise UnsupportedSQL("CTE")
    frm = _from_node(tree)
    if frm is not None and isinstance(frm.this, exp.Subquery):
        return _inline_derived(tree, intent, depth), {}
    extremes = []
    if tree.args.get("having"):
        for c in _conjuncts(tree.args["having"].this):
            k = _extreme(c, tree)
            if k:
                extremes.append(k)
                c.set("expression", exp.Literal.number(-1))
    ctx = _Ctx(tree, alias_exprs, depth)

    projection, as_map = [], {}
    if intent == "EXISTS" and all(isinstance(e, exp.Literal) for e in tree.expressions):
        projection = ["*"]                                  # EXISTS(SELECT 1 ...) -> '*'
    else:
        for e in tree.expressions:
            sx = ctx.expr(e)
            projection.append(sx)
            if isinstance(e, exp.Alias):
                as_map[e.alias.upper()] = sx
    if ctx.extra and len(tree.expressions) != 1:
        raise UnsupportedSQL("conditional aggregate mixed with other columns")

    filters, joins = [], []

    def route(n):
        if isinstance(n, exp.EQ) and isinstance(n.this, exp.Column) and isinstance(n.expression, exp.Column) \
                and ctx.n_sources > 1:
            l, r = ctx.col(n.this), ctx.col(n.expression)
            if "." in l and "." in r and l.split(".")[0] != r.split(".")[0]:
                if ctx.order_idx(l) > ctx.order_idx(r):
                    l, r = r, l
                joins.append({"left": l, "right": r})
                return
        filters.append(ctx.cond(n))

    for j in tree.args.get("joins") or []:
        side = j.args.get("side")
        if side == "FULL":
            raise UnsupportedSQL("FULL join")
        start = len(joins)
        for c in _conjuncts(j.args.get("on")):
            if side and not (isinstance(c, exp.EQ) and isinstance(c.this, exp.Column)
                             and isinstance(c.expression, exp.Column)):
                raise UnsupportedSQL("outer join with non-equality ON")
            route(c)
        new = joins[start:]
        if side and len(new) != 1:
            raise UnsupportedSQL("outer join needs exactly one ON equality")
        for entry in new:
            if side:
                entry["type"] = side
            if isinstance(j.this, exp.Subquery):
                entry["source"] = ctx.source_of(j.this)
    where = tree.args.get("where")
    for c in _conjuncts(where.this if where else None):
        route(c)
    filters += ctx.extra

    group_by = [ctx.expr(g) for g in (tree.args["group"].expressions if tree.args.get("group") else [])]   # keep order: it decides ties under ORDER BY .. LIMIT
    having = [ctx.cond(c) for c in _conjuncts(tree.args["having"].this)] if tree.args.get("having") else []
    ext = iter(extremes)
    for h in having:
        if h.get("val") == -1 and h["op"] == "EQ" and extremes:
            h["val"] = {"extreme": next(ext)}

    order_by = []
    if tree.args.get("order"):
        for o in tree.args["order"].expressions:
            e = o.this
            if isinstance(e, exp.Column) and not e.table and e.name.lower() in ctx.select_alias:
                e = ctx.select_alias[e.name.lower()]
            elif isinstance(e, exp.Literal) and not e.is_string:
                e = tree.expressions[int(e.this) - 1]
            order_by.append({"col": ctx.expr(e), "dir": "DESC" if o.args.get("desc") else "ASC"})

    limit = None
    if tree.args.get("limit"):
        limit = int(_lit(tree.args["limit"].expression))
    if tree.args.get("offset"):
        raise UnsupportedSQL("OFFSET")

    has_agg = any(S.parse_expr(p)[0] for p in projection) or group_by or having
    ir = {
        "intent": intent or ("AGGREGATION" if has_agg else "SELECT"),
        "relations": ctx.rel,
        "projection": projection,
        "filters": sorted(_merge_temporal(filters), key=_sort_key),
        "group_by": group_by,
        "having": sorted(having, key=_sort_key),
        "order_by": order_by,
        "joins": sorted(joins, key=lambda j: (j["left"], j["right"])),
        "distinct": bool(tree.args.get("distinct")),
        "limit": limit,
    }
    assert list(ir) == IR_KEYS
    return ir, as_map


def sql_to_ir(sql: str) -> dict:
    """Canonical IR (10 fields, fixed order; nested IR for subqueries). Raises UnsupportedSQL."""
    tree = parse(sql)
    intent = None
    if isinstance(tree, exp.Select) and len(tree.expressions) == 1 and isinstance(tree.expressions[0], exp.Exists):
        tree, intent = tree.expressions[0].this, "EXISTS"
    if not isinstance(tree, exp.Select):
        raise UnsupportedSQL("not a plain SELECT")
    return _build(tree, intent)[0]


_STRF = {"YEAR": "%Y", "MONTH": "%m", "DAY": "%d", "HOUR": "%H", "MINUTE": "%M", "SECOND": "%S"}


def _strf(fmt, arg):
    return exp.Cast(this=exp.Anonymous(this="strftime", expressions=[exp.Literal.string(fmt), arg]),
                    to=exp.DataType.build("INT"))


def _sqlite_dates(node):
    """EXTRACT(MONTH FROM x) / MONTH(x) / DAY(x) / YEAR(x) are not SQLite -> strftime."""
    if isinstance(node, exp.Extract) and str(node.this.name).upper() in _STRF:
        return _strf(_STRF[str(node.this.name).upper()], node.expression)
    if isinstance(node, exp.DayOfWeek):                    # MySQL: Sunday = 1 ; SQLite %w: Sunday = 0
        arg = node.this.this if isinstance(node.this, _DATEISH) else node.this
        return exp.Paren(this=exp.Add(this=_strf("%w", arg), expression=exp.Literal.number(1)))
    for cls, unit in ((exp.Year, "YEAR"), (exp.Month, "MONTH"), (exp.Day, "DAY")):
        if isinstance(node, cls):
            arg = node.this
            if isinstance(arg, (exp.TsOrDsToDate, exp.TsOrDsToTimestamp, exp.TsOrDiToDi)):
                arg = arg.this
            return _strf(_STRF[unit], arg)
    return node


def _swap_right_join(tree):
    """A RIGHT JOIN B ON c  ==  B LEFT JOIN A ON c  (older SQLite has no RIGHT JOIN)."""
    for sel in tree.find_all(exp.Select):
        joins, frm = sel.args.get("joins") or [], _from_node(sel)
        if len(joins) == 1 and joins[0].args.get("side") == "RIGHT" and frm is not None:
            j, old = joins[0], frm.this
            frm.set("this", j.this)
            j.set("this", old)
            j.set("side", "LEFT")
    return tree


def canonicalize_sql(sql: str) -> str:
    """Rename raw tables/columns to canonical names (used to execute gold SQL on the canonical DB)."""
    def fix(node):
        if isinstance(node, exp.Table):
            node.set("this", exp.to_identifier(S.canon_table(node.name)))
            node.set("db", None)                           # drop 'iot.' schema prefix
        elif isinstance(node, exp.Column) and not isinstance(node.this, exp.Star):
            node.set("this", exp.to_identifier(S.canon_col(node.name)))
            if node.table and S.is_table(node.table):
                node.set("table", exp.to_identifier(S.canon_table(node.table)))
        return node
    return _swap_right_join(parse(sql).transform(fix).transform(_sqlite_dates)).sql(dialect="sqlite")


def primary_table(sql: str) -> str:
    try:
        t = parse(sql)
        sel = t if isinstance(t, exp.Select) else t.find(exp.Select)
        frm = _from_node(sel) if sel is not None else None
        tb = frm.this if frm is not None and isinstance(frm.this, exp.Table) else t.find(exp.Table)
        return S.canon_table(tb.name) if tb else "UNKNOWN"
    except Exception:
        return "UNKNOWN"


# ----------------------------------------------------------------------------
# Dataset handling
# ----------------------------------------------------------------------------
_Q_KEYS = ["input", "question", "nl", "nl_query", "natural_language", "text", "utterance"]
_S_KEYS = ["output", "sql", "sql_query", "gold_sql", "query", "target", "sql_statement"]


def load_pairs(path: str) -> list[dict]:
    """Load (question, sql) pairs from .json / .jsonl / .csv. Adjust the key lists above if needed."""
    p = Path(path)
    if p.suffix == ".jsonl":
        rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    elif p.suffix == ".json":
        rows = json.loads(p.read_text())
        if isinstance(rows, dict):
            rows = next(v for v in rows.values() if isinstance(v, list))
    elif p.suffix == ".csv":
        rows = list(csv.DictReader(p.open(newline="", encoding="utf-8")))
    else:
        raise ValueError("use .json, .jsonl or .csv")
    out = []
    for i, r in enumerate(rows):
        low = {k.lower(): v for k, v in r.items()}
        q = next((low[k] for k in _Q_KEYS if k in low and isinstance(low[k], str)), None)
        s = next((low[k] for k in _S_KEYS if k in low and isinstance(low[k], str)), None)
        if q and s:
            out.append({"id": i, "question": q.strip(), "sql": s.strip()})
    if not out:
        raise ValueError(f"no (question, sql) pairs found; keys seen: {list(rows[0])[:10]}")
    return out


def build_records(pairs: list[dict]) -> list[dict]:
    recs = []
    for p in pairs:
        r = dict(p)
        try:
            r["gold_sql_canon"] = canonicalize_sql(p["sql"])
        except Exception:
            r["gold_sql_canon"] = None
        try:
            r["ir"], r["supported"] = sql_to_ir(p["sql"]), True
        except Exception as e:                       # UnsupportedSQL or sqlglot parse errors
            r["ir"], r["supported"], r["why_unsupported"] = None, False, str(e)[:120]
        r["primary"] = r["ir"]["relations"][0] if r["ir"] else primary_table(p["sql"])
        recs.append(r)
    return recs


def schema_split(records: list[dict], test_frac: float = 0.2, seed: int = 42):
    """Paper protocol: partition by primary table (FROM relation) and hold out 20% of EACH group.
    Group quotas use largest-remainder rounding so the total test size is exactly round(frac * N)
    (599 -> 120 test / 479 train)."""
    rng = random.Random(seed)
    groups = defaultdict(list)
    for r in records:
        groups[r["primary"]].append(r)
    names = sorted(groups)
    target = round(test_frac * len(records))
    quota = {g: test_frac * len(groups[g]) for g in names}
    k = {g: int(quota[g]) for g in names}
    for g in sorted(names, key=lambda g: -(quota[g] - k[g]))[: target - sum(k.values())]:
        k[g] += 1
    train, test = [], []
    for g in names:
        items = groups[g][:]
        rng.shuffle(items)
        test += items[: k[g]]
        train += items[k[g]:]
    return train, test


def save_jsonl(rows: list[dict], path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_jsonl(path: str) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
