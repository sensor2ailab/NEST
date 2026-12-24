"""Stage 3: deterministic, parameterised IR -> SQL compiler (no neural inference)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

from . import schema as S

_TF = {"YEAR": "%Y", "MONTH": "%m", "DAY": "%d"}
_CMP_KW = {"IN": "IN", "NOT_IN": "NOT IN"}
_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SQL_OPS = {"EQ": "=", "NEQ": "!=", "GT": ">", "GTE": ">=", "LT": "<", "LTE": "<=",
            "LIKE": "LIKE", "NOT_LIKE": "NOT LIKE"}
IR_KEYS = ["intent", "relations", "projection", "filters", "group_by", "having",
           "order_by", "joins", "distinct", "limit"]


class CompileError(Exception):
    pass


@dataclass
class SQLResult:
    sql: Optional[str]
    params: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    success: bool = True
    error: Optional[str] = None


def inline_params(sql: str, params: list) -> str:
    """Substitute '?' placeholders with SQL literals (for display / SQL-level metrics only)."""
    it = iter(params)

    def lit(v):
        if isinstance(v, bool):
            return "1" if v else "0"
        if isinstance(v, (int, float)):
            return repr(v)
        return "'" + str(v).replace("'", "''") + "'"

    return re.sub(r"\?", lambda _m: lit(next(it)), sql)


class Compiler:
    """K : IR(S) -> SQL(S). Same IR always yields the same SQL.
    auto_join=False (join-inference ablation): a relation with no `joins` entry becomes a CROSS JOIN."""

    def __init__(self, auto_join: bool = True):
        self.auto_join = auto_join

    def compile(self, ir: dict) -> SQLResult:
        warnings: list[str] = []
        params: list[Any] = []
        try:
            sql = self._compile(ir, warnings, params)
        except CompileError as e:
            return SQLResult(None, [], warnings, False, str(e))
        return SQLResult(sql, params, warnings, True)

    # ------------------------------------------------------------------
    def _compile(self, ir, warnings, params, as_map=None) -> str:
        intent = ir.get("intent", "SELECT")
        rels = list(ir.get("relations") or [])
        if not rels:
            raise CompileError("no relations")
        for r in rels:
            if r not in S.TABLES:
                raise CompileError(f"unknown table {r}")
        joins = ir.get("joins") or []
        self.sources = {}                                   # derived-table alias -> output columns
        for j in joins:
            src = j.get("source")
            if isinstance(src, dict):
                sir = src.get("subquery") or {}
                cols = {p.split(".")[-1].upper() for p in sir.get("projection", [])
                        if S.parse_expr(p)[0] is None and p != "*"} | {k.upper() for k in (src.get("as") or {})}
                self.sources[str(src.get("alias", "")).upper()] = cols
        self.rels, self.multi, self.warnings = rels, len(rels) > 1 or bool(self.sources), warnings
        self.as_map = {v: k for k, v in (as_map or {}).items()}

        proj = list(ir.get("projection") or ["*"])
        group_by = [g for g in (ir.get("group_by") or []) if S.parse_expr(g)[0] is None]
        if len(group_by) != len(ir.get("group_by") or []):
            warnings.append("stripped aggregate expression from group_by")

        nonagg = [p for p in proj if S.parse_expr(p)[0] is None and p != "*"]
        infer_col = next((c for c in nonagg if c not in group_by), None) or (nonagg[0] if nonagg else None)

        select = ", ".join(self._expr(p, infer_col) + (f" AS {self.as_map[p]}" if p in self.as_map else "")
                           for p in proj)
        sql = "SELECT " + ("DISTINCT " if ir.get("distinct") else "") + select
        frm = self._from(joins, params)
        sql += " FROM " + frm

        where = []
        for f in ir.get("filters") or []:
            where.append(self._cond(f, params, infer_col))
        if where:
            sql += " WHERE " + " AND ".join(where)
        if group_by:
            sql += " GROUP BY " + ", ".join(self._q(g) for g in group_by)
        self._sub = (frm, (" WHERE " + " AND ".join(where)) if where else "",
                     list(params), ", ".join(self._q(g) for g in group_by))

        having = [self._cond(h, params, infer_col, agg=True) for h in ir.get("having") or []]
        if having:
            sql += " HAVING " + " AND ".join(having)

        order = []
        for o in ir.get("order_by") or []:
            col, d = o.get("col", ""), str(o.get("dir", "ASC")).upper()
            if d not in ("ASC", "DESC"):
                raise CompileError(f"bad order direction {d}")
            func, _, inner = S.parse_expr(col)
            if func == "COUNT" and not group_by and not ir.get("having"):
                # global aggregation: ORDER BY COUNT(*) is meaningless
                if infer_col is None:
                    warnings.append("dropped ORDER BY on global aggregate")
                    continue
                warnings.append("replaced ORDER BY COUNT(*) with first projection column")
                col = infer_col
            order.append(f"{self._expr(col, infer_col)} {d}")
        if order:
            sql += " ORDER BY " + ", ".join(order)

        lim = ir.get("limit")
        if lim is not None:
            if not isinstance(lim, int) or isinstance(lim, bool) or lim < 0:
                raise CompileError(f"bad limit {lim!r}")
            sql += f" LIMIT {lim}"

        if intent == "EXISTS":
            sql = f"SELECT EXISTS({sql})"
        elif intent not in ("SELECT", "AGGREGATION"):
            raise CompileError(f"bad intent {intent}")
        return sql

    # ------------------------------------------------------------------
    def _q(self, col: str) -> str:
        """Validate + qualify a column reference."""
        if col == "*":
            return "*"
        fn, inner = S.unwrap_time(col)
        if fn:
            q = self._q(inner)
            if fn in ("DATE", "TIME"):
                return f"{fn}({q})"
            if fn == "DAYOFWEEK":                          # MySQL numbering: Sunday = 1
                return f"(CAST(strftime('%w', {q}) AS INTEGER) + 1)"
            return f"CAST(strftime('{_TF[fn]}', {q}) AS INTEGER)"
        if "." in col and col.split(".", 1)[0].upper() in self.sources:
            t, c = col.split(".", 1)[0].upper(), col.split(".", 1)[1].upper()
            if c not in self.sources[t]:
                raise CompileError(f"unknown column {t}.{c}")
            return f"{t}.{c}"
        if "." not in col and S.col_owner(col.upper(), self.rels) is None:
            for a, cols in self.sources.items():
                if col.upper() in cols:
                    return f"{a}.{col.upper()}"
        if "." in col:
            t, c = col.split(".", 1)
            t, c = S.canon_table(t), c.upper()
            if t not in self.rels:
                raise CompileError(f"column {col} references table not in relations")
        else:
            c = col.upper()
            t = S.col_owner(c, self.rels)
            if t is None:
                raise CompileError(f"unknown column {col}")
        if not _IDENT.match(c) or c not in S.fields(t):
            raise CompileError(f"unknown column {t}.{c}")
        return f"{t}.{c}" if self.multi else c

    def _expr(self, e: str, infer_col: Optional[str]) -> str:
        func, distinct, col = S.parse_expr(e)
        if func is None:
            return self._q(col)
        if func == "COUNT" and not distinct:
            return "COUNT(*)"                       # COUNT(1)/COUNT(ALL)/COUNT(id) -> COUNT(*)
        if col in ("*", "ALL"):
            if func != "COUNT":
                if infer_col is None:
                    raise CompileError(f"{func}(*) with no column to infer")
                self.warnings.append(f"inferred column {infer_col} for {func}(*)")
                col = infer_col
            else:
                return "COUNT(*)"
        return f"{func}({'DISTINCT ' if distinct else ''}{self._q(col)})"

    def _from(self, joins: list, params: list) -> str:
        src = [j for j in joins if isinstance(j.get("source"), dict)]
        if src:                                           # one outer / inner join with a derived table
            if len(src) != 1 or len(self.rels) != 1 or len(joins) != 1:
                raise CompileError("only a single derived-table join is supported")
            j, base = src[0], self.rels[0]
            typ = str(j.get("type", "INNER")).upper()
            s_ = j["source"]
            sub = Compiler(self.auto_join)._compile(s_["subquery"], self.warnings, params, s_.get("as"))
            on = f"{self._q(j['left'])} = {self._q(j['right'])}"
            alias = str(s_["alias"]).upper()
            if not _IDENT.match(alias):
                raise CompileError("bad alias")
            if typ == "RIGHT":                            # A RIGHT JOIN (sub) == (sub) LEFT JOIN A
                return f"({sub}) AS {alias} LEFT JOIN {base} ON {on}"
            if typ not in ("INNER", "LEFT"):
                raise CompileError(f"bad join type {typ}")
            return f"{base} {'LEFT ' if typ == 'LEFT' else ''}JOIN ({sub}) AS {alias} ON {on}"
        frm = self.rels[0]
        done = {self.rels[0]}
        for r in self.rels[1:]:
            on = None
            for j in joins:
                lt, rt = self._tbl(j.get("left", "")), self._tbl(j.get("right", ""))
                if {lt, rt} >= {r} and (lt in done or rt in done) and lt != rt:
                    on = j
                    break
            if on is None:
                path = next((S.join_path(d, r) for d in done if S.join_path(d, r)), None) if self.auto_join else None
                if path is None:
                    self.warnings.append(f"no join for {r}; using CROSS JOIN")
                    frm += f" CROSS JOIN {r}"
                    done.add(r)
                    continue
                d = next(d for d in done if S.join_path(d, r))
                on = {"left": f"{d}.{path[0]}", "right": f"{r}.{path[1]}"}
                self.warnings.append(f"auto-joined {r}")
            typ = str(on.get("type", "INNER")).upper()
            if typ not in ("INNER", "LEFT"):
                raise CompileError(f"unsupported join type {typ} on a table")
            frm += f" {'LEFT ' if typ == 'LEFT' else ''}JOIN {r} ON {self._q(on['left'])} = {self._q(on['right'])}"
            done.add(r)
        return frm

    def _tbl(self, ref: str) -> Optional[str]:
        return S.canon_table(ref.split(".")[0]) if "." in ref else S.col_owner(ref.upper(), self.rels)

    def _cond(self, f: dict, params: list, infer_col, agg: bool = False) -> str:
        if isinstance(f.get("or"), list):
            if not f["or"]:
                raise CompileError("empty OR group")
            return "(" + " OR ".join(self._cond(x, params, infer_col, agg) for x in f["or"]) + ")"
        op, val = str(f.get("op", "")).upper(), f.get("val")
        col = self._expr(f.get("col", ""), infer_col) if agg or S.parse_expr(f.get("col", ""))[0] \
            else self._q(f.get("col", ""))
        if isinstance(val, dict) and isinstance(val.get("subquery"), dict):
            if op not in _SQL_OPS or op in ("LIKE", "NOT_LIKE"):
                if op not in _CMP_KW:
                    raise CompileError(f"operator {op} cannot take a subquery")
            sub = Compiler(self.auto_join)._compile(val["subquery"], self.warnings, params)
            return f"{col} {_CMP_KW.get(op) or _SQL_OPS[op]} ({sub})"
        if isinstance(val, dict) and val.get("extreme") in ("MIN", "MAX") and agg and op == "EQ":
            frm, wh, wparams, grp = self._sub
            if not grp:
                raise CompileError("extreme needs group_by")
            params.extend(wparams)
            return (f"{col} = (SELECT {val['extreme']}(cnt) FROM "
                    f"(SELECT COUNT(*) AS cnt FROM {frm}{wh} GROUP BY {grp}) AS a)")
        if op in ("IS_NULL", "IS_NOT_NULL"):
            return f"{col} IS {'NOT ' if op == 'IS_NOT_NULL' else ''}NULL"
        if op == "BETWEEN":
            if not (isinstance(val, list) and len(val) == 2):
                raise CompileError("BETWEEN needs [lo, hi]")
            self._bind(val[0], params), self._bind(val[1], params)
            return f"{col} BETWEEN ? AND ?"
        if op in ("IN", "NOT_IN"):
            if not (isinstance(val, list) and val):
                raise CompileError("IN needs a non-empty list")
            for v in val:
                self._bind(v, params)
            return f"{col} {'NOT ' if op == 'NOT_IN' else ''}IN ({', '.join('?' * len(val))})"
        if op in _SQL_OPS:
            self._bind(val, params)
            return f"{col} {_SQL_OPS[op]} ?"
        raise CompileError(f"unknown operator {op!r}")

    @staticmethod
    def _bind(v, params):
        if isinstance(v, (str, int, float, bool)):
            params.append(v)
        else:
            raise CompileError(f"unbindable value {v!r}")


def compile_from_stage2(stage2_result, compiler: Optional[Compiler] = None, min_conf: float = 0.60) -> SQLResult:
    """Gate compilation on the Stage-2 confidence (blocked if c < 0.60)."""
    compiler = compiler or Compiler()
    if stage2_result.confidence < min_conf:
        return SQLResult(None, [], [], False, f"blocked: confidence {stage2_result.confidence:.2f} < {min_conf}")
    return compiler.compile(stage2_result.ir)
