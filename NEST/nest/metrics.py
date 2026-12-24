"""Evaluation metrics M1-M6 (ER, SS, CF1, mean confidence, stratified accuracy, Ex%)."""
from __future__ import annotations

import re
from collections import defaultdict

from sqlglot import exp

from .stage0 import parse

SS_WEIGHTS = {"exec": 0.30, "nonempty": 0.15, "ncols": 0.10, "distinct": 0.10,
              "agg": 0.15, "having": 0.05, "order_dir": 0.05, "intent": 0.10}
CF1_WEIGHTS = {"DISTINCT": 0.05, "FROM/JOIN": 0.20, "AGGREGATES": 0.05, "ORDER BY": 0.06,
               "GROUP BY": 0.12, "HAVING": 0.12, "WHERE": 0.20, "SELECT": 0.20}   # Table V


# ----------------------------------------------------------------------------
# SQL -> clause feature sets (works for any SQL sqlglot can parse, incl. subqueries)
# ----------------------------------------------------------------------------
def _norm(node) -> str:
    n = node.copy()
    for c in n.find_all(exp.Column):
        c.set("table", None)
    if isinstance(n, exp.Column):
        n.set("table", None)
    for lit in list(n.find_all(exp.Literal)):           # '18' vs 18: same under SQLite type affinity
        if lit.is_string and re.fullmatch(r"-?\d+(\.\d+)?", lit.this):
            lit.replace(exp.Literal.number(lit.this))
    for cnt in list(n.find_all(exp.Count)):            # COUNT(1)/COUNT(col) == COUNT(*) (Stage 0 rule)
        if not isinstance(cnt.this, (exp.Distinct, exp.Star)):
            cnt.set("this", exp.Star())
    return re.sub(r"\s+", " ", n.sql(dialect="sqlite")).upper()


def _conj(n):
    if n is None:
        return []
    if isinstance(n, exp.Paren):
        return _conj(n.this)
    if isinstance(n, exp.And):
        return _conj(n.this) + _conj(n.expression)
    return [n]


def sql_features(sql: str) -> dict:
    tree = parse(sql)
    sel = tree if isinstance(tree, exp.Select) else tree.find(exp.Select)
    if sel is None:
        raise ValueError("no SELECT")
    if len(sel.expressions) == 1 and isinstance(sel.expressions[0], exp.Exists):
        sel = sel.expressions[0].this
    f = {k: set() for k in CF1_WEIGHTS}
    f["tables"], f["nested"] = set(), len(list(sel.find_all(exp.Select))) > 1
    f["ncols"] = len(sel.expressions)
    f["agg_funcs"], f["having_items"], f["order_dirs"] = [], [], []
    for e in sel.expressions:
        e = e.this if isinstance(e, exp.Alias) else e
        if isinstance(e, exp.AggFunc):
            f["AGGREGATES"].add(_norm(e))
            f["agg_funcs"].append(type(e).__name__.upper())
        else:
            f["SELECT"].add(_norm(e))
    for t in sel.find_all(exp.Table):
        f["tables"].add(t.name.upper())
    f["FROM/JOIN"] |= {"T:" + t for t in f["tables"]}
    conds = []
    for j in sel.args.get("joins") or []:
        conds += _conj(j.args.get("on"))
    w = sel.args.get("where")
    conds += _conj(w.this if w else None)
    for c in conds:
        if isinstance(c, exp.EQ) and isinstance(c.this, exp.Column) and isinstance(c.expression, exp.Column) \
                and c.this.table != c.expression.table:
            f["FROM/JOIN"].add("J:" + " = ".join(sorted([c.this.name.upper(), c.expression.name.upper()])))
        else:
            f["WHERE"].add(_norm(c))
    if sel.args.get("group"):
        f["GROUP BY"] = {_norm(g) for g in sel.args["group"].expressions}
    if sel.args.get("having"):
        for c in _conj(sel.args["having"].this):
            f["HAVING"].add(_norm(c))
            f["having_items"].append(_norm(c))
    if sel.args.get("order"):
        for o in sel.args["order"].expressions:
            d = "DESC" if o.args.get("desc") else "ASC"
            e = o.this
            aliases = {x.alias.lower(): x.this for x in sel.expressions if isinstance(x, exp.Alias)}
            if isinstance(e, exp.Column) and e.name.lower() in aliases:
                e = aliases[e.name.lower()]
            f["ORDER BY"].add(f"{_norm(e)} {d}")
            f["order_dirs"].append(d)
    if sel.args.get("distinct"):
        f["DISTINCT"].add("DISTINCT")
    f["has_join"] = len([x for x in f["FROM/JOIN"] if x.startswith("J:")]) > 0 or len(f["tables"]) > 1
    f["has_agg"] = bool(f["AGGREGATES"]) or bool(f["GROUP BY"]) or bool(f["HAVING"])
    return f


def complexity(feat: dict) -> str:
    if feat["nested"] or feat["has_join"]:
        return "COMPLEX"
    if feat["has_agg"] or feat["ORDER BY"]:
        return "MEDIUM"
    return "SIMPLE"


# ----------------------------------------------------------------------------
def clause_f1(pred: dict | None, gold: dict) -> dict:
    """Per-clause F1. A clause empty in both pred and gold is skipped (None)."""
    out = {}
    for k in CF1_WEIGHTS:
        g, p = gold[k], (pred[k] if pred else set())
        if not g and not p:
            out[k] = None
            continue
        tp = len(g & p)
        prec, rec = tp / len(p) if p else 0.0, tp / len(g) if g else 0.0
        out[k] = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return out


def semantic_score(question: str, pred: dict | None, gold: dict, ex_ok: bool, nonempty: bool,
                   ncols: int, gold_ncols: int) -> tuple[float, dict]:
    """Weighted composite of the eight binary checks (M2)."""
    ql = question.lower()
    c = dict.fromkeys(SS_WEIGHTS, False)
    c["exec"], c["nonempty"] = ex_ok, ex_ok and nonempty
    c["ncols"] = ex_ok and ncols == gold_ncols
    if pred is not None:
        c["distinct"] = bool(pred["DISTINCT"]) == bool(gold["DISTINCT"])
        c["agg"] = sorted(pred["agg_funcs"]) == sorted(gold["agg_funcs"])
        c["having"] = (not gold["HAVING"]) or (sorted(pred["having_items"]) == sorted(gold["having_items"]))
        c["order_dir"] = (not gold["order_dirs"]) or pred["order_dirs"] == gold["order_dirs"]
        need = []
        if re.search(r"\b(how many|number of|count)\b", ql):
            need.append("COUNT")
        if re.search(r"\b(average|mean)\b", ql):
            need.append("AVG")
        c["intent"] = ex_ok and all(n in pred["agg_funcs"] for n in need)
    score = sum(SS_WEIGHTS[k] for k, v in c.items() if v)
    return round(score, 4), c


def rows_equal(pred_rows, gold_rows, ordered: bool) -> bool:
    """Exact multiset equality; if the gold SQL has ORDER BY, row order must match too.
    Empty-vs-empty is reported as equal here; callers decide whether such cases count."""
    pk, gk = _rows(pred_rows), _rows(gold_rows)
    return pk == gk if ordered else sorted(pk) == sorted(gk)


def _rows(rows):
    return [repr(tuple(round(v, 6) if isinstance(v, float) else v for v in r)) for r in rows]


def result_key(rows):
    return sorted(repr(tuple(round(v, 6) if isinstance(v, float) else v for v in r)) for r in rows)


def aggregate(results: list[dict]) -> dict:
    n = len(results)
    mean = lambda xs: sum(xs) / len(xs) if xs else 0.0
    inf = [r for r in results if r["informative"]]
    rep = {
        "N": n,
        "N_informative": len(inf),
        "N_correct": sum(r["ex_match"] for r in inf),
        "ER_%": 100 * mean([r["exec_ok"] for r in results]),
        "EX_%": _pct(r["ex_match"] for r in inf),
        "non_empty_%": 100 * mean([r["nonempty"] for r in results]),
        "aux_heuristic_SS>=0.80_%": 100 * mean([r["ss"] >= 0.80 for r in results]),
        "aux_heuristic_SS==1.00_%": 100 * mean([r["ss"] >= 0.9999 for r in results]),
        "aux_heuristic_SS_mean (NOT accuracy)": mean([r["ss"] for r in results]),
        "mean_stage2_conf": mean([r["confidence"] for r in results]),
        "mean_repairs": mean([r["n_repairs"] for r in results]),
        "blocked_by_gate": sum(r["blocked"] for r in results),
        "gold_exec_failures": sum(r["gold_failed"] for r in results),
    }
    strata = defaultdict(list)
    for r in results:
        strata["complexity:" + r["complexity"]].append(r)
        for k in r["features"]:
            strata["feature:" + k].append(r)
    rep["stratified"] = {k: {"N": len(v), "ER_%": 100 * mean([x["exec_ok"] for x in v]),
                             "N_informative": sum(x["informative"] for x in v),
                             "EX_%": _pct(x["ex_match"] for x in v if x["informative"]),
                             "SS>=0.80_%": 100 * mean([x["ss"] >= 0.80 for x in v])}
                         for k, v in sorted(strata.items())}
    cf = {}
    for k in CF1_WEIGHTS:
        vals = [r["cf1"][k] for r in results if r["cf1"].get(k) is not None]
        cf[k] = 100 * mean(vals) if vals else None      # None = clause absent in every test query
    rep["component_f1_%"] = cf
    rep["partial_match_score_%"] = sum(CF1_WEIGHTS[k] * v for k, v in cf.items() if v is not None) / \
        (sum(CF1_WEIGHTS[k] for k, v in cf.items() if v is not None) or 1)
    return rep


# ----------------------------------------------------------------------------
# Paper-style report: metric names and table layouts follow the manuscript
# (Tables II, IV, V, VI). Internal keys elsewhere are unchanged.
# ----------------------------------------------------------------------------
CF1_PAPER_NAMES = {"DISTINCT": "DISTINCT", "FROM/JOIN": "FROM / JOIN (Tables)", "AGGREGATES": "Aggregates",
                   "ORDER BY": "ORDER BY", "GROUP BY": "GROUP BY", "HAVING": "HAVING", "WHERE": "WHERE",
                   "SELECT": "SELECT (Columns)"}
FEATURE_PAPER_NAMES = {"DISTINCT": "DISTINCT", "WHERE": "Filter (WHERE)", "ORDER BY": "ORDER BY",
                       "GROUP BY": "GROUP BY", "JOIN": "JOIN", "HAVING": "HAVING"}
NOTES = [
    "Semantic Score (M2): weighted composite of the 8 binary checks (w = .30,.15,.10,.10,.15,.05,.05,.10), "
    "computed against the GOLD SQL. It is a heuristic and is not semantic accuracy.",
    "Execution Accuracy (EX): result agreement across supplied databases, counted only on "
    "'informative' queries (gold executes and returns rows on >= 1 variant); empty-vs-empty is not a match; "
    "ORDER BY gold queries must match row order.",
    "Stage 2 Confidence (M4): c = max(0, 1 - 0.05 R - 0.15 U - 0.02 W) per query; the table reports its mean. "
    "It measures repair effort, not correctness.",
    "Component F1 (M3): per-clause F1 between generated and gold SQL parsed with sqlglot; "
    "a clause absent in both is skipped.",
]


def _pct(xs):
    xs = list(xs)
    return 100.0 * sum(xs) / len(xs) if xs else None


def paper_report(results: list[dict], label: str) -> dict:
    n = len(results)
    inf = [r for r in results if r["informative"]]
    agg = aggregate(results)
    table2 = {
        "SQL Execution Rate (M1)": (sum(r["exec_ok"] for r in results), n),
        "Non-Empty Result Rate": (sum(r["nonempty"] for r in results), n),
        "Semantic Score >= 0.80 (M2)": (sum(r["ss"] >= 0.80 for r in results), n),
        "Perfect Semantic Score 1.00 (M2)": (sum(r["ss"] >= 0.9999 for r in results), n),
        "Execution Accuracy (EX) (M6)": (sum(r["ex_match"] for r in inf), len(inf)),
    }
    scalars = {
        "Average Semantic Score": agg["aux_heuristic_SS_mean (NOT accuracy)"],
        "Average Stage 2 Confidence (M4)": agg["mean_stage2_conf"],
        "Average Repairs per Record": agg["mean_repairs"],
        "Blocked by confidence gate (c < threshold)": agg["blocked_by_gate"],
        "Empty-vs-empty matches (single DB)": sum(r["empty_empty_match"] for r in results),
    }

    def stratum(rs):
        ri = [r for r in rs if r["informative"]]
        return {"N": len(rs), "Exec % (ER)": _pct(r["exec_ok"] for r in rs),
                "Sem>=0.80 %": _pct(r["ss"] >= 0.80 for r in rs),
                "EX %": _pct(r["ex_match"] for r in ri), "N informative": len(ri)}

    table4 = {"Query complexity": {t: stratum([r for r in results if r["complexity"] == t])
                                   for t in ("SIMPLE", "MEDIUM", "COMPLEX")},
              "SQL feature present": {FEATURE_PAPER_NAMES[f]: stratum([r for r in results if f in r["features"]])
                                      for f in FEATURE_PAPER_NAMES}}
    table5 = {CF1_PAPER_NAMES[k]: (agg["component_f1_%"][k], CF1_WEIGHTS[k]) for k in CF1_WEIGHTS}
    table5["Partial Match Score"] = (agg["partial_match_score_%"], None)
    return {"IR source": label, "N": n, "Table II (core pipeline metrics)": table2, "Scalars": scalars,
            "Table IV (ER by complexity and SQL feature)": table4, "Table V (component-level F1)": table5,
            "Notes": NOTES}


def format_paper_report(rep: dict) -> str:
    f = lambda v, d=2: "n/a" if v is None else f"{v:.{d}f}"
    out = ["=" * 78, f"IR SOURCE: {rep['IR source']}", "=" * 78,
           f"TABLE II  NEST CORE PIPELINE METRICS (N = {rep['N']})",
           f"  {'Metric':<68}{'Count':>10}{'%':>8}"]
    for k, (c, d) in rep["Table II (core pipeline metrics)"].items():
        out.append(f"  {k:<68}{f'{c} / {d}':>10}{f(100 * c / d if d else None):>8}")
    for k, v in rep["Scalars"].items():
        out.append(f"  {k:<68}{f(v, 4) if isinstance(v, float) else v:>18}")
    out += ["", "TABLE IV  ER BY COMPLEXITY AND SQL FEATURE",
            f"  {'Stratum':<22}{'N':>5}{'Exec %':>9}{'Sem>=0.80 %':>13}{'EX %':>20}{'N inf.':>8}"]
    for group, rows in rep["Table IV (ER by complexity and SQL feature)"].items():
        out.append(f"  {group}")
        for name, s in rows.items():
            out.append(f"  {name:<22}{s['N']:>5}{f(s['Exec % (ER)'], 1):>9}{f(s['Sem>=0.80 %'], 1):>13}"
                       f"{f(s['EX %'], 1):>20}{s['N informative']:>8}")
    out += ["", f"TABLE V  COMPONENT-LEVEL F1 SCORES (N = {rep['N']})",
            f"  {'SQL Clause':<26}{'F1 %':>9}{'Weight':>9}"]
    for k, (v, w) in rep["Table V (component-level F1)"].items():
        out.append(f"  {k:<26}{f(v):>9}{('' if w is None else f'{w:.2f}'):>9}")
    out += ["", "NOTES"] + [f"  - {n}" for n in rep["Notes"]]
    return "\n".join(out)
