#!/usr/bin/env python
"""NEST command line.

  python run.py prepare --data data/iot_sql.json --out data/processed
  python run.py train   --processed data/processed --out ckpt/nest-ir
  python run.py eval    --processed data/processed --backend hf --model ckpt/nest-ir
  python run.py ask     --backend hf --model ckpt/nest-ir "Which notices in WEIRD_LOG appear at least 6 times?"
"""
import argparse
import json
import sys
from pathlib import Path

from nest import db, metrics, schema as S, stage0
from nest.stage3 import inline_params
from nest.pipeline import NEST


def make_parser(a, records=None):
    p = _make_parser(a, records)
    if getattr(a, "cache_stage1", None):
        from nest.stage1 import CachedParser
        p = CachedParser(p, a.cache_stage1)
    return p


def _make_parser(a, records=None):
    if a.backend == "mock":
        from nest.stage1 import MockParser
        return MockParser(records or [], noise=a.mock_noise)
    if a.backend == "gguf":
        from nest.stage1 import LlamaCppParser
        return LlamaCppParser(a.model)
    from nest.stage1 import HFParser
    return HFParser(a.model, load_4bit=not a.no_4bit)


def cmd_prepare(a):
    recs = stage0.build_records(stage0.load_pairs(a.data))
    train, test = stage0.schema_split(recs, a.test_frac, a.seed)
    stage0.save_jsonl(train, f"{a.out}/train.jsonl")
    stage0.save_jsonl(test, f"{a.out}/test.jsonl")
    bad = [r for r in recs if not r["supported"]]
    print(f"{len(recs)} pairs | train {len(train)} | test {len(test)} | "
          f"IR-unsupported {len(bad)} (excluded from training, kept in test)")
    for r in bad[:5]:
        print("  unsupported:", r["why_unsupported"], "|", r["sql"][:80])


def cmd_train(a):
    from nest.stage1 import train
    recs = stage0.load_jsonl(f"{a.processed}/train.jsonl")
    train(recs, a.out, base_model=a.base, target=a.target, epochs=a.epochs, lr=a.lr,
          batch_size=a.batch_size, grad_accum=a.grad_accum, with_schema=not a.no_schema, seed=a.seed)


def cmd_merge(a):
    from nest.stage1 import merge_adapter
    merge_adapter(a.adapter, a.out)


def _run_one(label, parser, test, conns, a, mode="ir"):
    """One labelled evaluation pass. Execution accuracy is judged on a test-suite of DB variants."""
    nest = NEST(parser, mode=mode, use_stage2=not a.no_stage2, join_inference=not a.no_join_inference,
                min_conf=a.min_conf)
    results = []
    for i, r in enumerate(test):
        out = nest.translate(r["question"])
        gold_sql = r["gold_sql_canon"]
        try:
            gold_feat = metrics.sql_features(gold_sql)
        except Exception:
            continue
        pred_sql = inline_params(out["sql"], out["params"]) if out["sql"] and out["params"] else out["sql"]
        try:
            pred_feat = metrics.sql_features(pred_sql) if pred_sql else None
        except Exception:
            pred_feat = None
        ordered = bool(gold_feat["ORDER BY"])
        per_db = []
        for c in conns:
            g_rows, g_nc, g_err = db.execute(c, gold_sql)
            p_rows, p_nc, p_err = db.execute(c, out["sql"], out["params"]) if out["sql"] else (None, 0, "no SQL")
            per_db.append((g_rows, g_nc, g_err, p_rows, p_nc, p_err))
        ok = all(x[5] is None for x in per_db)
        gold_ok = all(x[2] is None for x in per_db)
        informative = gold_ok and any(x[0] for x in per_db)          # gold non-empty on >=1 variant
        eq = [x[2] is None and x[5] is None and metrics.rows_equal(x[3], x[0], ordered) for x in per_db]
        first = per_db[0]
        ss, checks = metrics.semantic_score(r["question"], pred_feat, gold_feat, ok, bool(first[3]), first[4], first[1])
        feats = [k for k, v in [("DISTINCT", gold_feat["DISTINCT"]), ("WHERE", gold_feat["WHERE"]),
                                ("ORDER BY", gold_feat["ORDER BY"]), ("GROUP BY", gold_feat["GROUP BY"]),
                                ("JOIN", gold_feat["has_join"]), ("HAVING", gold_feat["HAVING"])] if v]
        results.append({"id": r["id"], "question": r["question"], "gold_sql": gold_sql, "pred_sql": pred_sql,
                        "exec_ok": ok, "exec_error": next((x[5] for x in per_db if x[5]), None),
                        "informative": informative,
                        "empty_empty_match": bool(eq[0] and not first[0] and not first[3]),
                        "ex_match": bool(informative and all(eq)),
                        "nonempty": bool(first[3]), "ss": ss, "ss_checks": checks,
                        "confidence": out["confidence"], "n_repairs": len(out["repairs"]),
                        "blocked": out["blocked"], "gold_failed": not gold_ok,
                        "complexity": metrics.complexity(gold_feat), "features": feats,
                        "cf1": metrics.clause_f1(pred_feat, gold_feat), "repairs": out["repairs"],
                        "unresolved": out["unresolved"], "latency_ms": out["latency_ms"]})
    rep = metrics.aggregate(results)
    inf = [x for x in results if x["informative"]]
    mean = lambda xs: sum(xs) / len(xs) if xs else 0.0
    rep["N_informative (gold non-empty, executes)"] = len(inf)
    rep["empty_vs_empty_matches"] = sum(x["empty_empty_match"] for x in results)
    rep["ex_matches_with_SELECT_F1<0.5"] = sum(1 for x in inf if x["ex_match"] and (x["cf1"].get("SELECT") or 1) < 0.5)
    lat = [x["latency_ms"] for x in results]
    rep["mean_latency_ms"] = {k: mean([l[k] for l in lat]) for k in lat[0]} if lat else {}
    rep["_label"] = label
    return rep, results


def cmd_eval(a):
    train = stage0.load_jsonl(f"{a.processed}/train.jsonl")
    test = stage0.load_jsonl(f"{a.processed}/test.jsonl")
    if a.db_path:                                        # real data: user-supplied SQLite file(s), canonical names
        import sqlite3
        conns, db_desc = [sqlite3.connect(p) for p in a.db_path], f"real DBs: {a.db_path}"
    else:
        pools = db.mine_literals([r["gold_sql_canon"] for r in train]) if a.seed_from == "train" else {}
        conns, db_desc = db.build_suite(pools), f"synthetic suite x4, literals seeded from {a.seed_from.upper()} only"
    print(f"# held-out test queries: {len(test)} (train {len(train)}, never seen by Stage 1) | gate c>={a.min_conf} | {db_desc}")
    runs = []
    from nest.stage1 import MockParser
    if a.oracle_only:
        runs.append(_run_one("UPPER BOUND ONLY (no Stage 1): gold IR derived from gold SQL -> Stage 2 -> Stage 3",
                             MockParser(test, noise=0.0), test, conns, a))
    else:
        if a.backend == "mock":
            label = "SMOKE TEST: gold IR + synthetic corruption (NOT a result)"
        else:
            label = f"END-TO-END: Stage 1 model output ({a.model}) -> Stage 2 -> Stage 3"
        runs.append(_run_one(label, make_parser(a, train + test), test, conns, a, a.mode))
        if a.backend != "mock" and a.mode == "ir":
            runs.append(_run_one("UPPER BOUND: gold IR (derived from gold SQL) -> Stage 2 -> Stage 3, no Stage 1",
                                 MockParser(test, noise=0.0), test, conns, a))
    report = {}
    for rep, res in runs:
        pr = metrics.paper_report(res, rep["_label"])
        print("\n" + metrics.format_paper_report(pr))
        report[rep["_label"]] = {"paper_metrics": pr, "summary": rep, "per_query": res}
    if a.report:
        Path(a.report).write_text(json.dumps(report, indent=2, default=str))
        print("report ->", a.report)


def cmd_ask(a):
    nest = NEST(make_parser(a), mode=a.mode)
    out = nest.translate(a.question)
    for k in ("ir_hat", "ir", "sql", "params", "confidence", "repairs", "unresolved", "warnings", "error"):
        print(f"{k:>11}: {out[k]}")


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)

    s = sp.add_parser("prepare"); s.add_argument("--data", required=True); s.add_argument("--out", default="data/processed")
    s.add_argument("--test-frac", type=float, default=0.2); s.add_argument("--seed", type=int, default=42); s.set_defaults(f=cmd_prepare)

    s = sp.add_parser("train"); s.add_argument("--processed", default="data/processed"); s.add_argument("--out", required=True)
    s.add_argument("--base", default="Qwen/Qwen2.5-1.5B-Instruct"); s.add_argument("--target", choices=["ir"], default="ir")
    s.add_argument("--epochs", type=int, default=3); s.add_argument("--lr", type=float, default=2e-4)
    s.add_argument("--batch-size", type=int, default=2); s.add_argument("--grad-accum", type=int, default=8)
    s.add_argument("--no-schema", action="store_true"); s.add_argument("--seed", type=int, default=42); s.set_defaults(f=cmd_train)

    s = sp.add_parser("merge"); s.add_argument("--adapter", required=True); s.add_argument("--out", required=True); s.set_defaults(f=cmd_merge)

    for name, fn in (("eval", cmd_eval), ("ask", cmd_ask)):
        s = sp.add_parser(name)
        s.add_argument("--backend", choices=["hf", "gguf", "mock"], default="hf")
        s.add_argument("--model", help="adapter dir, merged dir, or .gguf file")
        s.add_argument("--mode", choices=["ir"], default="ir")
        s.add_argument("--no-4bit", action="store_true"); s.add_argument("--cache-stage1", help="JSON file: reuse Stage-1 outputs across evals"); s.add_argument("--mock-noise", type=float, default=0.5)
        if name == "eval":
            s.add_argument("--processed", default="data/processed"); s.add_argument("--report")
            s.add_argument("--no-stage2", action="store_true"); s.add_argument("--no-join-inference", action="store_true")
            s.add_argument("--seed", type=int, default=7)
            s.add_argument("--min-conf", type=float, default=0.60); s.add_argument("--oracle-only", action="store_true")
            s.add_argument("--seed-from", choices=["train", "none"], default="train")
            s.add_argument("--db-path", nargs="+", help="real SQLite DB(s) with canonical table/column names")
        else:
            s.add_argument("question")
        s.set_defaults(f=fn)
    a = p.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
