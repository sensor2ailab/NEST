"""End-to-end NEST pipeline: Stage 1 (SLM) -> Stage 2 (validate/repair) -> Stage 3 (compile)."""
from __future__ import annotations

import time

from .stage1 import extract_json
from .stage2 import Stage2Result, SymbolicEngine
from .stage3 import Compiler, SQLResult, compile_from_stage2
from .stage3 import IR_KEYS


class NEST:
    """IR-based NEST, including internal component ablations."""

    def __init__(self, parser, mode: str = "ir", use_stage2: bool = True,
                 join_inference: bool = True, min_conf: float = 0.60):
        if mode != "ir":
            raise ValueError("NEST requires IR mode")
        self.parser, self.use_stage2, self.min_conf = parser, use_stage2, min_conf
        self.engine = SymbolicEngine(join_inference=join_inference)
        self.compiler = Compiler(auto_join=join_inference)

    def translate(self, question: str) -> dict:
        t0 = time.perf_counter()
        raw = self.parser.generate(question)
        t1 = time.perf_counter()
        out = {"question": question, "raw_output": raw, "ir_hat": None, "ir": None, "sql": None,
               "params": [], "confidence": 0.0, "repairs": [], "unresolved": [], "warnings": [],
               "success": False, "error": None, "blocked": False}
        ir_hat = extract_json(raw)
        out["ir_hat"] = ir_hat
        if self.use_stage2:
            s2 = self.engine.run(question, ir_hat)
        else:                                            # ablation: no validation / repair
            s2 = Stage2Result(ir={k: (ir_hat or {}).get(k) for k in IR_KEYS}, confidence=1.0)
            s2.ir = self._minimal_fill(s2.ir)
        t2 = time.perf_counter()
        res: SQLResult = compile_from_stage2(s2, self.compiler, self.min_conf)
        t3 = time.perf_counter()
        out.update(ir=s2.ir, confidence=s2.confidence, repairs=s2.repairs, unresolved=s2.unresolved,
                   warnings=s2.warnings + res.warnings, sql=res.sql, params=res.params,
                   success=res.success, error=res.error, blocked=bool(res.error and res.error.startswith("blocked")))
        out["latency_ms"] = {"stage1": 1e3 * (t1 - t0), "stage2": 1e3 * (t2 - t1), "stage3": 1e3 * (t3 - t2)}
        return out

    @staticmethod
    def _minimal_fill(ir):
        d = {"intent": "SELECT", "relations": [], "projection": ["*"], "filters": [], "group_by": [],
             "having": [], "order_by": [], "joins": [], "distinct": False, "limit": None}
        return {k: (ir[k] if ir.get(k) is not None else d[k]) for k in IR_KEYS}
