"""
batch_runner.py
───────────────
Processes all 599 records from the IoT23 dataset through the full
Stage 2 → Stage 3 pipeline and writes one JSONL line per record.

Each output line contains:
  record_id     : int          1-based index
  nl_query      : str          original NL question
  clean_ir      : dict         fully validated IR from Stage 2
  sql           : str          compiled SQL from Stage 3
  params        : list         bound parameter values
  confidence    : float        Stage 2 confidence score
  is_valid      : bool         Stage 2 validity gate
  repairs_made  : int          number of repairs applied
  sql_success   : bool         Stage 3 compiled successfully
  warnings      : list[str]    non-fatal issues
  error         : str | None   reason if sql_success is False

Usage:
  python batch_runner.py
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from stage2.dataset_adapter import adapt
from stage2.pipeline        import run as stage2_run
from stage3.compiler        import compile_from_stage2

INPUT_PATH  = Path("/mnt/user-data/uploads/S-FIR_GOLD_ICDCS_FINAL_2.jsonl")
OUTPUT_PATH = Path("/mnt/user-data/outputs/stage2_stage3_results_599.jsonl")


def process_record(record: dict, idx: int) -> dict:
    """Run one record through the full pipeline and return result dict."""
    try:
        adapted  = adapt(record)
        s2       = stage2_run(adapted.nl_query, adapted.canonical_ir)
        s3       = compile_from_stage2(s2, min_confidence=0.50)

        return {
            "record_id":   idx,
            "nl_query":    adapted.nl_query,
            "clean_ir":    s2.clean_ir,
            "sql":         s3.sql,
            "params":      s3.params,
            "confidence":  s2.confidence,
            "is_valid":    s2.is_valid,
            "repairs_made": len(s2.repair_log),
            "sql_success": s3.success,
            "warnings":    [w["message"] for w in s2.warnings] + s3.warnings,
            "error":       s3.error,
        }

    except Exception as e:
        return {
            "record_id":   idx,
            "nl_query":    record.get("input", ""),
            "clean_ir":    {},
            "sql":         "",
            "params":      [],
            "confidence":  0.0,
            "is_valid":    False,
            "repairs_made": 0,
            "sql_success": False,
            "warnings":    [],
            "error":       f"PIPELINE_ERROR: {type(e).__name__}: {e}",
        }


def run_batch():
    total = 0
    valid = 0
    sql_ok = 0
    conf_sum = 0.0
    repairs_total = 0
    errors = []

    t0 = time.time()

    with open(INPUT_PATH,  "r", encoding="utf-8") as fin, \
         open(OUTPUT_PATH, "w", encoding="utf-8") as fout:

        for idx, line in enumerate(fin, 1):
            line = line.strip()
            if not line:
                continue

            record = json.loads(line)
            result = process_record(record, idx)

            fout.write(json.dumps(result, ensure_ascii=False) + "\n")

            # Stats
            total        += 1
            conf_sum     += result["confidence"]
            repairs_total += result["repairs_made"]
            if result["is_valid"]:
                valid += 1
            if result["sql_success"]:
                sql_ok += 1
            if result["error"]:
                errors.append((idx, result["error"]))

            # Progress every 100 records
            if idx % 100 == 0:
                elapsed = time.time() - t0
                print(f"  [{idx:>3}/599]  "
                      f"valid={valid}  sql_ok={sql_ok}  "
                      f"avg_conf={conf_sum/idx:.3f}  "
                      f"elapsed={elapsed:.1f}s")

    elapsed = time.time() - t0

    print(f"\n{'═'*55}")
    print(f"  BATCH COMPLETE — {total} records in {elapsed:.1f}s")
    print(f"{'═'*55}")
    print(f"  Stage 2 valid          : {valid}/{total}  ({100*valid/total:.1f}%)")
    print(f"  Stage 3 SQL compiled   : {sql_ok}/{total}  ({100*sql_ok/total:.1f}%)")
    print(f"  Avg confidence         : {conf_sum/total:.3f}")
    print(f"  Total repairs applied  : {repairs_total}")
    print(f"  Errors                 : {len(errors)}")
    if errors:
        print(f"\n  Error records:")
        for rec_id, err in errors[:10]:
            print(f"    [{rec_id:>3}] {err[:80]}")
    print(f"\n  Output → {OUTPUT_PATH}")


if __name__ == "__main__":
    print(f"Processing {INPUT_PATH.name} → {OUTPUT_PATH.name}\n")
    run_batch()
