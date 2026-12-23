# NEST: Neuro-symbolic natural language to SQL

NEST uses offline SQL-to-IR canonicalization (Stage 0), neural IR generation (Stage 1), symbolic validation and repair (Stage 2), and deterministic parameterized SQL compilation (Stage 3).

## Installation

Use Python 3.10 or newer and install `pip install -r requirements.txt`. QLoRA training requires a compatible CUDA environment. For GGUF inference, install `llama-cpp-python` separately.

## Dataset and training

The bundled IoT-SQL dataset contains 599 pairs. The schema-stratified split uses seed 42 and contains 479 training and 120 test records. The bundled IR supports 598 records (478 training and 120 test). Unsupported training targets are skipped, as are targets exceeding the sequence length.

```bash
python run.py prepare --data data/final_cleaned_dataset.jsonl --out data/processed --seed 42
python run.py train --processed data/processed --out ckpt/nest-ir --target ir --seed 42
```

Stage 1 uses Qwen/Qwen2.5-1.5B-Instruct, QLoRA with 4-bit NF4, rank 16, alpha 32, dropout 0.05, three epochs, learning rate 2e-4, batch size 2, gradient accumulation 8, and completion-only loss. Maximum training length is 1792 tokens; generation allows 768 new tokens.

## Real database preparation and evaluation

### Original data source

The real-data experiment uses the original IoT-SQL MySQL database dump (`iot_database.sql.gz`), containing building sensor measurements and IoT network traffic records. The 599 NL–SQL pairs bundled in `data/final_cleaned_dataset.jsonl` are query examples, not the underlying database. Obtain the original database dump from the IoT-SQL dataset provider. The dump and the exact conversion utility used in the experiment are not included in this repository.

### Database construction

The experimental database was prepared offline in two steps:

1. Decompress the original MySQL dump and import its table definitions and records into a raw SQLite database (`iot_original_raw.sqlite`), adapting MySQL-specific SQL syntax and data types to SQLite. The experiment used a Python-based conversion, without requiring a running MySQL server.
2. Convert the raw SQLite database into `iot_original_canonical.sqlite` using the canonical table and column definitions in `nest/schema.py`. Map source tables and fields to the NEST schema, normalize timestamp representations and empty-string values where required, and preserve original records. Fields unavailable in the source are represented as NULL rather than populated with fabricated observations. Derive the room-level `BUILDING_AVG_TEMP` table from the original temperature measurements.

No synthetic observations were added to make particular evaluation queries return results. The canonical database contains the original records plus the derived room-level aggregate table. Database preparation is separate from Stage 0 query canonicalization and does not change the NEST architecture.

The following row counts were recorded during the original conversion experiment:

| Canonical table | Original records |
| --- | ---: |
| BUILDING_CO2 | 6,574,008 |
| BUILDING_HUMIDITY | 6,571,465 |
| BUILDING_LUMINOSITY | 6,571,463 |
| MOTION_LOG | 3,593,953 |
| BUILDING_TEMPERATURE | 6,571,505 |
| CONN_LOG | 1,000,000 |
| DNS_LOG | 45,631 |
| FILES_LOG | 873 |
| HTTP_LOG | 3,885 |
| NTP_LOG | 64,982 |
| WEIRD_LOG | 971,805 |
| **Total original records** | **31,969,570** |

The derived `BUILDING_AVG_TEMP` table contains 51 room-level aggregate records, excluded from the original-record total. The original experiment checked source-to-canonical row counts and SQLite database integrity. MySQL-to-SQLite conversion can introduce dialect and NULL-handling differences; the evaluation uses the canonical SQLite representation consistently for generated and reference SQL.

### Validate the prepared database

After obtaining or constructing the canonical SQLite file, run the following from the repository root:

```bash
DB_PATH=/path/to/iot_original_canonical.sqlite
python build_real_db.py --out "$DB_PATH" --check data/processed/test.jsonl
```

This check reports table row counts and how many reference queries execute successfully and return non-empty results. It does not construct the database when invoked with only `--out` and `--check`. The existing `build_real_db.py` also supports an alternative import from Zeek logs and building CSV files; it is not the MySQL dump converter used in the reported experiment. The construction steps above document the experimental procedure, not a complete executable replacement for the original conversion utility.

### Run NEST on the real database

Use the same 479/120 training–test split and the trained IR checkpoint. Supply the canonical database explicitly:

```bash
python run.py eval --processed data/processed --backend hf --model ckpt/nest-ir --mode ir --db-path "$DB_PATH" --min-conf 0.60 --seed 42 --report report_nest.json
```

When `--db-path` is supplied, `run.py` opens the existing SQLite database and bypasses synthetic database construction. For each held-out query, Stage 1 generates the IR from the natural language input, Stage 2 validates and repairs it, and Stage 3 compiles parameterized SQL. The generated SQL and canonical reference SQL are executed against the same real database. Execution accuracy (EX) is calculated over successfully executed, non-empty reference results, with row ordering preserved when the reference SQL contains ORDER BY. The evaluator reports the informative denominator and per-query results.

The full training and evaluation workflow, including internal ablations, is:

```bash
bash run_all.sh "$DB_PATH"
```

Without `--db-path`, the individual evaluation CLI uses synthetic databases; those runs are not real-data experiments.

### Separate gold-IR evaluation

```bash
python run.py eval --processed data/processed --backend mock --mock-noise 0 --oracle-only --db-path "$DB_PATH" --min-conf 0.60 --seed 42 --report report_oracle.json
```

This evaluates the symbolic stages with reference IR and is reported separately from learned end-to-end evaluation. A mock smoke test is not a learned end-to-end result.

## Internal ablations

Add `--no-stage2` or `--no-join-inference` to the real-data evaluation command. Use the same trained IR checkpoint and database. `--cache-stage1` can reuse predictions; use a separate cache per checkpoint. Cached predictions do not measure neural inference latency. Stage 2-disabled confidence is an internal placeholder, not a measured confidence; report N/A for that configuration. No dedicated Stage 0 ablation is provided.

## Metrics

The evaluator reports execution rate, non-empty result rate, heuristic Semantic Score, component F1, weighted partial match, Stage 2 confidence, repair counts, complexity and feature strata, and execution accuracy (EX). EX is computed only over queries whose reference SQL executes successfully and returns rows on at least one supplied database; all supplied database comparisons must match. Empty-versus-empty matches are excluded from EX. Reference ORDER BY requires ordered comparison. The Semantic Score is not a guarantee of semantic correctness. Stage 2 confidence is max(0, 1 - 0.05R - 0.15U - 0.02W), with a default gate of 0.60.

Reports contain per-query records and aggregate metrics. Use actual reports for numerical claims. The evaluator can skip records when reference feature extraction fails; verify the reported count against the test split. COUNT canonicalization assumes non-null counted columns. SQL execution has a timeout; database contents and runtime can affect results.

## Edge inference

```bash
python run.py merge --adapter ckpt/nest-ir --out ckpt/merged
# With llama.cpp installed, convert the merged model and quantize it:
# python convert_hf_to_gguf.py ckpt/merged --outfile nest.gguf
# llama-quantize nest.gguf nest-q4_k_m.gguf Q4_K_M
python run.py eval --backend gguf --model nest-q4_k_m.gguf --db-path /path/to/canonical.sqlite --report report_edge.json
```

Use an IR-trained checkpoint for all inference. The archive does not include trained weights or deployment measurements.

## CPU smoke test

```bash
python run.py prepare --data data/sample_iot_sql.json --out data/smoke --test-frac 0.3
python run.py eval --processed data/smoke --backend mock
```

This uses a separate output directory to preserve the bundled split.
