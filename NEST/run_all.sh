#!/usr/bin/env bash
# Full NEST run on IoT-SQL: Stage 0 split -> Stage 1 QLoRA -> Stage 2 -> Stage 3 -> evaluation.
# Needs a CUDA GPU (a single T4 is enough, as in the paper). pip install -r requirements.txt first.
set -euo pipefail
cd "$(dirname "$0")"
DB_PATH="${1:?Usage: bash run_all.sh /path/to/canonical.sqlite}"
[[ -f "$DB_PATH" ]] || { echo "Database not found: $DB_PATH" >&2; exit 1; }
python run.py prepare --data data/final_cleaned_dataset.jsonl --out data/processed        # 479 train / 120 test
python run.py train   --processed data/processed --out ckpt/nest-ir --target ir            # Stage 1, 3 epochs
# End-to-end on the 120 held-out queries (+ labelled gold-IR upper bound):
python run.py eval --processed data/processed --backend hf --model ckpt/nest-ir --db-path "$DB_PATH" --seed 42 --report report_nest.json
# Ablations
python run.py eval --processed data/processed --backend hf --model ckpt/nest-ir --no-stage2 --db-path "$DB_PATH" --seed 42 --report report_no_stage2.json
python run.py eval --processed data/processed --backend hf --model ckpt/nest-ir --no-join-inference --db-path "$DB_PATH" --seed 42 --report report_no_join.json
