#!/usr/bin/env bash
set -e
echo "=== Phase 2 Audit: On-Chip Extraction & Compression ==="
python3 scripts/03_validate_extraction.py
echo ""
echo "=== Phase 3 Evaluation: Force Regression (RF & MLP) ==="
python3 scripts/04_train_eval_force.py
echo "All verification scripts completed successfully."
