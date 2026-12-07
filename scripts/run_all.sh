#!/usr/bin/env bash
set -euo pipefail

echo "=== Phase 2 Audit: On-Chip Extraction & Compression ==="
python3 scripts/03_validate_extraction.py

echo ""
echo "=== Phase 3 Evaluation: Force Regression (RF & MLP) ==="
python3 scripts/04_train_eval_force.py

if [[ -f "results/ou_et_al/detection_bw.csv" && -f "results/ou_et_al/detection_rgb.csv" ]]; then
  echo ""
  echo "=== Host-Side Tracking Evaluation (Ou et al.) ==="
  python3 scripts/05_track_host.py results/ou_et_al/detection_bw.csv --nominal 48 --out-json results/tracking_bw.json
  python3 scripts/05_track_host.py results/ou_et_al/detection_rgb.csv --nominal 48 --rescale-640 --out-json results/tracking_rgb.json
fi

echo ""
echo "=== Supplementary Analysis & Vector Figures ==="
python3 scripts/06_analysis_and_figures.py
