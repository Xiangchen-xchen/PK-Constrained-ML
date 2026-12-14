#!/usr/bin/env bash
# Full tiny demo: templates → Stage 1 → Stage 2 → ODE simulation
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-python}"


CFG=configs/stage1_demo.yaml
if [[ ! -f "$CFG" ]]; then CFG=configs/stage1_cma.yaml; fi

echo "[1/3] Stage 1 CMA-ES (IDs 101–103)"
"$PY" scripts/run_stage1_estimation.py \
  --data examples/demo/input/pk_long.csv \
  --config "$CFG" \
  --out-dir examples/demo/output/stage1 \
  --max-subjects 3 --n-jobs 1

echo "[2/3] Stage 2 RF + ODE (train 101/102 → test 103)"
"$PY" scripts/run_stage2_train_predict.py \
  --data examples/demo/input/pk_long.csv \
  --split examples/demo/input/split_ids.csv \
  --params examples/demo/output/stage1/estimated_pk_params.csv \
  --out-dir examples/demo/output/stage2

echo "[3/3] ODE simulation from Stage 1 params"
"$PY" scripts/run_concentration_simulation.py \
  --data examples/demo/input/pk_long.csv \
  --params examples/demo/output/stage1/estimated_pk_params.csv \
  --config "$CFG" \
  --out-dir examples/demo/output/simulation \
  --max-subjects 3

mkdir -p outputs/stage1 outputs/stage2 outputs/simulation
cp -a examples/demo/output/stage1/. outputs/stage1/
cp -a examples/demo/output/stage2/. outputs/stage2/
cp -a examples/demo/output/simulation/. outputs/simulation/
rm -f examples/demo/output/stage2/model.joblib outputs/stage2/model.joblib

echo "Done. See examples/demo/README.md and examples/demo/output/"
