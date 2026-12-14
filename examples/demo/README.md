# End-to-end demo (3 fictional subjects)

IDs **101, 102** = train; **103** = test. Numbers are format illustration only — not manuscript results.

## Layout

```
examples/demo/
  input/
    pk_long.csv      # dosing + DV + patient features
    split_ids.csv    # train/test labels
  output/
    stage1/          # CMA-ES PK params + reconstruction
    stage2/          # RF Pred_* params + ODE concentrations (test)
    simulation/      # ODE from Stage 1 params
```

## Units

`TIME` day · `AMT` mg · `RATE` mg/day · `DV`/`C_pred` µg/mL · `CL`/`Q` L/day · `V1`/`V2` L

## Reproduce

```bash
# from repository root
python scripts/run_stage1_estimation.py \
  --data examples/demo/input/pk_long.csv \
  --config configs/stage1_demo.yaml \
  --out-dir examples/demo/output/stage1 \
  --max-subjects 3 --n-jobs 1

python scripts/run_stage2_train_predict.py \
  --data examples/demo/input/pk_long.csv \
  --split examples/demo/input/split_ids.csv \
  --params examples/demo/output/stage1/estimated_pk_params.csv \
  --out-dir examples/demo/output/stage2

python scripts/run_concentration_simulation.py \
  --data examples/demo/input/pk_long.csv \
  --params examples/demo/output/stage1/estimated_pk_params.csv \
  --out-dir examples/demo/output/simulation
```

Or: `bash examples/quickstart.sh`

## What each step needs / writes

| Step | Input | Output |
|------|--------|--------|
| Stage 1 | `pk_long.csv` (AMT/RATE + DV + features) | `estimated_pk_params.csv`, `reconstructed_concentrations.csv`, plot |
| Stage 2 | same long table + `split_ids.csv` + Stage 1 params | `pred_pk_params_{train,test}.csv`, `predicted_concentrations_test.csv`, plot |
| Simulation | long table + PK param table | `simulated_concentrations.csv`, plot |

Patient features are columns on `pk_long.csv` (see `configs/stage2_ml.yaml`). With real data: replace `input/*.csv`, keep the column layout, rerun the three commands (use `configs/stage1_cma.yaml` for full CMA budget).
