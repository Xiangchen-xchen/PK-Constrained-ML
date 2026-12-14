# PK-Constrained-ML

Two-stage hybrid pharmacokinetic modelling with individual ODE-constrained parameter estimation and clinical-feature-based random forest prediction.

Install the requirements with `python -m pip install -r requirements.txt`. Copy the header templates to a local data/ directory and supply your own records. Use consistent units for time, infusion amount and rate, observed concentration and model parameters. Provide baseline features and assign each subject to train or test in split_ids.csv. Review the YAML configurations before fitting.

```sh
python scripts/run_stage1_estimation.py --data data/pk_long.csv
python scripts/run_stage2_train_predict.py --data data/pk_long.csv --split data/split_ids.csv --params outputs/stage1/estimated_pk_params.csv
python scripts/predict_new.py --data data/new.csv --model outputs/stage2/model.joblib
```

For new subjects, supply baseline features, dosing events and requested prediction times. Use a trusted model trained locally. Run `bash examples/quickstart.sh` to reproduce the fictional three-subject example. See `examples/demo/` for its inputs and `outputs/` for reconstruction, prediction and simulation results.
