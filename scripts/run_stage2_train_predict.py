#!/usr/bin/env python3
"""Stage 2 demo: train multi-output RF on covariates → predict PK → ODE concentrations."""
from __future__ import annotations

import joblib
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pkcml.features import (  # noqa: E402
    baseline_feature_table,
    impute_train_apply_test,
)
from pkcml.metrics import metrics_from_conc_table, patient_weighted_metrics  # noqa: E402
from pkcml.ml_prediction import (  # noqa: E402
    YScaler,
    predict_pk_parameters,
    train_random_forest,
)
from pkcml.plotting import plot_concentration_profile  # noqa: E402
from pkcml.simulation import (  # noqa: E402
    simulate_dense_profile_for_id,
    simulate_from_param_table,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=str,
        default=str(ROOT / "data" / "pk_long.csv"),
    )
    parser.add_argument(
        "--params",
        type=str,
        default=str(ROOT / "outputs" / "stage1" / "estimated_pk_params.csv"),
        help="Individual PK labels from Stage 1 CMA-ES (estimated_pk_params.csv)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(ROOT / "configs" / "stage2_ml.yaml"),
    )
    parser.add_argument(
        "--split",
        type=str,
        default=str(ROOT / "data" / "split_ids.csv"),
        help="Train/test split file (ID, split); used if --params has no split column",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(ROOT / "outputs" / "stage2"),
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    pk_long = pd.read_csv(args.data)
    labels = pd.read_csv(args.params)
    if "CLEA" not in labels.columns and "CL" in labels.columns:
        labels = labels.rename(columns={"CL": "CLEA"})
    if "split" not in labels.columns:
        split = pd.read_csv(args.split)
        labels = labels.merge(split[["ID", "split"]], on="ID", how="inner")

    feature_names = list(cfg["features"])
    pk_params = list(cfg["pk_params"])
    fixed_params = {k: float(v) for k, v in cfg["fixed_params"].items()}

    baseline = baseline_feature_table(pk_long, feature_cols=feature_names)
    table = labels.merge(baseline, on="ID", how="inner")
    if "split" not in table.columns:
        raise ValueError("Need a train/test split column (in --params or --split)")

    table, _fills = impute_train_apply_test(table, feature_names)
    train = table[table["split"] == "train"].reset_index(drop=True)
    test = table[table["split"] == "test"].reset_index(drop=True)

    x_scaler = StandardScaler()
    x_train = x_scaler.fit_transform(train[feature_names].to_numpy(dtype=float))
    x_test = x_scaler.transform(test[feature_names].to_numpy(dtype=float))

    y_scaler = YScaler(pk_params=pk_params, cl_name="CLEA")
    y_train = y_scaler.fit_transform(train[pk_params])
    model = train_random_forest(
        x_train,
        y_train.to_numpy(dtype=float),
        rf_params=cfg.get("rf_params"),
        random_state=int(cfg.get("random_state", 42)),
    )

    pred_train = predict_pk_parameters(model, x_train, y_scaler, train["ID"], pk_params)
    pred_test = predict_pk_parameters(model, x_test, y_scaler, test["ID"], pk_params)

    conc_test = simulate_from_param_table(
        pred_test,
        pk_long,
        fixed_params=fixed_params,
        use_pred_prefix=True,
        pk_params=pk_params,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = dict(model=model, x_scaler=x_scaler, y_scaler=y_scaler, fills=_fills,
                  features=feature_names, pk_params=pk_params, fixed_params=fixed_params)
    joblib.dump(bundle, out_dir / "model.joblib")
    pred_train.to_csv(out_dir / "pred_pk_params_train.csv", index=False)
    pred_test.to_csv(out_dir / "pred_pk_params_test.csv", index=False)
    conc_test.to_csv(out_dir / "predicted_concentrations_test.csv", index=False)

    pooled = metrics_from_conc_table(conc_test)
    weighted = patient_weighted_metrics(conc_test)
    summary = {
        "note": "Metrics on the supplied test split.",
        "pooled": pooled,
        "patient_weighted": weighted,
        "n_train": int(len(train)),
        "n_test": int(len(test)),
    }
    with open(out_dir / "metrics_test.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    plot_id = int(test["ID"].iloc[0])
    # Metrics use sparse obs times; the figure uses a dense ODE grid so
    # within-cycle rise/fall after each infusion is visible.
    dense = simulate_dense_profile_for_id(
        pred_test[pred_test["ID"] == plot_id].iloc[0],
        pk_long,
        fixed_params=fixed_params,
        use_pred_prefix=True,
        pk_params=pk_params,
    )
    plot_concentration_profile(
        conc_test,
        plot_id,
        out_path=out_dir / f"prediction_ID{plot_id}.png",
        title=f"Stage 2 prediction (ID={plot_id})",
        dense_pred=dense,
    )
    print(json.dumps(summary, indent=2))
    print(f"Wrote outputs to {out_dir}")


if __name__ == "__main__":
    main()
