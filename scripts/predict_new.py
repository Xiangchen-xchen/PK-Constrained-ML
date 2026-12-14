"""Predict concentrations for new subjects using a locally trained model."""
import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pkcml.features import apply_impute, baseline_feature_table
from pkcml.ml_prediction import predict_pk_parameters
from pkcml.simulation import simulate_from_param_table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", required=True, help="Trusted local Stage 2 bundle")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "new")
    args = parser.parse_args()
    bundle = joblib.load(args.model)
    events = pd.read_csv(args.data)
    features = bundle["features"]
    required = {"ID", "TIME", "AMT", "RATE", *features}
    missing = required.difference(events.columns)
    if missing:
        parser.error(f"Missing columns: {sorted(missing)}")
    if events.empty or events[["ID", "TIME"]].isna().any().any():
        parser.error("Supply nonempty events with ID and TIME on every row.")
    baseline = baseline_feature_table(events, features)
    if set(events["ID"]) != set(baseline["ID"]):
        parser.error("Include baseline features at TIME 0 for every patient.")
    baseline = apply_impute(baseline, bundle["fills"])
    x = bundle["x_scaler"].transform(baseline[features].to_numpy(dtype=float))
    params = predict_pk_parameters(bundle["model"], x, bundle["y_scaler"],
                                   baseline["ID"], bundle["pk_params"])
    if "DV" not in events:
        events["DV"] = float("nan")
    profiles = simulate_from_param_table(params, events, bundle["fixed_params"],
                                         use_pred_prefix=True, pk_params=bundle["pk_params"])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    params.to_csv(args.out_dir / "predicted_pk.csv", index=False)
    profiles.to_csv(args.out_dir / "concentrations.csv", index=False)


if __name__ == "__main__":
    main()
