#!/usr/bin/env python3
"""Simulate concentration–time profiles from a PK parameter table + dosing records."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pkcml.metrics import metrics_from_conc_table, patient_weighted_metrics  # noqa: E402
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
        help="PK parameter table (Stage 1 estimates or Stage 2 Pred_* table)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(ROOT / "configs" / "stage1_cma.yaml"),
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(ROOT / "outputs" / "simulation"),
    )
    parser.add_argument("--max-subjects", type=int, default=6)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    fixed = {k: float(v) for k, v in cfg.get("fixed_params", {}).items()}

    pk_long = pd.read_csv(args.data)
    params = pd.read_csv(args.params)
    ids = list(pd.unique(params["ID"]))[: args.max_subjects]
    params = params[params["ID"].isin(ids)].copy()
    pk_long = pk_long[pk_long["ID"].isin(ids)].copy()

    conc = simulate_from_param_table(params, pk_long, fixed_params=fixed, use_pred_prefix=False)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    conc.to_csv(out_dir / "simulated_concentrations.csv", index=False)

    summary = {
        "pooled": metrics_from_conc_table(conc),
        "patient_weighted": patient_weighted_metrics(conc),
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    dense = simulate_dense_profile_for_id(
        params.iloc[0],
        pk_long,
        fixed_params=fixed,
        use_pred_prefix=any(c.startswith("Pred_") for c in params.columns),
    )
    plot_concentration_profile(
        conc,
        ids[0],
        out_path=out_dir / f"simulation_ID{ids[0]}.png",
        title=f"ODE simulation (ID={ids[0]})",
        dense_pred=dense,
    )
    print(json.dumps(summary, indent=2))
    print(f"Wrote outputs to {out_dir}")


if __name__ == "__main__":
    main()
