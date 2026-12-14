#!/usr/bin/env python3
"""Stage 1 demo: CMA-ES individual PK estimation + concentration reconstruction."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pkcml.cma_estimation import estimate_population  # noqa: E402
from pkcml.metrics import metrics_from_conc_table, patient_weighted_metrics  # noqa: E402
from pkcml.plotting import plot_concentration_profile  # noqa: E402
from pkcml.simulation import simulate_dense_profile_for_id  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=str,
        default=str(ROOT / "data" / "pk_long.csv"),
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(ROOT / "configs" / "stage1_cma.yaml"),
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(ROOT / "outputs" / "stage1"),
    )
    parser.add_argument("--max-subjects", type=int, default=None, help="Optional subject limit")
    parser.add_argument("--n-jobs", type=int, default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    pk_long = pd.read_csv(args.data)
    # Preserve train-then-test order when a split column exists
    if "split" in pk_long.columns:
        train_ids = list(pd.unique(pk_long.loc[pk_long["split"] == "train", "ID"]))
        test_ids = list(pd.unique(pk_long.loc[pk_long["split"] == "test", "ID"]))
        ids = train_ids + [i for i in test_ids if i not in train_ids]
    else:
        ids = list(pd.unique(pk_long["ID"]))
    if args.max_subjects is not None:
        ids = ids[: max(1, args.max_subjects)]
    pk_long = pk_long[pk_long["ID"].isin(ids)].copy()

    fit_params = list(cfg["fit_params"])
    fixed_params = {k: float(v) for k, v in cfg["fixed_params"].items()}
    initial_guess = [float(cfg["initial_guess"][p]) for p in fit_params]
    n_jobs = args.n_jobs if args.n_jobs is not None else int(cfg.get("n_jobs", 1))

    print(
        f"Stage 1 CMA-ES: n_subjects={len(ids)}, fit={fit_params}, fixed={fixed_params}",
        flush=True,
    )
    params, conc = estimate_population(
        pk_long,
        fit_params=fit_params,
        fixed_params=fixed_params,
        initial_guess=initial_guess,
        sigma=float(cfg.get("sigma", 0.5)),
        cma_options=cfg.get("cma_options"),
        n_jobs=n_jobs,
        seed=cfg.get("seed", 42),
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    params.to_csv(out_dir / "estimated_pk_params.csv", index=False)
    conc.to_csv(out_dir / "reconstructed_concentrations.csv", index=False)

    pooled = metrics_from_conc_table(conc)
    weighted = patient_weighted_metrics(conc)
    summary = {"pooled": pooled, "patient_weighted": weighted, "n_subjects": len(ids)}
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    plot_id = ids[0]
    dense = simulate_dense_profile_for_id(
        params[params["ID"] == plot_id].iloc[0],
        pk_long,
        fixed_params=fixed_params,
        use_pred_prefix=False,
        pk_params=fit_params,
    )
    plot_concentration_profile(
        conc,
        plot_id,
        out_path=out_dir / f"reconstruction_ID{plot_id}.png",
        title=f"Stage 1 reconstruction (ID={plot_id})",
        dense_pred=dense,
    )
    print(json.dumps(summary, indent=2))
    print(f"Wrote outputs to {out_dir}")


if __name__ == "__main__":
    main()
