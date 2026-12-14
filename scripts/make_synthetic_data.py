#!/usr/bin/env python3
"""Generate fully synthetic demo datasets (no clinical records).

The synthetic cohort is simulated from known PK parameters and fictional
covariates. It is intended only to demonstrate runnable workflows and cannot
reproduce manuscript numerical results.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pkcml.cma_estimation import DEFAULT_THETA0  # noqa: E402
from pkcml.pk_model import prepare_infusion_schedule, simulate_patient_profile  # noqa: E402


def _dosing_schedule(rng: np.random.Generator, sid: int) -> pd.DataFrame:
    """Simple IV infusion: day 0, then weekly x4 (synthetic only)."""
    weight = float(rng.uniform(55, 95))
    dose_mg = 16.0 * weight  # fictional flat mg/kg-like dose
    rate = dose_mg / 2.0  # 2-hour infusion
    times = [0.01, 7.01, 14.01, 21.01, 28.01]
    rows = [
        {"ID": sid, "TIME": t, "AMT": dose_mg, "RATE": rate, "WEIGHT": weight}
        for t in times
    ]
    return pd.DataFrame(rows)


def _obs_times() -> np.ndarray:
    # Pre-dose / near-trough style synthetic sampling times
    return np.array([0.193, 1.0, 7.0, 14.0, 21.0, 28.0, 29.0, 35.0, 42.0], dtype=float)


def _draw_true_params(rng: np.random.Generator, fixed: dict) -> dict:
    # Lognormal draws around research defaults (synthetic)
    base = DEFAULT_THETA0.copy()
    base.update(fixed)
    scales = {
        "CL": 0.35,
        "V1": 0.25,
        "V2": 0.30,
        "KDES": 0.40,
        "Q": 0.30,
    }
    out = dict(fixed)
    for p, s in scales.items():
        out[p] = float(np.exp(rng.normal(np.log(base[p]), s)))
    out["VM0"] = float(fixed["VM0"])
    out["KM"] = float(fixed["KM"])
    return out


def _synthetic_covariates(rng: np.random.Generator, true_pk: dict, weight: float) -> dict:
    age = float(rng.integers(45, 80))
    sex = int(rng.integers(0, 2))
    height = float(rng.normal(168, 8))
    # Weak associations for demo ML learnability (fictional)
    hgb = float(np.clip(rng.normal(120 - 15 * true_pk["CL"] / 0.172, 12), 80, 160))
    alb = float(np.clip(rng.normal(38 - 2 * true_pk["CL"] / 0.172, 4), 25, 50))
    creat = float(np.clip(rng.lognormal(np.log(0.9), 0.25), 0.4, 2.5))
    mcprot = float(np.clip(rng.lognormal(np.log(5.0), 0.7), 0.1, 40))
    return {
        "AGE": age,
        "SEX": sex,
        "WEIGHT": weight,
        "HEIGHT": height,
        "HGB": hgb,
        "ALB": alb,
        "CREAT": creat,
        "ALKP": float(rng.uniform(40, 150)),
        "BILI": float(np.clip(rng.lognormal(np.log(0.6), 0.4), 0.2, 3.0)),
        "LDH": float(rng.uniform(120, 400)),
        "PLAT": float(rng.uniform(100, 350)),
        "WBC": float(rng.uniform(3.0, 12.0)),
        "MCPROT": mcprot,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-train", type=int, default=2)
    parser.add_argument("--n-test", type=int, default=1)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(ROOT / "data" / "synthetic"),
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(ROOT / "configs" / "stage1_cma.yaml"),
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    fixed = {k: float(v) for k, v in cfg["fixed_params"].items()}

    rng = np.random.default_rng(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_total = args.n_train + args.n_test
    long_rows = []
    true_param_rows = []
    baseline_rows = []

    for i in range(n_total):
        sid = 1000 + i
        split = "train" if i < args.n_train else "test"
        dose = _dosing_schedule(rng, sid)
        weight = float(dose["WEIGHT"].iloc[0])
        true_pk = _draw_true_params(rng, fixed)
        cov = _synthetic_covariates(rng, true_pk, weight)

        infusion = prepare_infusion_schedule(dose)
        times = _obs_times()
        # denser grid for smoother synthetic truth then sample obs times
        grid = np.unique(np.concatenate([times, np.linspace(0.0, 42.0, 85)]))
        pred = simulate_patient_profile(true_pk, infusion, grid)
        # additive + proportional noise on observation times
        obs = pred[pred["TIME"].isin(times)].copy()
        noise = rng.normal(0.0, 0.08, size=len(obs))
        dv = obs["C_pred"].to_numpy(dtype=float) * (1.0 + noise)
        dv = np.clip(dv + rng.normal(0.0, 5.0, size=len(dv)), 0.0, None)
        obs["DV"] = dv

        # Long table: dosing rows + observation rows
        for _, r in dose.iterrows():
            row = {
                "ID": sid,
                "TIME": float(r["TIME"]),
                "AMT": float(r["AMT"]),
                "RATE": float(r["RATE"]),
                "DV": np.nan,
                "split": split,
                **cov,
            }
            long_rows.append(row)
        for _, r in obs.iterrows():
            row = {
                "ID": sid,
                "TIME": float(r["TIME"]),
                "AMT": np.nan,
                "RATE": np.nan,
                "DV": float(r["DV"]),
                "split": split,
                **cov,
            }
            long_rows.append(row)

        baseline_rows.append({"ID": sid, "split": split, **cov})

    long_df = pd.DataFrame(long_rows).sort_values(["ID", "TIME"])
    baseline = pd.DataFrame(baseline_rows)
    split = baseline[["ID", "split"]].copy()

    # Public demo data: concentrations + covariates + split only.
    # Ground-truth PK parameters used internally for simulation are NOT written.
    long_df.to_csv(out_dir / "pk_long.csv", index=False)
    baseline.to_csv(out_dir / "baseline_covariates.csv", index=False)
    split.to_csv(out_dir / "split_ids.csv", index=False)
    # Remove legacy file if present from earlier drafts
    legacy = out_dir / "true_pk_params.csv"
    if legacy.exists():
        legacy.unlink()

    readme = out_dir / "README.md"
    readme.write_text(
        "\n".join(
            [
                "# Synthetic example data",
                "",
                "These files are **independently simulated** for software demonstration only.",
                "They do **not** contain clinical trial records, de-identified patient data,",
                "or values derived from restricted datasets.",
                "",
                "Do **not** interpret metrics on these files as reproduction of manuscript results.",
                "",
                "Provided files (concentration + patient features only):",
                "- `pk_long.csv`: long-format dosing + concentration observations + covariates",
                "- `baseline_covariates.csv`: subject-level covariates",
                "- `split_ids.csv`: train/test split",
                "",
                "Individual PK parameter labels are **not** shipped. Obtain them by running",
                "Stage 1 (`scripts/run_stage1_estimation.py`) on `pk_long.csv`, then use the",
                "estimated parameters as Stage 2 training labels.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"Wrote synthetic data to {out_dir} (n={n_total}: train={args.n_train}, test={args.n_test})")
    print("Note: true PK parameters are not exported; only concentrations and features are saved.")


if __name__ == "__main__":
    main()
