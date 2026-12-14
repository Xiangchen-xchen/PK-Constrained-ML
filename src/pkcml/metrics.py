"""Concentration prediction metrics (pooled and patient-weighted)."""
from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd


def pooled_concentration_metrics(y_pred: np.ndarray, y_obs: np.ndarray) -> Dict[str, float]:
    y_pred = np.asarray(y_pred, dtype=float)
    y_obs = np.asarray(y_obs, dtype=float)
    pe = np.divide(
        y_pred - y_obs,
        y_obs,
        out=np.full_like(y_obs, np.nan, dtype=float),
        where=y_obs != 0,
    )
    ape = np.abs(pe)
    mse = float(np.mean((y_pred - y_obs) ** 2))
    rmse = float(np.sqrt(mse))
    mape = float(np.nanmean(ape) * 100)
    mdape = float(np.nanmedian(ape) * 100)
    mpe = float(np.nanmean(pe) * 100)
    valid = ape[~np.isnan(ape)]
    f20 = float(np.count_nonzero(valid <= 0.2) / max(valid.size, 1) * 100)
    f30 = float(np.count_nonzero(valid <= 0.3) / max(valid.size, 1) * 100)
    f50 = float(np.count_nonzero(valid <= 0.5) / max(valid.size, 1) * 100)
    sst = float(np.sum((y_obs - y_obs.mean()) ** 2))
    r2 = float(1.0 - np.sum((y_pred - y_obs) ** 2) / sst) if sst > 0 else float("nan")
    return {
        "rmse": rmse,
        "mape": mape,
        "mdape": mdape,
        "mpe": mpe,
        "mse": mse,
        "FA20": f20,
        "FA30": f30,
        "FA50": f50,
        "R2": r2,
        "n_records": int(len(y_obs)),
    }


def metrics_from_conc_table(conc: pd.DataFrame) -> Dict[str, float]:
    """Pooled metrics from a table with columns DV and C_pred."""
    df = conc.dropna(subset=["DV", "C_pred"]).copy()
    df = df[~((df["DV"] == 0) & (df["C_pred"] == 0))]
    return pooled_concentration_metrics(df["C_pred"].to_numpy(), df["DV"].to_numpy())


def patient_weighted_metrics(conc: pd.DataFrame) -> Dict[str, float]:
    """Patient-equal / subject-weighted RMSE and R² (Methods / Table S6 definition).

    SSE_i = mean_j (y_ij - yhat_ij)^2
    SST_i = mean_j (y_ij - ybar_w)^2
    ybar_w = mean_i (mean_j y_ij)   # observed patient means
    w-RMSE = sqrt(mean_i SSE_i)
    w-R2   = 1 - sum_i SSE_i / sum_i SST_i
    """
    df = conc.dropna(subset=["DV", "C_pred", "ID"]).copy()
    df = df[~((df["DV"] == 0) & (df["C_pred"] == 0))]
    ys: List[np.ndarray] = []
    ps: List[np.ndarray] = []
    mdapes, f20s, f30s, f50s = [], [], [], []
    for _, sub in df.groupby("ID"):
        y = sub["DV"].to_numpy(dtype=float)
        p = sub["C_pred"].to_numpy(dtype=float)
        ys.append(y)
        ps.append(p)
        with np.errstate(divide="ignore", invalid="ignore"):
            ape = np.abs(np.divide(p - y, y, out=np.full_like(y, np.nan), where=y != 0))
        mdapes.append(float(np.nanmedian(ape) * 100))
        f20s.append(float(np.nanmean(ape <= 0.2) * 100))
        f30s.append(float(np.nanmean(ape <= 0.3) * 100))
        f50s.append(float(np.nanmean(ape <= 0.5) * 100))

    if not ys:
        return {
            "n_patients": 0,
            "n_records": 0,
            "w_RMSE": float("nan"),
            "w_R2": float("nan"),
            "MDAPE": float("nan"),
            "FA20": float("nan"),
            "FA30": float("nan"),
            "FA50": float("nan"),
        }

    ybar_w = float(np.mean([np.mean(y) for y in ys]))
    sse = np.array([np.mean((y - p) ** 2) for y, p in zip(ys, ps)], dtype=float)
    sst = np.array([np.mean((y - ybar_w) ** 2) for y in ys], dtype=float)
    denom = float(sst.sum())
    w_r2 = float(1.0 - sse.sum() / denom) if denom > 0 else float("nan")
    return {
        "n_patients": int(len(ys)),
        "n_records": int(sum(len(y) for y in ys)),
        "w_RMSE": float(np.sqrt(sse.mean())),
        "w_R2": w_r2,
        "MDAPE": float(np.mean(mdapes)),
        "FA20": float(np.mean(f20s)),
        "FA30": float(np.mean(f30s)),
        "FA50": float(np.mean(f50s)),
    }
