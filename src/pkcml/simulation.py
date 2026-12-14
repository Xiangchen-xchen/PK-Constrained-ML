"""ODE-based concentration simulation from individual PK parameters."""
from __future__ import annotations

from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd

from .ml_prediction import DEFAULT_PK_PARAMS, pred_table_to_ode_params
from .pk_model import prepare_infusion_schedule, simulate_patient_profile


def simulate_from_param_table(
    param_table: pd.DataFrame,
    pk_long: pd.DataFrame,
    fixed_params: Optional[Dict[str, float]] = None,
    id_col: str = "ID",
    use_pred_prefix: bool = False,
    pk_params: Iterable[str] = DEFAULT_PK_PARAMS,
) -> pd.DataFrame:
    """Simulate concentration–time profiles for all IDs in ``param_table``.

    Parameters
    ----------
    param_table
        One row per subject. Either native PK columns (CL/CLEA, V1, ...) or
        ``Pred_*`` columns when ``use_pred_prefix=True``.
    pk_long
        Long-format dosing + observation table (ID, TIME, AMT, RATE, DV).
    fixed_params
        Parameters held fixed (e.g. KM, VM0).
    """
    fixed_params = fixed_params or {}
    infusion_schedule = prepare_infusion_schedule(pk_long)
    rows = []
    for _, prow in param_table.iterrows():
        sid = prow[id_col]
        if use_pred_prefix:
            pk = pred_table_to_ode_params(prow, fixed_params, pk_params=list(pk_params))
        else:
            pk = {k: float(v) for k, v in fixed_params.items()}
            for name in ["CL", "V1", "V2", "VM0", "KM", "KDES", "Q"]:
                if name in prow.index and pd.notna(prow[name]):
                    pk[name] = float(prow[name])
            if "CLEA" in prow.index and pd.notna(prow["CLEA"]):
                pk["CL"] = float(prow["CLEA"])
            for name in ["KM", "VM0"]:
                if name in fixed_params:
                    pk[name] = float(fixed_params[name])

        id_data = pk_long[pk_long["ID"] == sid]
        times = id_data["TIME"].to_numpy(dtype=float)
        patient_infusion = infusion_schedule[infusion_schedule["ID"] == sid]
        pred = simulate_patient_profile(pk, patient_infusion, times)
        obs = id_data[["TIME", "DV"]].drop_duplicates(subset=["TIME"])
        merged = pd.merge(pred, obs, on="TIME", how="outer")
        merged["ID"] = sid
        rows.append(merged)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def simulate_dense_profile_for_id(
    param_row: pd.Series,
    pk_long: pd.DataFrame,
    fixed_params: Optional[Dict[str, float]] = None,
    use_pred_prefix: bool = False,
    pk_params: Iterable[str] = DEFAULT_PK_PARAMS,
    n_per_day: int = 24,
) -> pd.DataFrame:
    """ODE concentration on a dense time grid (for plots; not for metrics)."""
    fixed_params = fixed_params or {}
    sid = param_row["ID"]
    if use_pred_prefix:
        pk = pred_table_to_ode_params(param_row, fixed_params, pk_params=list(pk_params))
    else:
        pk = {k: float(v) for k, v in fixed_params.items()}
        for name in ["CL", "V1", "V2", "VM0", "KM", "KDES", "Q"]:
            if name in param_row.index and pd.notna(param_row[name]):
                pk[name] = float(param_row[name])
        if "CLEA" in param_row.index and pd.notna(param_row["CLEA"]):
            pk["CL"] = float(param_row["CLEA"])

    id_data = pk_long[pk_long["ID"] == sid]
    infusion = prepare_infusion_schedule(id_data)
    t_obs = id_data["TIME"].to_numpy(dtype=float)
    t_max = float(np.nanmax(t_obs)) if len(t_obs) else 1.0
    grid = np.unique(
        np.concatenate(
            [
                np.linspace(0.0, t_max, max(int(t_max * n_per_day), 50)),
                t_obs[np.isfinite(t_obs)],
                infusion["TIME"].to_numpy(dtype=float)
                if len(infusion)
                else np.array([]),
            ]
        )
    )
    return simulate_patient_profile(pk, infusion, grid)
