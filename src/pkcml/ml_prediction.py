"""Stage 2: multi-output ML prediction of individual PK parameters."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import RobustScaler, StandardScaler

# Predicted free parameters in the km_vm setting (CLEA == CL in the ODE).
DEFAULT_PK_PARAMS = ["CLEA", "V1", "V2", "KDES", "Q"]
DEFAULT_FIXED = ["KM", "VM0"]


class YScaler:
    """log(CLEA) + RobustScaler; remaining PK parameters with StandardScaler."""

    def __init__(self, pk_params: Sequence[str] = DEFAULT_PK_PARAMS, cl_name: str = "CLEA"):
        self.pk_params = list(pk_params)
        self.cl_name = cl_name
        self.scaler_cl = RobustScaler()
        self.scaler_other = StandardScaler()

    def fit_transform(self, y_df: pd.DataFrame) -> pd.DataFrame:
        y_scaled = pd.DataFrame(index=y_df.index)
        cl_log = np.log(y_df[self.cl_name].to_numpy(dtype=float).reshape(-1, 1))
        y_scaled[self.cl_name] = self.scaler_cl.fit_transform(cl_log).ravel()
        other = [p for p in self.pk_params if p != self.cl_name]
        if other:
            y_scaled[other] = self.scaler_other.fit_transform(y_df[other].to_numpy(dtype=float))
        return y_scaled[self.pk_params]

    def transform(self, y_df: pd.DataFrame) -> pd.DataFrame:
        y_scaled = pd.DataFrame(index=y_df.index)
        cl_log = np.log(y_df[self.cl_name].to_numpy(dtype=float).reshape(-1, 1))
        y_scaled[self.cl_name] = self.scaler_cl.transform(cl_log).ravel()
        other = [p for p in self.pk_params if p != self.cl_name]
        if other:
            y_scaled[other] = self.scaler_other.transform(y_df[other].to_numpy(dtype=float))
        return y_scaled[self.pk_params]

    def inverse_transform(self, y_scaled_df: pd.DataFrame) -> pd.DataFrame:
        y_inv = pd.DataFrame(index=y_scaled_df.index)
        cl_log = self.scaler_cl.inverse_transform(
            y_scaled_df[self.cl_name].to_numpy(dtype=float).reshape(-1, 1)
        )
        y_inv[self.cl_name] = np.exp(cl_log).ravel()
        other = [p for p in self.pk_params if p != self.cl_name]
        if other:
            y_inv[other] = self.scaler_other.inverse_transform(
                y_scaled_df[other].to_numpy(dtype=float)
            )
        return y_inv[self.pk_params]


def train_random_forest(
    x_train: np.ndarray,
    y_train_scaled: np.ndarray,
    rf_params: Optional[dict] = None,
    random_state: int = 42,
) -> RandomForestRegressor:
    """Fit multi-output Random Forest on scaled PK targets."""
    params = {
        "n_estimators": 200,
        "max_depth": None,
        "min_samples_leaf": 1,
        "n_jobs": -1,
        "random_state": random_state,
    }
    if rf_params:
        params.update(rf_params)
    model = RandomForestRegressor(**params)
    model.fit(x_train, y_train_scaled)
    return model


def predict_pk_parameters(
    model: RandomForestRegressor,
    x: np.ndarray,
    y_scaler: YScaler,
    ids: Sequence,
    pk_params: Sequence[str] = DEFAULT_PK_PARAMS,
) -> pd.DataFrame:
    y_scaled = model.predict(x)
    y_scaled_df = pd.DataFrame(y_scaled, columns=list(pk_params))
    y_inv = y_scaler.inverse_transform(y_scaled_df)
    # Numerical floor for ODE stability
    for col in y_inv.columns:
        y_inv[col] = np.clip(y_inv[col].to_numpy(dtype=float), 1e-6, None)
    out = y_inv.copy()
    out.insert(0, "ID", list(ids))
    rename = {p: f"Pred_{p}" for p in pk_params}
    return out.rename(columns=rename)


def pred_table_to_ode_params(
    pred_row: pd.Series,
    fixed_params: Dict[str, float],
    pk_params: Sequence[str] = DEFAULT_PK_PARAMS,
) -> Dict[str, float]:
    """Map Pred_* columns to ODE parameter dict (CLEA -> CL)."""
    params = {k: float(v) for k, v in fixed_params.items()}
    for p in pk_params:
        key = f"Pred_{p}"
        val = float(pred_row[key])
        params["CL" if p == "CLEA" else p] = val
    return params
