"""Two-compartment PK ODE with time-varying Michaelis–Menten elimination.

Faithful to the research implementation (BDF integration; KM*V1 in the MM term).
"""
from __future__ import annotations

from typing import Callable, Dict, Tuple, Union

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d


def prepare_infusion_schedule(df: pd.DataFrame) -> pd.DataFrame:
    """Build infusion rows with DURATION = round(AMT/RATE, 2)."""
    need = ["ID", "TIME", "AMT", "RATE"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"Infusion data missing columns: {missing}")
    sched = df[need].dropna(subset=["AMT"]).copy()
    sched["DURATION"] = np.round(sched["AMT"] / sched["RATE"], 2)
    sched.loc[sched["AMT"] == 0, "DURATION"] = 0.0
    return sched


def build_infusion_function(infusion_df: pd.DataFrame) -> Callable:
    """Piecewise-constant infusion rate R(t) from AMT/RATE/DURATION records."""
    time_points = []
    rate_points = []
    for _, row in infusion_df.iterrows():
        start_time = float(row["TIME"])
        rate = float(row["RATE"])
        duration = float(row["DURATION"])
        end_time = start_time + duration
        if duration > 0:
            time_points.extend([start_time, end_time])
            rate_points.extend([rate, rate])
            time_points.append(end_time)
            rate_points.append(0.0)

    time_arr = np.asarray(time_points, dtype=float)
    rate_arr = np.asarray(rate_points, dtype=float)
    if len(time_arr) == 0:
        return lambda t: 0.0
    sorted_idx = np.lexsort((-rate_arr, time_arr))
    time_points = time_arr[sorted_idx]
    rate_points = rate_arr[sorted_idx]
    return interp1d(
        time_points,
        rate_points,
        kind="previous",
        fill_value=0.0,
        bounds_error=False,
    )


class PKModel:
    """Central–peripheral amounts (A1, A2); observation C = A1/V1."""

    def __init__(
        self,
        infusion_func: Callable[[Union[float, np.ndarray]], float],
        infusion_df: pd.DataFrame,
        pk_params: Dict[str, float],
        time_points: np.ndarray,
    ):
        self.infusions = infusion_func
        self.infusion_df = infusion_df
        self.pk_params = {k: float(v) for k, v in pk_params.items()}
        self.output_times = np.asarray(time_points, dtype=float)

    def pk_rhs(self, t: float, y: np.ndarray) -> np.ndarray:
        a1, a2 = y
        infusion_rate = float(self.infusions(t))
        cl = self.pk_params["CL"]
        v1 = self.pk_params["V1"]
        v2 = self.pk_params["V2"]
        vm0 = self.pk_params["VM0"]
        km = self.pk_params["KM"]
        kdes = self.pk_params["KDES"]
        q = self.pk_params["Q"]

        vm = vm0 * np.exp(-kdes * t)
        k10 = cl / v1
        k12 = q / v1
        k21 = q / v2
        da1dt = (
            infusion_rate
            - k10 * a1
            - (vm * a1 / (km * v1 + a1))
            - k12 * a1
            + k21 * a2
        )
        da2dt = k12 * a1 - k21 * a2
        return np.array([da1dt, da2dt], dtype=float)

    def simulate_conc(
        self, t_span: Tuple[float, float], y0: np.ndarray | None = None
    ) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        y0 = np.array([0.0, 0.0]) if y0 is None else np.asarray(y0, dtype=float)
        event_times = []
        for _, infusion in self.infusion_df.iterrows():
            event_times.extend(
                [
                    float(infusion["TIME"]),
                    round(float(infusion["TIME"]) + float(infusion["DURATION"]), 2),
                ]
            )
        all_event_times = sorted(set(event_times) | set(self.output_times.tolist()))
        t_all, y_all = [], []
        t_start = 0.0
        for t_event in all_event_times:
            if t_event <= t_start:
                continue
            sol = solve_ivp(
                fun=self.pk_rhs,
                t_span=(t_start, t_event),
                y0=y0,
                method="BDF",
                dense_output=True,
            )
            t_all.append(sol.t)
            y_all.append(sol.y)
            t_start = t_event
            y0 = sol.y[:, -1].flatten()

        if not t_all:
            empty = pd.DataFrame({"TIME": [], "C_pred": []})
            return empty, np.array([]), np.empty((2, 0))

        t_out = np.concatenate(t_all)
        y_out = np.concatenate(y_all, axis=1)
        c1 = y_out[0] / self.pk_params["V1"]
        df_pred = pd.DataFrame({"TIME": t_out, "C_pred": c1})
        return df_pred, t_out, y_out


def simulate_patient_profile(
    pk_params: Dict[str, float],
    infusion_df: pd.DataFrame,
    output_times: np.ndarray,
) -> pd.DataFrame:
    """Simulate concentration at requested times for one subject."""
    infusion_func = build_infusion_function(infusion_df)
    times = np.asarray(output_times, dtype=float)
    model = PKModel(infusion_func, infusion_df, pk_params, times)
    t_span = (float(times.min()), float(times.max()) + 0.01)
    df_pred, _, _ = model.simulate_conc(t_span, y0=np.array([0.0, 0.0]))
    # Match observation times (unique)
    uniq = np.unique(times)
    matched = (
        df_pred[df_pred["TIME"].isin(uniq)]
        .drop_duplicates(subset=["TIME"])
        .sort_values("TIME")
        .reset_index(drop=True)
    )
    return matched
