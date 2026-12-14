"""Stage 1: CMA-ES individual PK parameter estimation."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import cma
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import mean_squared_error

from .pk_model import PKModel, build_infusion_function, prepare_infusion_schedule

ALL_PARAMS = ["CL", "V1", "V2", "VM0", "KM", "KDES", "Q"]

# Default initial guess used in the research pipeline (7-parameter vector).
DEFAULT_THETA0 = {
    "CL": 0.172,
    "V1": 3.3,
    "V2": 2.16,
    "VM0": 58.6,
    "KM": 0.93,
    "KDES": 0.024,
    "Q": 1.675,
}

DEFAULT_CMA_OPTIONS = {
    "maxiter": 100,
    "tolfun": 1e-5,
    "popsize": 20,
    "verbose": -9,
}


def build_bounds(initial_guess: Sequence[float]) -> List[List[float]]:
    lower = [float(v) * 0.05 for v in initial_guess]
    upper = [float(v) * 20.0 for v in initial_guess]
    return [lower, upper]


def assemble_params(
    fit_params: Sequence[str],
    fit_values: Sequence[float],
    fixed_params: Dict[str, float],
) -> Dict[str, float]:
    params = {k: float(v) for k, v in fixed_params.items()}
    for name, value in zip(fit_params, fit_values):
        params[name] = float(value)
    return params


def estimate_patient(
    subject_id,
    pk_long: pd.DataFrame,
    infusion_schedule: pd.DataFrame,
    fit_params: Sequence[str],
    fixed_params: Dict[str, float],
    initial_guess: Sequence[float],
    sigma: float = 0.5,
    cma_options: Optional[dict] = None,
    seed: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Fit one subject; return (param_row, concentration reconstruction table)."""
    id_data = pk_long[pk_long["ID"] == subject_id]
    id_true_c = id_data[["TIME", "DV"]]
    time_points = id_data["TIME"].to_numpy(dtype=float)
    patient_infusion = infusion_schedule[infusion_schedule["ID"] == subject_id]
    infusion_func = build_infusion_function(patient_infusion)

    t_start = float(np.min(time_points))
    t_end = float(np.max(time_points))
    t_span = (t_start, t_end + 0.01)
    y0 = np.array([0.0, 0.0])
    bounds = build_bounds(initial_guess)
    options = {**DEFAULT_CMA_OPTIONS, **(cma_options or {}), "bounds": bounds}
    if seed is not None:
        options["seed"] = int(seed)

    def objective(pk_params_id):
        params = assemble_params(fit_params, pk_params_id, fixed_params)
        simulator = PKModel(
            infusion_func=infusion_func,
            infusion_df=patient_infusion,
            pk_params=params,
            time_points=time_points,
        )
        df_pred, _, _ = simulator.simulate_conc(t_span, y0)
        filtered = df_pred[df_pred["TIME"].isin(time_points)].drop_duplicates()
        merged = pd.merge(filtered, id_true_c, on="TIME", how="inner").dropna()
        if merged.empty:
            return 1e12
        return float(mean_squared_error(merged["DV"], merged["C_pred"]))

    result = cma.fmin(objective, list(initial_guess), sigma, options=options)
    best_fit_values = result[0]
    param_dict = assemble_params(fit_params, best_fit_values, fixed_params)
    param_df = pd.DataFrame([{**param_dict, "ID": subject_id}])

    simulator = PKModel(
        infusion_func=infusion_func,
        infusion_df=patient_infusion,
        pk_params=param_dict,
        time_points=time_points,
    )
    best_pred, _, _ = simulator.simulate_conc(t_span, y0)
    conc = pd.merge(best_pred, id_true_c, on="TIME", how="outer")
    conc["ID"] = subject_id
    return param_df, conc


def estimate_population(
    pk_long: pd.DataFrame,
    fit_params: Sequence[str],
    fixed_params: Dict[str, float],
    initial_guess: Optional[Sequence[float]] = None,
    sigma: float = 0.5,
    cma_options: Optional[dict] = None,
    n_jobs: int = 1,
    seed: Optional[int] = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run CMA-ES for all subjects in ``pk_long``."""
    infusion_schedule = prepare_infusion_schedule(pk_long)
    if initial_guess is None:
        initial_guess = [float(DEFAULT_THETA0[p]) for p in fit_params]

    ids = list(pd.unique(pk_long["ID"]))

    def _one(i, sid):
        local_seed = None if seed is None else int(seed) + int(i)
        return estimate_patient(
            sid,
            pk_long,
            infusion_schedule,
            fit_params,
            fixed_params,
            initial_guess,
            sigma=sigma,
            cma_options=cma_options,
            seed=local_seed,
        )

    if n_jobs == 1:
        results = [_one(i, sid) for i, sid in enumerate(ids)]
    else:
        results = Parallel(n_jobs=n_jobs)(
            delayed(_one)(i, sid) for i, sid in enumerate(ids)
        )

    params = pd.concat([r[0] for r in results], ignore_index=True)
    conc = pd.concat([r[1] for r in results], ignore_index=True)
    return params, conc
