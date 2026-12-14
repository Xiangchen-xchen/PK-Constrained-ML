"""Unit tests for the ODE PK model on synthetic infusion schedules."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pkcml.cma_estimation import DEFAULT_THETA0
from pkcml.pk_model import prepare_infusion_schedule, simulate_patient_profile


def test_simulate_positive_concentrations():
    dose = pd.DataFrame(
        [
            {"ID": 1, "TIME": 0.01, "AMT": 1000.0, "RATE": 500.0},
            {"ID": 1, "TIME": 7.01, "AMT": 1000.0, "RATE": 500.0},
        ]
    )
    infusion = prepare_infusion_schedule(dose)
    times = np.array([0.5, 1.0, 6.0, 7.0, 8.0, 14.0])
    params = dict(DEFAULT_THETA0)
    pred = simulate_patient_profile(params, infusion, times)
    assert len(pred) >= 1
    assert (pred["C_pred"] >= 0).all()
    assert pred["C_pred"].max() > 0


def test_mm_term_uses_km_times_v1():
    # Source-level check that the implemented RHS uses KM*V1
    import inspect
    from pkcml.pk_model import PKModel

    src = inspect.getsource(PKModel.pk_rhs)
    assert "km * v1" in src.replace(" ", "").lower() or "KM*V1" in src or "km * v1" in src.lower()
