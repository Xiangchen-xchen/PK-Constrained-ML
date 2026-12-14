"""Tests for pooled and patient-weighted metrics."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pkcml.metrics import patient_weighted_metrics, pooled_concentration_metrics


def test_perfect_prediction_r2_one():
    y = np.array([10.0, 20.0, 30.0, 40.0])
    m = pooled_concentration_metrics(y, y)
    assert abs(m["rmse"] - 0.0) < 1e-12
    assert abs(m["R2"] - 1.0) < 1e-12


def test_patient_weighted_formula():
    conc = pd.DataFrame(
        {
            "ID": [1, 1, 2, 2],
            "DV": [10.0, 20.0, 30.0, 50.0],
            "C_pred": [11.0, 19.0, 28.0, 52.0],
        }
    )
    m = patient_weighted_metrics(conc)
    # Manual
    ybar_w = np.mean([np.mean([10, 20]), np.mean([30, 50])])
    sse = np.array(
        [
            np.mean([(10 - 11) ** 2, (20 - 19) ** 2]),
            np.mean([(30 - 28) ** 2, (50 - 52) ** 2]),
        ]
    )
    sst = np.array(
        [
            np.mean([(10 - ybar_w) ** 2, (20 - ybar_w) ** 2]),
            np.mean([(30 - ybar_w) ** 2, (50 - ybar_w) ** 2]),
        ]
    )
    expect_r2 = 1 - sse.sum() / sst.sum()
    expect_rmse = np.sqrt(sse.mean())
    assert abs(m["w_R2"] - expect_r2) < 1e-10
    assert abs(m["w_RMSE"] - expect_rmse) < 1e-10
