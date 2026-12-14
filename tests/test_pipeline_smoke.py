"""End-to-end smoke tests on freshly generated tiny synthetic data."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


@pytest.fixture(scope="module")
def synth_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("synth")
    cmd = [
        PYTHON,
        str(ROOT / "scripts" / "make_synthetic_data.py"),
        "--n-train",
        "8",
        "--n-test",
        "4",
        "--seed",
        "7",
        "--out-dir",
        str(out),
    ]
    subprocess.check_call(cmd)
    assert (out / "pk_long.csv").exists()
    assert not (out / "true_pk_params.csv").exists()
    return out


@pytest.fixture(scope="module")
def stage1_params(synth_dir, tmp_path_factory):
    """Fast Stage 1 estimates used as labels for Stage 2 / simulation smoke tests."""
    out = tmp_path_factory.mktemp("stage1")
    cfg_path = ROOT / "configs" / "stage1_cma.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        conf = yaml.safe_load(f)
    conf["cma_options"]["maxiter"] = 12
    conf["cma_options"]["popsize"] = 8
    fast_cfg = out / "stage1_fast.yaml"
    with open(fast_cfg, "w", encoding="utf-8") as f:
        yaml.safe_dump(conf, f)

    # Estimate all synthetic subjects (12) with reduced CMA budget
    n = pd.read_csv(synth_dir / "split_ids.csv")["ID"].nunique()
    cmd = [
        PYTHON,
        str(ROOT / "scripts" / "run_stage1_estimation.py"),
        "--data",
        str(synth_dir / "pk_long.csv"),
        "--config",
        str(fast_cfg),
        "--out-dir",
        str(out),
        "--max-subjects",
        str(n),
        "--n-jobs",
        "1",
    ]
    subprocess.check_call(cmd)
    path = out / "estimated_pk_params.csv"
    assert path.exists()
    return path


def test_simulation_smoke(synth_dir, stage1_params, tmp_path):
    out = tmp_path / "sim"
    cmd = [
        PYTHON,
        str(ROOT / "scripts" / "run_concentration_simulation.py"),
        "--data",
        str(synth_dir / "pk_long.csv"),
        "--params",
        str(stage1_params),
        "--out-dir",
        str(out),
        "--max-subjects",
        "3",
    ]
    subprocess.check_call(cmd)
    conc = pd.read_csv(out / "simulated_concentrations.csv")
    assert "C_pred" in conc.columns
    assert conc["C_pred"].notna().any()


def test_stage2_smoke(synth_dir, stage1_params, tmp_path):
    out = tmp_path / "stage2"
    cmd = [
        PYTHON,
        str(ROOT / "scripts" / "run_stage2_train_predict.py"),
        "--data",
        str(synth_dir / "pk_long.csv"),
        "--params",
        str(stage1_params),
        "--split",
        str(synth_dir / "split_ids.csv"),
        "--out-dir",
        str(out),
    ]
    subprocess.check_call(cmd)
    assert (out / "pred_pk_params_test.csv").exists()
    assert (out / "predicted_concentrations_test.csv").exists()
    assert (out / "metrics_test.json").exists()


def test_stage1_smoke(synth_dir, tmp_path):
    """CMA-ES on a very small synthetic subset."""
    out = tmp_path / "stage1"
    cfg = ROOT / "configs" / "stage1_cma.yaml"
    with open(cfg, "r", encoding="utf-8") as f:
        conf = yaml.safe_load(f)
    conf["cma_options"]["maxiter"] = 15
    conf["cma_options"]["popsize"] = 10
    fast_cfg = tmp_path / "stage1_fast.yaml"
    with open(fast_cfg, "w", encoding="utf-8") as f:
        yaml.safe_dump(conf, f)

    cmd = [
        PYTHON,
        str(ROOT / "scripts" / "run_stage1_estimation.py"),
        "--data",
        str(synth_dir / "pk_long.csv"),
        "--config",
        str(fast_cfg),
        "--out-dir",
        str(out),
        "--max-subjects",
        "2",
        "--n-jobs",
        "1",
    ]
    subprocess.check_call(cmd)
    params = pd.read_csv(out / "estimated_pk_params.csv")
    assert len(params) == 2
    assert (out / "reconstructed_concentrations.csv").exists()
