"""Baseline feature extraction and train-only imputation (no leakage)."""
from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

import pandas as pd

# Default continuous / categorical labels used by the demo synthetic covariates.
CATEGORY_COLS = ["SEX"]
CONTINUOUS_COLS = [
    "AGE",
    "WEIGHT",
    "HEIGHT",
    "HGB",
    "ALB",
    "CREAT",
    "ALKP",
    "BILI",
    "LDH",
    "PLAT",
    "WBC",
    "MCPROT",
]


def baseline_feature_table(
    long_df: pd.DataFrame,
    feature_cols: Sequence[str] | None = None,
    time_values: Sequence[float] = (0, 1),
) -> pd.DataFrame:
    """Subject-level baseline = mean of selected features at early TIME points."""
    cols = list(feature_cols) if feature_cols is not None else [
        c for c in CATEGORY_COLS + CONTINUOUS_COLS if c in long_df.columns
    ]
    early = long_df[long_df["TIME"].isin(list(time_values))]
    if early.empty:
        # Fall back to first available row per ID
        early = long_df.sort_values("TIME").groupby("ID", as_index=False).first()
        return early[["ID"] + [c for c in cols if c in early.columns]]
    present = [c for c in cols if c in early.columns]
    return early.groupby("ID")[present].mean().reset_index()


def train_keep_columns(
    baseline: pd.DataFrame,
    train_ids: Iterable,
    max_na_frac: float = 0.7,
) -> List[str]:
    train_ids = set(int(i) for i in train_ids)
    train_base = baseline[baseline["ID"].astype(int).isin(train_ids)]
    feat_cols = [c for c in train_base.columns if c != "ID"]
    na_prop = train_base[feat_cols].isna().mean()
    return [c for c in feat_cols if float(na_prop[c]) <= max_na_frac]


def fit_impute_values(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    category_cols: Sequence[str] = CATEGORY_COLS,
) -> Dict[str, object]:
    fills: Dict[str, object] = {}
    for col in feature_cols:
        if col not in df.columns:
            continue
        if col in category_cols:
            mode = df[col].mode(dropna=True)
            fills[col] = mode.iloc[0] if not mode.empty else 0
        else:
            fills[col] = float(df[col].mean(skipna=True))
    return fills


def apply_impute(df: pd.DataFrame, fills: Dict[str, object]) -> pd.DataFrame:
    out = df.copy()
    for col, val in fills.items():
        if col in out.columns:
            out[col] = out[col].fillna(val)
    return out


def impute_train_apply_test(
    table: pd.DataFrame,
    feature_cols: Sequence[str],
    split_col: str = "split",
    category_cols: Sequence[str] = CATEGORY_COLS,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    train_df = table[table[split_col] == "train"]
    fills = fit_impute_values(train_df, feature_cols, category_cols=category_cols)
    return apply_impute(table, fills), fills
