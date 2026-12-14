"""Simple concentration–time profile plots."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_concentration_profile(
    conc: pd.DataFrame,
    subject_id,
    out_path: Optional[str | Path] = None,
    title: Optional[str] = None,
    dense_pred: Optional[pd.DataFrame] = None,
    time_unit: str = "day",
    conc_unit: str = "µg/mL",
) -> Path | None:
    """Plot observed DV and predicted concentration for one subject.

    ``conc`` usually holds sparse observation-time predictions (used for metrics).
    Pass ``dense_pred`` (TIME, C_pred) to show the within-cycle rise/fall that is
    invisible when only trough times are connected.
    """
    sub = conc[conc["ID"] == subject_id].sort_values("TIME")
    fig, ax = plt.subplots(figsize=(7, 4))
    if "DV" in sub.columns:
        obs = sub.dropna(subset=["DV"])
        ax.scatter(obs["TIME"], obs["DV"], s=28, label="Observed", zorder=3)
    if dense_pred is not None and not dense_pred.empty:
        d = dense_pred.sort_values("TIME")
        ax.plot(d["TIME"], d["C_pred"], color="C1", label="Predicted (ODE)", lw=1.6)
    elif "C_pred" in sub.columns:
        pred = sub.dropna(subset=["C_pred"])
        ax.plot(
            pred["TIME"],
            pred["C_pred"],
            color="C1",
            label="Predicted (obs. times only)",
            lw=1.8,
            marker="o",
            markersize=3,
        )
    ax.set_xlabel(f"Time ({time_unit})")
    ax.set_ylabel(f"Concentration ({conc_unit})")
    ax.set_title(title or f"Concentration–time profile (ID={subject_id})")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if out_path is None:
        plt.show()
        plt.close(fig)
        return None
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def dense_time_grid(
    times: Sequence[float],
    n_per_interval: int = 25,
    pad: float = 0.01,
) -> np.ndarray:
    """Build a denser grid covering ``times`` so infusion peaks are visible."""
    t = np.asarray(list(times), dtype=float)
    t = t[np.isfinite(t)]
    if t.size == 0:
        return t
    t_min, t_max = float(t.min()), float(t.max())
    grid = np.linspace(t_min, t_max + pad, max(int((t_max - t_min) * n_per_interval), 50))
    return np.unique(np.concatenate([grid, t]))


def plot_multiple_profiles(
    conc: pd.DataFrame,
    subject_ids: Sequence,
    out_dir: str | Path,
    prefix: str = "profile",
) -> None:
    out_dir = Path(out_dir)
    for sid in subject_ids:
        plot_concentration_profile(
            conc,
            sid,
            out_path=out_dir / f"{prefix}_ID{sid}.png",
        )
