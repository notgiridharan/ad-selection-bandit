"""Loading and validation of the supplied (synthetic) bandit log."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "13_ad_selection_bandit_simulation.csv"
COLUMNS = ["experiment_id", "round", "selected_ad_id", "click_reward",
           "estimated_ctr_after_choice", "simulated_true_ctr"]


def load_log(path=DATA_PATH):
    df = pd.read_csv(path)
    if list(df.columns) != COLUMNS:
        raise ValueError(f"Unexpected columns: {list(df.columns)}")
    if df.isna().any().any():
        raise ValueError("The log has missing values.")
    if df.duplicated(["experiment_id", "round"]).any():
        raise ValueError("The log has duplicate rounds.")
    if not df["click_reward"].isin([0, 1]).all():
        raise ValueError("click_reward must be 0 or 1.")
    if (df.groupby("selected_ad_id")["simulated_true_ctr"].nunique() != 1).any():
        raise ValueError("Each ad must have one true CTR.")
    return df


def dataset_ctrs(df=None):
    """The simulated true CTR of each ad, ordered by ad id."""
    df = load_log() if df is None else df
    return df.groupby("selected_ad_id")["simulated_true_ctr"].first().sort_index().to_numpy()


def recompute_estimates(df):
    """Running CTR per experiment and ad, to check the supplied estimate column."""
    g = df.sort_values(["experiment_id", "round"]).groupby(["experiment_id", "selected_ad_id"])["click_reward"]
    return (g.cumsum() / (g.cumcount() + 1)).sort_index()


def logged_regret(df):
    return np.asarray(df["simulated_true_ctr"].max() - df["simulated_true_ctr"])
