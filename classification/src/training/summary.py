"""
summary.py

Summary of the Cross-Validation metrics.
"""


import pandas as pd


TUNING_FOLD = 1  # Validation fold of the hyperparameter tuning


def summarize_folds(df: pd.DataFrame) -> pd.DataFrame:
    """
    Mean and standard deviation of the metrics over the folds, with all of them and corrected:
    without TUNING_FOLD. The hyperparameters were selected with this fold, so its metrics are
    optimistic.

    Parameters
    ----------
    df: pd.DataFrame
        One row per fold, with the column "fold" and the metrics

    Returns
    -------
    pd.DataFrame
        One row per metric, with the columns mean, std, mean_corrected and std_corrected
    """
    summary = df.drop(columns="fold").agg(["mean", "std"]).T
    corrected = df[df["fold"] != TUNING_FOLD].drop(columns="fold").agg(["mean", "std"]).T

    return summary.join(corrected.add_suffix("_corrected"))
