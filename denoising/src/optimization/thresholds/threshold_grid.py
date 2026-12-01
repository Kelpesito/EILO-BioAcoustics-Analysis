"""
threshold_grid.py

Grid search of the final thresholds of the click rules (phase 3 of parameter_optimization.ipynb, section 6.6 Final
thresholds; PARAMETER_OPTIMIZATION.md 3.5). Used by grid_thresholds.py, which runs it on each fold of the nested
cross-validation and on the whole tuning set.

Structure: T1 (the rules chosen by the backward pruning, prune_thresholds.py) without its (almost) switched off
conditions and without the cases that detect nothing alone (isolated transient, aligned transient), so 3 thresholds:
    broadband click: bands >= b and r_med >= r
    impulsive click: z_max >= z
plus the border rule, fixed (that of v4, z_max > Z_EDGE).

Protocol (one run = one fold, or the whole tuning set):
    - Grid: every bands from 1 to 10, and N_POINTS values of r_med and of z_max in log scale over the search ranges of
      threshold_search.RANGES (the lowest value switches the condition off). Ŝ of every point (threshold_score.py)
    - Choice: the best point, the highest Ŝ (in the run all: C3)
    - Diagnostic of the flatness of the optimum: region within 1 SE of the best point, with paired differences: for each
      point g, d(g) = Ŝ(g) − Ŝ(best) and its SE with a bootstrap grouped by clean signal and by artifact (both
      resampled independently, the same resamples for every point). Within 1 SE: d(g) + SE(d(g)) >= 0
"""

import numpy as np
import pandas as pd

from . import threshold_score as ts
from . import threshold_search as tsearch


# ====================================================================================================================
# Constants
# ====================================================================================================================

RANDOM_STATE = 42  # Seed of the bootstrap
STRUCTURE = [("broadband", "bands", ">="), ("broadband", "r_med", ">="), ("impulsive", "z_max", ">=")]
N_POINTS = 100  # Values of each continuous threshold (r_med, z_max) in the grid
N_BOOT = 500    # Bootstrap resamples of the paired SE
PREFILTER_SE = 3  # Points with Ŝ < Ŝ(best) − PREFILTER_SE·SE(Ŝ(best)) are outside the region (not bootstrapped)
MAX_REGION_POINTS = 20000  # At most these points (the highest Ŝ) enter the bootstrap
BLOCK = 1000  # Points per block in the bootstrap (memory: cells x BLOCK)
NAMES = [tsearch.param_name(case, feature) for case, feature, _ in STRUCTURE]  # broadband:bands, ...


# ====================================================================================================================
# Grid
# ====================================================================================================================

def grid_values(n_points: int = N_POINTS) -> dict:
    """Values of each threshold in the grid: bands 1..10, r_med and z_max in log scale over their search ranges"""
    values = {}
    for case, feature, op in STRUCTURE:
        low, high, log, integer = tsearch.RANGES[(feature, op)]
        if integer:
            values[feature] = np.arange(low, high + 1)
        else:
            values[feature] = np.geomspace(low, high, n_points) if log else np.linspace(low, high, n_points)
    return values


def point_params(bands: float, r_med: float, z_max: float) -> dict:
    """Set of thresholds of a point of the grid (format of threshold_search: <case>:<feature> -> threshold)"""
    return dict(zip(NAMES, (int(bands), float(r_med), float(z_max))))


def point_clicks(inputs: dict, bands: float, r_med: float, z_max: float) -> np.ndarray:
    """Click candidates of a point of the grid (with the fixed border rule)"""
    return ts.click_candidates(inputs, *tsearch.params_rules(point_params(bands, r_med, z_max)))


def grid_scores(inputs: dict, values: dict, lam: float = ts.LAM, progress=None) -> pd.DataFrame:
    """
    Ŝ of every point of the grid on a set of mixtures.

    Parameters
    ----------
    inputs: dict
        Inputs of Ŝ (threshold_score.score_inputs)
    values: dict
        Values of each threshold (grid_values)
    lam: float
        Penalty λ of the false positives
    progress: callable or None
        progress(n) called after each row of the grid (n points), e.g. to update a progress bar

    Returns
    -------
    table: pd.DataFrame
        One row per point, in the order of the grid (bands, then r_med, then z_max): i_bands, i_r_med, i_z_max (indices),
        bands, r_med, z_max and the metrics of threshold_score.score_from_clicks (S, Q, FP, detection, click_candidates)
    """
    x = inputs["features"]
    feature, op, threshold = ts.v4_rules()[1]
    border_ok = ~inputs["at_border"] | ts.COMPARE[op](x[feature], threshold)
    z_masks = [x["z_max"] >= z for z in values["z_max"]]
    rows = []
    for ib, b in enumerate(values["bands"]):
        by_bands = x["bands"] >= b
        for ir, r in enumerate(values["r_med"]):
            broadband = by_bands & (x["r_med"] >= r)
            for iz, (z, impulsive) in enumerate(zip(values["z_max"], z_masks)):
                metrics = ts.score_from_clicks(inputs, (broadband | impulsive) & border_ok, lam)
                rows.append(dict(i_bands=ib, i_r_med=ir, i_z_max=iz, bands=b, r_med=r, z_max=z, **metrics))
            if progress is not None:
                progress(len(values["z_max"]))
    return pd.DataFrame(rows)


# ====================================================================================================================
# Choice and region within 1 SE
# ====================================================================================================================

def bootstrap_weights(inputs: dict, n_boot: int = N_BOOT, seed: int = RANDOM_STATE) -> np.ndarray:
    """
    Weights of each cell in Ŝ of each bootstrap resample, grouped by clean signal and by artifact (both resampled with
    replacement, independently): a cell (s, a, c) weighs m_a·m_c / (|S|·Σ m_a·Σ m_c), m_a and m_c being the times the
    artifact and the clean signal are drawn. Ŝ*_b = W[b] @ (q − λ·false) (cell_values). Requires every cell (s, a, c)
    of the set (the signals and artifacts of a run are crossed at every SNR), so that Q̂ and FP̂ weigh the cells alike.

    Returns
    -------
    W: np.ndarray
        n_boot x cells
    """
    cells = inputs["cells"].index.to_frame(index=False)
    n_s, n_a, n_c = (cells[level].nunique() for level in ("snr_db", "art_id", "clean_id"))
    if len(cells) != n_s * n_a * n_c or not np.allclose(inputs["w_q"], inputs["w_fp"]):
        raise ValueError("The cells of the set are not every combination of SNR, artifact and clean signal")
    a_codes, artifacts = pd.factorize(cells["art_id"])
    c_codes, cleans = pd.factorize(cells["clean_id"])
    rng = np.random.default_rng(seed)
    m_a = np.stack([np.bincount(rng.integers(0, len(artifacts), len(artifacts)), minlength=len(artifacts))
                    for _ in range(n_boot)])
    m_c = np.stack([np.bincount(rng.integers(0, len(cleans), len(cleans)), minlength=len(cleans))
                    for _ in range(n_boot)])
    return m_a[:, a_codes] * m_c[:, c_codes] / (n_s * m_a.sum(axis=1, keepdims=True) * m_c.sum(axis=1, keepdims=True))


def point_cells(inputs: dict, row: pd.Series, lam: float = ts.LAM) -> np.ndarray:
    """Contribution of each cell to Ŝ of a point of the grid: q − λ·false (cell_values)"""
    _, q, false = ts.cell_values(inputs, point_clicks(inputs, row["bands"], row["r_med"], row["z_max"]))
    return q - lam * false


def grid_choice(inputs: dict, table: pd.DataFrame, n_boot: int = N_BOOT, seed: int = RANDOM_STATE,
                lam: float = ts.LAM) -> tuple[dict, pd.DataFrame]:
    """
    Best point of a grid (the choice) and region within 1 SE of it (paired; diagnostic of the flatness of the optimum),
    see the docstring of the module.

    Parameters
    ----------
    inputs: dict
        Inputs of Ŝ of the mixtures of the grid (threshold_score.score_inputs)
    table: pd.DataFrame
        Output of grid_scores on those mixtures
    n_boot, seed: int
        Bootstrap resamples and seed
    lam: float
        Penalty λ of the false positives

    Returns
    -------
    choice: dict
        best (row of table as a dict: thresholds and metrics), se_best (SE of Ŝ of the best point, not paired),
        region_points (points within 1 SE) and bootstrapped (points that entered the bootstrap)
    table: pd.DataFrame
        table with the columns d (Ŝ − Ŝ of the best point), se_d (paired SE; NaN if not bootstrapped) and within
        (within 1 SE of the best point)
    """
    table = table.copy()
    W = bootstrap_weights(inputs, n_boot, seed)
    best_i = int(table["S"].idxmax())  # Ties: the first one (lowest thresholds)
    best = table.loc[best_i]
    x_best = point_cells(inputs, best, lam)
    se_best = float(np.std(W @ x_best, ddof=1))

    table["d"] = table["S"] - best["S"]
    candidates = table.index[table["d"] >= -PREFILTER_SE * se_best]
    candidates = table.loc[candidates].nlargest(MAX_REGION_POINTS, "S").index
    table["se_d"] = np.nan
    for k in range(0, len(candidates), BLOCK):  # By blocks of points (cells x points matrices)
        block = candidates[k:k + BLOCK]
        X = np.column_stack([point_cells(inputs, table.loc[i], lam) - x_best for i in block])
        table.loc[block, "se_d"] = np.std(W @ X, axis=0, ddof=1)
    table["within"] = (table["d"] + table["se_d"].fillna(-np.inf)).round(12) >= 0

    best = {k: (v.item() if hasattr(v, "item") else v) for k, v in table.loc[best_i].items()}
    choice = dict(best=best, se_best=se_best, region_points=int(table["within"].sum()), bootstrapped=len(candidates))
    return choice, table
