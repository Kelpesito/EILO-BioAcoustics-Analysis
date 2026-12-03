"""
threshold_score.py

Estimated score Ŝ of a set of click rules (phase 3 of parameter_optimization.ipynb, section 6.3;
PARAMETER_OPTIMIZATION.md 3.2), computed from the candidate table and the full run of C2 without running the filter:

    Ŝ = mean over the cells k = (s, a, c), as Q, of [Det̂_k·q̂_k^det + (1 - Det̂_k)·q̂_k^undet] - λ·FP̂

    - Det̂_k: fraction of the N_{a,c} positions of the cell detected by the rules (a mixture is detected if some click
      candidate touches the zone of the artifact; a mixture without candidates is not detected)
    - q̂_k^det / q̂_k^undet: mean quality of the detected / undetected positions of the cell in the full run (q̄_k^det,
      q̄_k^undet), imputed when missing (see cell_inputs). They do not depend on the rules
    - FP̂: number of click candidates out of the zone of the artifact per mixture, averaged as FP

With the rules of the full run (v4), Ŝ = S exactly (check: measured_score). Used by search_thresholds.py (Bayesian
search of the thresholds, threshold_search.py). The per-artifact quality is that of section 2.1
(candidate_score.quality).
"""

import numpy as np
import pandas as pd

from ...algorithm import remove_noise_legacy as rn
from ..candidates.candidate_score import C_DB, F_DB, quality


# ====================================================================================================================
# Constants
# ====================================================================================================================

LAM = 0.21  # Penalty λ of the false positives (section 3.2 of the notebook)
CELLS = ["snr_db", "art_id", "clean_id"]  # Cell k = (s, a, c)
FEATURES = ["bands", "r_med", "r_max", "z_max", "isolation", "width_med", "width_max", "misalign"]  # Widths in s
CASES = ["broadband", "impulsive", "transient", "aligned"]
COMPARE = {">=": np.greater_equal, ">": np.greater, "<=": np.less_equal, "<": np.less}


def v4_rules() -> tuple[dict, tuple]:
    """
    Click rules of the current version (v4, find_click_events of remove_noise), with the current constants of
    remove_noise: the rules of the full run.

    Returns
    -------
    rules: dict
        Case -> list of conditions (feature, operator, threshold). A candidate meets a case if it meets all its
        conditions, and is a click candidate if it meets any case and the border rule
    border: tuple
        Border rule (feature, operator, threshold): the candidates closer than EDGE_CLICK to a border (at_border) must
        also meet it
    """
    rules = {
        "broadband": [("bands", ">=", rn.MIN_BANDS), ("r_med", ">=", rn.R_MED), ("width_med", "<=", rn.MAX_WIDTH)],
        "impulsive": [("z_max", ">", rn.Z_CLICK), ("r_max", ">", rn.R_CLICK),
                      ("width_med", "<=", rn.MAX_WIDTH_IMPULSIVE), ("isolation", ">=", rn.ISOLATION_IMPULSIVE)],
        "transient": [("r_max", ">=", rn.R_TRANSIENT), ("width_max", "<=", rn.MAX_WIDTH_TRANSIENT),
                      ("isolation", ">=", rn.ISOLATION)],
        "aligned": [("bands", ">=", rn.MIN_BANDS_FEW), ("misalign", "<=", rn.MAX_MISALIGN),
                    ("width_med", "<=", rn.MAX_WIDTH_ALIGNED), ("r_med", ">=", rn.R_MED_ALIGNED),
                    ("isolation", ">=", rn.ISOLATION_ALIGNED)],
    }
    return rules, ("z_max", ">", rn.Z_EDGE)


# ====================================================================================================================
# Inputs of Ŝ
# ====================================================================================================================

def cell_inputs(mix: pd.DataFrame) -> pd.DataFrame:
    """
    Inputs of Ŝ of each cell k = (s, a, c) of the mixtures of a full run (section 6.3, Imputation):
    - n_positions: N_{a,c}
    - p, q, q_det, q_undet, n_false: fraction of detected positions, mean quality, mean quality of the detected /
      undetected positions (NaN if none) and mean number of false positives, measured in the full run
    - q_det_hat: q̄_k^det; if missing, q̄_{s,a}^det (same artifact and SNR, the other clean signals); if missing,
      q̄_s^det (same SNR); if missing (nothing detected at that SNR), q(s)
    - q_undet_hat: q̄_k^undet; if missing, q(s) (the filter does not touch the zone of an undetected artifact)
    The aggregated means are weighted as Q: each mixture with w_i = 1 / N_{a,c}.

    Parameters
    ----------
    mix: pd.DataFrame
        Mixtures of the full run (controls excluded), with snr_db (number), art_id (text), clean_id, q and detected
        (bool)

    Returns
    -------
    cells: pd.DataFrame
        One row per cell, sorted by CELLS (the order of groupby(CELLS).ngroup())
    """
    g = mix.groupby(CELLS)
    cells = pd.DataFrame({
        "n_positions": g.size(),
        "p": g["detected"].mean(),
        "q": g["q"].mean(),
        "q_det": mix[mix["detected"]].groupby(CELLS)["q"].mean(),
        "q_undet": mix[~mix["detected"]].groupby(CELLS)["q"].mean(),
        "n_false": g["n_false"].mean(),
    })
    det = mix[mix["detected"]].assign(w=1 / g["q"].transform("size")[mix["detected"]])

    def weighted_q(levels):
        """q̄^det per group of levels: mean q of the detected mixtures, each one weighted by w_i"""
        return (det["w"] * det["q"]).groupby([det[level] for level in levels]).sum() / det.groupby(levels)["w"].sum()

    snr = cells.index.get_level_values("snr_db")
    q_det_sa = weighted_q(["snr_db", "art_id"]).reindex(cells.index.droplevel("clean_id")).to_numpy()
    q_det_s = weighted_q(["snr_db"]).reindex(snr).to_numpy()
    q_s = quality(snr.to_numpy(float))
    cells["q_det_hat"] = cells["q_det"].fillna(pd.Series(q_det_sa, index=cells.index)) \
                                       .fillna(pd.Series(q_det_s, index=cells.index)) \
                                       .fillna(pd.Series(q_s, index=cells.index))
    cells["q_undet_hat"] = cells["q_undet"].fillna(pd.Series(q_s, index=cells.index))
    return cells


def nested_weights(cells: pd.DataFrame, levels: list[str]) -> np.ndarray:
    """
    Weight of each cell in a nested mean: mean over levels[-1] within each group of the previous levels, ..., then over
    levels[0]. E.g. Q (levels snr_db, art_id, clean_id): mean over the clean signals, then the artifacts, then the SNR.
    Then the nested mean of a value per cell x is weights @ x.
    """
    index = cells.index.to_frame(index=False)
    w = np.ones(len(index))
    for i in range(len(levels)):
        outer = levels[:i]
        n = index.groupby(outer)[levels[i]].transform("nunique") if outer else index[levels[i]].nunique()
        w = w / np.asarray(n, dtype=float)
    return w


def score_inputs(cand_df: pd.DataFrame, results_df: pd.DataFrame, f: float = F_DB, c: float = C_DB) -> dict:
    """
    Inputs of Ŝ of a set of mixtures: the cells of the full run (cell_inputs) and the candidates of its mixtures.

    Parameters
    ----------
    cand_df: pd.DataFrame
        Candidate table of the configuration of the full run (get_features.py -c C2 -s tune), or its rows of a fold.
        The candidates of mixtures that are not in results_df (controls, other sets) are ignored
    results_df: pd.DataFrame
        Results of the full run (run_experiment.py -e 1 -c C2) of the same set (mixtures + controls)
    f, c: float
        Floor and ceiling of the per-artifact quality (dB)

    Returns
    -------
    inputs: dict
        - cells: pd.DataFrame of cell_inputs
        - n_positions, q_det_hat, q_undet_hat: np.ndarray per cell
        - w_q, w_fp: weights of the nested means of Q (SNR -> artifacts -> clean signals) and of FP (clean signals ->
          SNR -> artifacts) per cell (nested_weights)
        - cell_of_mixture: cell (row of cells) of each mixture
        - mixture: mixture (row of the mixtures of results_df) of each candidate
        - features: feature -> np.ndarray per candidate; touches, at_border: np.ndarray (bool) per candidate
        - is_click: classification of each candidate with the rules of the full run (column is_click)
    """
    mix = results_df[results_df["art_id"].astype(str) != "Control"]
    mix = mix.assign(snr_db=pd.to_numeric(mix["snr_db"]), art_id=mix["art_id"].astype(str),
                     q=quality(mix["snr_out_db"], f, c), detected=mix["detected"].astype(bool)).reset_index(drop=True)
    cells = cell_inputs(mix)
    cell_of_mixture = mix.groupby(CELLS).ngroup().to_numpy()

    mixture = pd.Index(mix["id"]).get_indexer(cand_df["id"])
    cand = cand_df[mixture >= 0]
    to_bool = {True: True, False: False, "True": True, "False": False}
    return dict(
        cells=cells, n_positions=cells["n_positions"].to_numpy(float), q_det_hat=cells["q_det_hat"].to_numpy(),
        q_undet_hat=cells["q_undet_hat"].to_numpy(), w_q=nested_weights(cells, ["snr_db", "art_id", "clean_id"]),
        w_fp=nested_weights(cells.reorder_levels(["clean_id", "snr_db", "art_id"]), ["clean_id", "snr_db", "art_id"]),
        cell_of_mixture=cell_of_mixture, mixture=mixture[mixture >= 0],
        features={name: cand[name].to_numpy(float) for name in FEATURES},
        touches=cand["touches_zone"].map(to_bool).to_numpy(bool),
        at_border=cand["at_border"].map(to_bool).to_numpy(bool),
        is_click=cand["is_click"].map(to_bool).to_numpy(bool),
    )


# ====================================================================================================================
# Ŝ
# ====================================================================================================================

def click_candidates(inputs: dict, rules: dict, border: tuple) -> np.ndarray:
    """
    Click candidates with a set of rules: those that meet all the conditions of some case and, if they are at a border,
    the border rule.

    Parameters
    ----------
    inputs: dict
        Output of score_inputs
    rules: dict
        Case -> list of conditions (feature, operator, threshold) (see v4_rules); widths in s
    border: tuple
        Border rule (feature, operator, threshold)

    Returns
    -------
    click: np.ndarray (bool)
        One per candidate of inputs
    """
    x = inputs["features"]
    n = len(inputs["mixture"])
    click = np.zeros(n, dtype=bool)
    for conditions in rules.values():
        meets = np.ones(n, dtype=bool)
        for feature, op, threshold in conditions:
            meets &= COMPARE[op](x[feature], threshold)
        click |= meets
    feature, op, threshold = border
    return click & (~inputs["at_border"] | COMPARE[op](x[feature], threshold))


def cell_values(inputs: dict, click: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Values of each cell k = (s, a, c) with the click candidates click: detection and false positives of each mixture,
    then per cell Det̂_k, the quality Det̂_k·q̂_k^det + (1 - Det̂_k)·q̂_k^undet and the mean number of false positives per
    position. Ŝ is their nested mean (score_from_clicks).

    Returns
    -------
    det, q, false: np.ndarray
        One value per cell (rows of inputs["cells"])
    """
    mixture, cell = inputs["mixture"], inputs["cell_of_mixture"]
    n_mix, n_cells = len(cell), len(inputs["n_positions"])
    detected = np.bincount(mixture, weights=click & inputs["touches"], minlength=n_mix) > 0
    n_false = np.bincount(mixture, weights=click & ~inputs["touches"], minlength=n_mix)
    det = np.bincount(cell, weights=detected, minlength=n_cells) / inputs["n_positions"]      # Det̂_k
    false = np.bincount(cell, weights=n_false, minlength=n_cells) / inputs["n_positions"]     # Mean per position
    q = det * inputs["q_det_hat"] + (1 - det) * inputs["q_undet_hat"]
    return det, q, false


def score_from_clicks(inputs: dict, click: np.ndarray, lam: float = LAM) -> dict:
    """
    Ŝ of the click candidates click (see the docstring of the module): detection and false positives of each mixture,
    Det̂_k and false positives of each cell (cell_values), and their nested means.

    Returns
    -------
    scores: dict
        S (Ŝ), Q (Q̂), FP (FP̂), detection (mean Det̂_k, averaged as Q) and click_candidates (number of click
        candidates)
    """
    det, q, false = cell_values(inputs, click)
    Q, FP = float(inputs["w_q"] @ q), float(inputs["w_fp"] @ false)
    return dict(S=Q - lam * FP, Q=Q, FP=FP, detection=float(inputs["w_q"] @ det), click_candidates=int(click.sum()))


def estimated_score(inputs: dict, rules: dict, border: tuple, lam: float = LAM) -> dict:
    """Ŝ of a set of rules (click_candidates + score_from_clicks)"""
    return score_from_clicks(inputs, click_candidates(inputs, rules, border), lam)


def measured_score(inputs: dict, lam: float = LAM) -> dict:
    """
    S of the full run (as score of section 2.1 of the notebook), from the measured values of each cell: Ŝ of the rules
    of the full run must be equal (estimated_score with v4_rules, and score_from_clicks with inputs["is_click"]).
    """
    cells = inputs["cells"]
    Q, FP = float(inputs["w_q"] @ cells["q"].to_numpy()), float(inputs["w_fp"] @ cells["n_false"].to_numpy())
    return dict(S=Q - lam * FP, Q=Q, FP=FP, detection=float(inputs["w_q"] @ cells["p"].to_numpy()),
                click_candidates=int(inputs["is_click"].sum()))
