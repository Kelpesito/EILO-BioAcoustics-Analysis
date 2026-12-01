"""
attenuation_score.py

Score S of a run of experiment 1 (phase 4 of parameter_optimization.ipynb, attenuation; PARAMETER_OPTIMIZATION.md 4):
the score of section 2 of the notebook (S = Q − λ·FP, Q and FP averaged over the cells k = (s, a, c) with nested means)
and the diagnostics of the attenuation. Used by search_attenuation.py: each configuration of the attenuation is a run
of experiment 1 (remove_noise on every mixture) on the training mixtures of a run of the search.
"""

import numpy as np
import pandas as pd

from ..candidates.candidate_score import C_DB, F_DB, quality
from ..thresholds import threshold_score as ts


# ====================================================================================================================
# Constants
# ====================================================================================================================

LAM = ts.LAM      # Penalty λ of the false positives
CELLS = ts.CELLS  # Cell k = (s, a, c)


# ====================================================================================================================
# Score
# ====================================================================================================================

def experiment_score(results_df: pd.DataFrame, lam: float = LAM, f: float = F_DB, c: float = C_DB) -> dict:
    """
    S, Q and FP of a run of experiment 1, with diagnostics.

    Parameters
    ----------
    results_df: pd.DataFrame
        Results of experiment 1 (format of experiment_1.csv: rows of process_mixture) of a set: mixtures + controls
        (art_id = "Control")
    lam: float
        Penalty λ of the false positives
    f, c: float
        Floor and ceiling of the per-artifact quality (dB)

    Returns
    -------
    scores: dict
        - S, Q, FP: score, global quality and false positives per mixture (section 2)
        - detection: fraction of detected mixtures, averaged as Q
        - Q_<s>: quality at each SNR s (Q is their mean)
        - err_loc_<s>: median % error of the peak of the moving RMS in the zone of the detected artifacts at each SNR
          (err_rms_max_loc_out; > 0: residue of the artifact, < 0: over-attenuation)
        - nmse_false: median NMSE out of the zone of the artifact (dB) of the mixtures with false positives
        - nmse_controls: median NMSE (dB) of the controls
    """
    art_id = results_df["art_id"].astype(str)
    controls = results_df[art_id == "Control"]
    mix = results_df[art_id != "Control"]
    mix = mix.assign(snr_db=pd.to_numeric(mix["snr_db"]), art_id=mix["art_id"].astype(str),
                     q=quality(mix["snr_out_db"].astype(float), f, c),
                     detected=mix["detected"].map({True: True, False: False, "True": True, "False": False})
                     .astype(bool))

    g = mix.groupby(CELLS)
    cells = pd.DataFrame({"q": g["q"].mean(), "n_false": g["n_false"].mean(), "p": g["detected"].mean()})
    w_q = ts.nested_weights(cells, ["snr_db", "art_id", "clean_id"])
    w_fp = ts.nested_weights(cells.reorder_levels(["clean_id", "snr_db", "art_id"]), ["clean_id", "snr_db", "art_id"])
    Q, FP = float(w_q @ cells["q"].to_numpy()), float(w_fp @ cells["n_false"].to_numpy())
    scores = dict(S=Q - lam * FP, Q=Q, FP=FP, detection=float(w_q @ cells["p"].to_numpy()))

    snr = cells.index.get_level_values("snr_db").to_numpy(float)
    snrs = np.unique(snr)
    for s in snrs:  # Q_s = |S| · Σ over the cells of s of w_q · q (w_q includes 1 / |S|)
        scores[f"Q_{s:g}"] = float(len(snrs) * ((w_q * (snr == s)) @ cells["q"].to_numpy()))
    for s in snrs:
        detected = mix[mix["detected"] & (mix["snr_db"] == s)]
        scores[f"err_loc_{s:g}"] = float(detected["err_rms_max_loc_out"].median()) if len(detected) else np.nan
    false = mix[mix["n_false"] > 0]
    scores["nmse_false"] = float(false["nmse_out_zone_db"].median()) if len(false) else np.nan
    scores["nmse_controls"] = float(controls["nmse_out_zone_db"].median()) if len(controls) else np.nan
    return scores
