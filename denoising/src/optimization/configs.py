"""
configs.py

Configurations of the constants of the transient removal filter (remove_noise) chosen by the phases of
parameter_optimization.ipynb (PARAMETER_OPTIMIZATION.md). Used by run_experiment.py, save_figures.py and
get_features.py (option -c):
    baseline    default constants of remove_noise
    C1          baseline + parameters of the candidate generation chosen in phase 1 (C1 of the whole tuning set,
                results/optimization/candidates/search/all.json, search_candidates.py)
    C2          C1 + parameters of the features chosen in phase 2 (C2': best configuration of the run all of each group,
                results/optimization/features/search/{width, isolation, impulsiveness}/all.json, search_features.py)
    C3          C2 + click rules chosen in phase 3 (RULES: best point of the grid of the whole tuning set,
                results/optimization/thresholds/grid/all.json, grid_thresholds.py)
    C4          C3 + parameters of the attenuation chosen in phase 4 (G_FAC, GAIN_SMOOTH, LOCAL_BG: best configuration of
                the Bayesian search of the whole tuning set, results/optimization/attenuation/all.json,
                search_attenuation.py)
"""

import json
from pathlib import Path

from .thresholds import threshold_search as tsearch


OPTIMIZATION_PATH = Path(__file__).resolve().parents[2] / "results" / "optimization"  # Independent of the cwd
C1_FILE = OPTIMIZATION_PATH / "candidates" / "search" / "all.json"  # C1 of the whole tuning set
FEATURE_SEARCH_PATH = OPTIMIZATION_PATH / "features" / "search"  # + /<group>/all.json: C2' of each group
FEATURE_GROUPS = ["width", "isolation", "impulsiveness"]
C3_FILE = OPTIMIZATION_PATH / "thresholds" / "grid" / "all.json"  # Click rules of C3 (best point of the whole tuning set)
C4_FILE = OPTIMIZATION_PATH / "attenuation" / "all.json"  # Attenuation of C4 (best configuration of the whole tuning set)

CONFIGS = ["baseline", "C1", "C2", "C3", "C4"]


def configuration(config: str) -> dict:
    """
    Constants of remove_noise of a configuration (only those that differ from the defaults; set them with
    candidate_search.remove_noise_params).

    Parameters
    ----------
    config: str
        baseline, C1, C2, C3 or C4

    Returns
    -------
    params: dict
        Name of the constant -> value (C3 and C4: RULES, the click rules, see remove_noise_legacy.RULES)
    """
    if config not in CONFIGS:
        raise ValueError(f"Unknown configuration {config} (available: {CONFIGS})")
    if config == "baseline":
        return {}
    if not C1_FILE.exists():
        raise FileNotFoundError(f"{C1_FILE} not found (run search_candidates.py --runs all)")
    params = json.loads(C1_FILE.read_text(encoding="utf-8"))["c1"]["params"]
    if config == "C1":
        return params
    for group in FEATURE_GROUPS:  # C2 = C1 + C2' (the best configuration of each group)
        file = FEATURE_SEARCH_PATH / group / "all.json"
        if not file.exists():
            raise FileNotFoundError(f"{file} not found: C2' of {group} not chosen yet (run search_features.py -g {group} "
                                    "--runs all)")
        params = {**params, **json.loads(file.read_text(encoding="utf-8"))["best"]["params"]}
    if config == "C2":
        return params
    if not C3_FILE.exists():  # C3 = C2 + the click rules of phase 3
        raise FileNotFoundError(f"{C3_FILE} not found (run grid_thresholds.py --runs all)")
    rules, _ = tsearch.params_rules(json.loads(C3_FILE.read_text(encoding="utf-8"))["params"])  # Border rule: Z_EDGE
    params = {**params, "RULES": rules}
    if config == "C3":
        return params
    if not C4_FILE.exists():  # C4 = C3 + the attenuation of phase 4
        raise FileNotFoundError(f"{C4_FILE} not found (run search_attenuation.py --runs all)")
    return {**params, **json.loads(C4_FILE.read_text(encoding="utf-8"))["best"]["params"]}
