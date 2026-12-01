"""
threshold_importance.py

Importance of each condition of a set of click rules and protocol of the backward pruning (phase 3 of
parameter_optimization.ipynb, section 6.5 Backward pruning; PARAMETER_OPTIMIZATION.md 3.4). Used by
prune_thresholds.py, which at each step searches the thresholds of the current structure (threshold_search.py) on each
fold of the nested cross-validation and on the whole tuning set, computes the importance of each condition, removes the
least important one and, at the end, chooses the structure with the 1-SE rule.

Importance of a condition (ablation, as section 6.4): ΔŜ = Ŝ without the condition − Ŝ with it, the other thresholds
unchanged (> 0: removing it improves Ŝ), and its parts ΔQ̂ and ΔFP̂ (ΔŜ = ΔQ̂ − λ·ΔFP̂). Removing the last condition of a
case removes the case.

Pruning rules:
    - Removable conditions: every condition except the main condition of a case (the first of RULE_CONDITIONS, the one
      that defines the case: bands of broadband, z_max of impulsive, isolation of transient, misalign of aligned),
      which is only removable when it is the last condition of its case
    - Removed condition: the removable one with the highest ΔŜ of the criterion
        validation   mean over the folds of ΔŜ on the validation mixtures of each fold, with the best set of thresholds
                     of the fold (default: the thresholds of the run all were fitted with the validation mixtures of
                     every fold, so their ablation is not a validation)
        all          ΔŜ on the whole tuning set, with the best set of thresholds of the run all
      Ties (equal ΔŜ, e.g. 0 for redundant conditions): the highest ΔŜ of the other criterion, then the lowest mean
      strictness of the threshold over the runs (the closest to switched off)
    - Choice (1-SE rule, paired): the structure with the fewest conditions whose Ŝ on validation is within 1 SE of the
      best structure (highest mean Ŝ on validation over the folds), with the SE of the difference with it fold by fold
      (see one_se_choice)
"""

import numpy as np
import pandas as pd

from . import threshold_score as ts
from . import threshold_search as tsearch


# ====================================================================================================================
# Constants
# ====================================================================================================================

CRITERIA = ["validation", "all"]  # Criterion of the removed condition (see the docstring of the module)
DEFAULT_CRITERION = "validation"
TIE_DECIMALS = 12  # ΔŜ rounded to these decimals before comparing them (equal click candidates -> equal Ŝ)
METRICS = ["S", "Q", "FP", "detection", "click_candidates"]  # Metrics of threshold_score.estimated_score
DELTA = {"S": "dS", "Q": "dQ", "FP": "dFP", "detection": "d_detection", "click_candidates": "d_click_candidates"}


# ====================================================================================================================
# Structure
# ====================================================================================================================

def main_feature(case: str) -> str:
    """Feature of the main condition of a case (the first of its conditions in RULE_CONDITIONS)"""
    return next(iter(tsearch.RULE_CONDITIONS[case]))


def is_main(case: str, feature: str) -> bool:
    """Whether a condition is the main condition of its case"""
    return feature == main_feature(case)


def is_last(structure: list[tuple[str, str, str]], case: str) -> bool:
    """Whether a case has a single condition in the structure"""
    return sum(c == case for c, _, _ in structure) == 1


def removable(structure: list[tuple[str, str, str]]) -> list[tuple[str, str, str]]:
    """Removable conditions of a structure: every condition except the main ones, which are only removable when they
    are the last condition of their case"""
    return [(case, feature, op) for case, feature, op in structure
            if not is_main(case, feature) or is_last(structure, case)]


def remove_condition(params: dict, case: str, feature: str) -> dict:
    """Set of thresholds without a condition (its structure loses the condition; the case, if it was the last one)"""
    name = tsearch.param_name(case, feature)
    return {key: value for key, value in params.items() if key != name}


def structure_text(structure: list[tuple[str, str, str]]) -> str:
    """Structure as text: one group per case, e.g. 'transient: isolation, bands | aligned: misalign'"""
    cases = [case for case in ts.CASES if any(c == case for c, _, _ in structure)]
    return " | ".join(f"{case}: {', '.join(f for c, f, _ in structure if c == case)}" for case in cases)


def strictness(feature: str, op: str, value: float) -> float:
    """Position of a threshold in its search range, in the scale of the search: 0 at the end that switches the condition
    off, 1 at the strictest end"""
    low, high, log, _ = tsearch.RANGES[(feature, op)]
    u = np.log(value / low) / np.log(high / low) if log else (value - low) / (high - low)
    return float(u if op == ">=" else 1 - u)


# ====================================================================================================================
# Importance
# ====================================================================================================================

def condition_importance(inputs: dict, params: dict, lam: float = ts.LAM) -> pd.DataFrame:
    """
    Importance of each condition of a set of thresholds on a set of mixtures: ablation (the condition removed, the other
    thresholds unchanged).

    Parameters
    ----------
    inputs: dict
        Inputs of Ŝ of the mixtures (threshold_score.score_inputs)
    params: dict
        Set of thresholds (<case>:<feature> -> threshold); its keys are the structure
    lam: float
        Penalty λ of the false positives

    Returns
    -------
    table: pd.DataFrame
        One row per condition of the structure (in the order of threshold_search.conditions()): condition
        (<case>:<feature>), case, feature, op, threshold, strictness, main, last (only condition of its case),
        removable, the metrics of Ŝ without the condition (S, Q, FP, detection, click_candidates) and dS, dQ, dFP,
        d_detection, d_click_candidates (without − with). table.attrs["base"]: metrics with every condition
    """
    structure = tsearch.structure_of(params)
    can_remove = set(removable(structure))
    base = ts.estimated_score(inputs, *tsearch.params_rules(params), lam)
    rows = []
    for case, feature, op in structure:
        name = tsearch.param_name(case, feature)
        without = ts.estimated_score(inputs, *tsearch.params_rules(remove_condition(params, case, feature)), lam)
        rows.append({
            "condition": name, "case": case, "feature": feature, "op": op, "threshold": params[name],
            "strictness": strictness(feature, op, params[name]), "main": is_main(case, feature),
            "last": is_last(structure, case), "removable": (case, feature, op) in can_remove,
            **without, **{DELTA[m]: without[m] - base[m] for m in METRICS}})
    table = pd.DataFrame(rows)
    table.attrs["base"] = base
    return table


def aggregate_importance(tables: dict, folds: list[str]) -> pd.DataFrame:
    """
    Importance of each condition over the runs of a step of the pruning.

    Parameters
    ----------
    tables: dict
        run -> {"train": condition_importance on its training mixtures, "validation": condition_importance on its
        validation mixtures (None in the run all)}, each one with the best set of thresholds of the run
    folds: list of str
        Runs of the folds (e.g. fold_1 ... fold_5); the run all is "all"

    Returns
    -------
    table: pd.DataFrame
        One row per condition (index: condition, in the order of the structure): case, feature, op, main, last,
        removable, threshold_all, strictness_all, dS_all, dQ_all, dFP_all (run all, whole tuning set), dS_train
        (mean over the folds, training), dS_val, dS_val_sd, dQ_val, dFP_val (mean / SD over the folds, validation),
        strictness_mean (mean over every run), dS_val_<fold> (each fold)
    """
    all_train = tables["all"]["train"].set_index("condition")
    out = all_train[["case", "feature", "op", "main", "last", "removable"]].copy()
    out["threshold_all"] = all_train["threshold"]
    out["strictness_all"] = all_train["strictness"]
    for m in ["dS", "dQ", "dFP"]:
        out[f"{m}_all"] = all_train[m]
    train = pd.DataFrame({run: tables[run]["train"].set_index("condition")["dS"] for run in folds})
    out["dS_train"] = train.mean(axis=1)
    for m in ["dS", "dQ", "dFP"]:
        val = pd.DataFrame({run: tables[run]["validation"].set_index("condition")[m] for run in folds})
        out[f"{m}_val"] = val.mean(axis=1)
        if m == "dS":
            out["dS_val_sd"] = val.std(axis=1, ddof=1)
            for run in folds:
                out[f"dS_val_{run}"] = val[run]
    out["strictness_mean"] = pd.DataFrame(
        {run: tables[run]["train"].set_index("condition")["strictness"] for run in folds + ["all"]}).mean(axis=1)
    return out


def choose_removal(table: pd.DataFrame, criterion: str = DEFAULT_CRITERION) -> str:
    """
    Condition removed in a step of the pruning: the removable one with the highest ΔŜ of the criterion; ties: the
    highest ΔŜ of the other criterion, then the lowest mean strictness (see the docstring of the module).

    Parameters
    ----------
    table: pd.DataFrame
        Output of aggregate_importance
    criterion: str
        validation (dS_val) or all (dS_all)

    Returns
    -------
    condition: str
        <case>:<feature> of the removed condition
    """
    if criterion not in CRITERIA:
        raise ValueError(f"Unknown criterion {criterion} (available: {CRITERIA})")
    first, second = ("dS_val", "dS_all") if criterion == "validation" else ("dS_all", "dS_val")
    cand = table[table["removable"]]
    order = cand.assign(_first=cand[first].round(TIE_DECIMALS), _second=cand[second].round(TIE_DECIMALS),
                        _strict=cand["strictness_mean"]) \
                .sort_values(["_first", "_second", "_strict"], ascending=[False, False, True], kind="stable")
    return order.index[0]


# ====================================================================================================================
# Choice
# ====================================================================================================================

def one_se_choice(steps: pd.DataFrame, folds: list[str]) -> tuple[dict, pd.DataFrame]:
    """
    Choice of the structure with the 1-SE rule, with paired differences: every step is evaluated on the same validation
    mixtures of each fold, so it is compared with the best step fold by fold. The differences remove the variability of
    the difficulty of the folds (Ŝ of v4 on validation: 0.86-0.92), which the SE of the mean Ŝ over the folds includes
    and which is the same for every step.
    - Best step: the highest mean Ŝ on validation over the folds
    - Difference of each step with the best one: d_k = Ŝ_k(step) − Ŝ_k(best) in each fold k; its mean and its SE (SD
      over the folds / sqrt(number of folds))
    - Within 1 SE of the best: mean(d) + SE(d) >= 0 (the best step itself: d = 0)
    - Chosen: the step within 1 SE with the fewest conditions (ties: the highest mean Ŝ)

    Parameters
    ----------
    steps: pd.DataFrame
        One row per step of the pruning, with the columns step, n_conditions, S_val_mean and S_val_<fold> (Ŝ of the best
        set of each fold on its validation mixtures)
    folds: list of str
        Runs of the folds (e.g. fold_1 ... fold_5)

    Returns
    -------
    choice: dict
        best_step, best_S_val_mean, chosen_step, and the mean and SE of the difference of the chosen step
    paired: pd.DataFrame
        One row per step (index: step): dS_val_vs_best_mean, dS_val_vs_best_se, within_1se
    """
    s_val = steps.set_index("step")[[f"S_val_{fold}" for fold in folds]]
    best_step = int(steps.loc[steps["S_val_mean"].idxmax(), "step"])
    d = s_val - s_val.loc[best_step]
    paired = pd.DataFrame({"dS_val_vs_best_mean": d.mean(axis=1),
                           "dS_val_vs_best_se": d.std(axis=1, ddof=1) / np.sqrt(len(folds))})
    paired["within_1se"] = (paired["dS_val_vs_best_mean"] + paired["dS_val_vs_best_se"]).round(TIE_DECIMALS) >= 0
    within = steps.set_index("step").loc[paired.index[paired["within_1se"]]]
    chosen = int(within.sort_values(["n_conditions", "S_val_mean"], ascending=[True, False]).index[0])
    choice = {"best_step": best_step, "best_S_val_mean": float(steps.set_index("step").loc[best_step, "S_val_mean"]),
              "chosen_step": chosen, "chosen_dS_val_vs_best_mean": float(paired.loc[chosen, "dS_val_vs_best_mean"]),
              "chosen_dS_val_vs_best_se": float(paired.loc[chosen, "dS_val_vs_best_se"])}
    return choice, paired
