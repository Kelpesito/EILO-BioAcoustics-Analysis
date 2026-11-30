"""
threshold_search.py

Protocol of the Bayesian search of the thresholds of the click rules (phase 3 of parameter_optimization.ipynb, section
6.3 Provisional optimization; PARAMETER_OPTIMIZATION.md 3.2): structure of the rules (conditions that passed the
prefilter of 6.2), search space of each threshold, the search with Optuna (TPE) and the choice of the best set of
thresholds. Used by search_thresholds.py, which runs it on each fold of the nested cross-validation and on the
whole tuning set (the folds are those of phase 1, fold_sets of candidate_search.py).

Ŝ is computed outside this module (threshold_score.py): the search receives a function evaluate(params) -> metrics.

Protocol (one run = one fold, or the whole tuning set):
    - The rules have the structure of RULE_CONDITIONS (a candidate is a click if it meets all the conditions of some
      case and, at a border, the border rule); only the thresholds of the cases are searched. A threshold at the end
      of its range that every candidate meets (off_value) switches its condition off
    - The border rule is fixed (that of v4, z_max > Z_EDGE): the artifacts of the mixtures are never inserted at a
      border, so Ŝ would only see the false positives of the border candidates, not the clicks they remove
    - The first set of thresholds (start) is that of v4 for the conditions that v4 also has (same feature and
      direction), the others switched off; then TPE (multivariate) maximizes Ŝ on the training mixtures
    - Choice: the set of thresholds with the highest Ŝ
"""

import warnings
from typing import Callable

import optuna
import pandas as pd
from optuna.samplers import TPESampler
from optuna.trial import FrozenTrial, TrialState

from .threshold_score import CASES, v4_rules


# ====================================================================================================================
# Constants
# ====================================================================================================================

RANDOM_STATE = 42  # Seed of the sampler

# Conditions of each case: feature -> direction of its threshold (prefilter of 6.2, PARAMETER_OPTIMIZATION.md 3.1), the
# main condition first
RULE_CONDITIONS = {
    "broadband": {"bands": ">=", "r_med": ">=", "z_max": ">=", "isolation": ">="},
    "impulsive": {"z_max": ">=", "bands": ">=", "r_med": ">=", "isolation": "<=", "width_med": "<=", "width_max": "<=",
                  "misalign": "<="},
    "transient": {"isolation": ">=", "bands": ">=", "r_med": ">=", "z_max": ">=", "width_med": "<=", "width_max": "<=",
                  "misalign": "<="},
    "aligned": {"misalign": "<=", "bands": ">=", "z_max": ">=", "isolation": ">=", "width_max": ">="},
}
# Range of the threshold of each feature and direction: (low, high, log scale, integer); widths in s. Each range
# includes the value that switches the condition off (OFF_VALUE: low for >=, at most the minimum of the feature; high
# for <=, at least its maximum; in the candidates of C2 of the tuning set), and reaches the 99.5 % / 0.5 % quantile on
# the other side
RANGES = {
    ("bands", ">="): (1, 10, False, True),            # 1 to 10 bands
    ("r_med", ">="): (5.5, 250, True, False),         # Minimum 5.5 (= K): every candidate is above it
    ("z_max", ">="): (0.3, 150, True, False),         # Minimum 0.39; 99.5 %: 141
    ("isolation", ">="): (0.01, 100, True, False),    # Minimum 0.013; 99.5 %: 91
    ("isolation", "<="): (1, 2000, True, False),      # Maximum 1797
    ("width_med", "<="): (0.005, 0.11, False, False),  # 0.5 %: 6.2 ms; maximum 101 ms
    ("width_max", "<="): (0.005, 0.13, False, False),   # 0.5 %: 6.6 ms; maximum 126 ms
    ("width_max", ">="): (0.001, 0.09, False, False),   # Minimum 1.1 ms; 99.5 %: 84 ms
    ("misalign", "<="): (0, 5.5, False, False),       # Maximum 5.44
}
TIME_FEATURES = ["width_med", "width_max"]  # In s, shown in ms
OP_SYMBOL = {">=": "≥", "<=": "≤", ">": ">", "<": "<"}

# Searches
N_TRIALS = 500         # Sets of thresholds evaluated in each run (the start one included)
N_STARTUP_TRIALS = 50  # Random sets before TPE starts


# ====================================================================================================================
# Search space
# ====================================================================================================================

def param_name(case: str, feature: str) -> str:
    """Name of the threshold of a condition: <case>:<feature>"""
    return f"{case}:{feature}"


def conditions() -> list[tuple[str, str, str]]:
    """Every searched condition: (case, feature, direction)"""
    return [(case, feature, op) for case in CASES for feature, op in RULE_CONDITIONS[case].items()]


def border_rule() -> tuple:
    """Border rule (fixed, that of v4): (feature, operator, threshold)"""
    return v4_rules()[1]


def off_value(feature: str, op: str) -> float:
    """Threshold that switches a condition off (every candidate meets it)"""
    low, high, _, _ = RANGES[(feature, op)]
    return low if op == ">=" else high


def suggest_params(trial: optuna.Trial) -> dict:
    """Thresholds of a trial: <case>:<feature> -> threshold (widths in s)"""
    params = {}
    for case, feature, op in conditions():
        low, high, log, integer = RANGES[(feature, op)]
        name = param_name(case, feature)
        params[name] = (trial.suggest_int(name, low, high, log=log) if integer else
                        trial.suggest_float(name, low, high, log=log))
    return params


def trial_params(trial: FrozenTrial) -> dict:
    """Thresholds of an evaluated trial"""
    return {param_name(case, feature): trial.params[param_name(case, feature)] for case, feature, _ in conditions()}


def params_rules(params: dict) -> tuple[dict, tuple]:
    """
    Rules of a set of thresholds, in the format of threshold_score (v4_rules): case -> [(feature, op, threshold)], and
    the border rule (fixed, border_rule). The conditions switched off are left out.
    """
    rules = {case: [] for case in CASES}
    for case, feature, op in conditions():
        threshold = params[param_name(case, feature)]
        if threshold != off_value(feature, op):
            rules[case].append((feature, op, threshold))
    return rules, border_rule()


def start_params() -> dict:
    """
    First set of thresholds (start): the threshold of v4 of each condition that v4 also has (same feature and
    direction; > as >=, < as <=), clipped to its range; the other conditions switched off.
    """
    rules, _ = v4_rules()
    direction = {">": ">=", ">=": ">=", "<": "<=", "<=": "<="}
    v4 = {(case, feature): (direction[op], threshold)
          for case, conds in rules.items() for feature, op, threshold in conds}
    params = {}
    for case, feature, op in conditions():
        low, high, _, integer = RANGES[(feature, op)]
        v4_op, threshold = v4.get((case, feature), (None, None))
        value = min(max(threshold, low), high) if v4_op == op else off_value(feature, op)
        params[param_name(case, feature)] = int(value) if integer else float(value)
    return params


def format_params(params: dict) -> str:
    """Set of thresholds as text, one line per case (widths in ms; conditions switched off: off) and the border rule"""
    lines = []
    for case in CASES:
        items = []
        for c, feature, op in conditions():
            if c != case:
                continue
            value = params[param_name(case, feature)]
            if value == off_value(feature, op):
                text = "off"
            elif feature in TIME_FEATURES:
                text = f"{1000*value:.1f} ms"
            else:
                text = f"{value:.3g}"
            items.append(f"{feature} {OP_SYMBOL[op]} {text}")
        lines.append(f"{case}: {', '.join(items)}")
    feature, op, threshold = border_rule()
    lines.append(f"border (fixed): {feature} {OP_SYMBOL[op]} {threshold:g}")
    return "\n".join(lines)


# ====================================================================================================================
# Search
# ====================================================================================================================

def completed_trials(study: optuna.Study) -> list[FrozenTrial]:
    """Evaluated sets of thresholds of a study"""
    return study.get_trials(deepcopy=False, states=[TrialState.COMPLETE])


def run_search(evaluate: Callable[[dict], dict], storage: str, n_trials: int = N_TRIALS,
               n_startup_trials: int = N_STARTUP_TRIALS, seed: int = RANDOM_STATE,
               on_trial: Callable | None = None) -> dict:
    """
    Search of one run (a fold, or the whole tuning set) and choice of the best set of thresholds. The study is saved in
    storage (study "search"), so an interrupted run continues where it stopped.

    Parameters
    ----------
    evaluate: callable
        evaluate(params) -> dict with the metrics of threshold_score.estimated_score (S, Q, FP, detection,
        click_candidates) of the rules of params (params_rules) on the training mixtures of the run
    storage: str
        Optuna storage, e.g. "sqlite:///.../fold_1.db"
    n_trials: int
        Sets of thresholds evaluated (the start one included)
    n_startup_trials: int
        Random sets before TPE starts
    seed: int
        Seed of the sampler
    on_trial: callable or None
        on_trial(study, trial), called after each evaluated set (progress bar, log)

    Returns
    -------
    result: dict
        - best: FrozenTrial with the highest Ŝ
        - start: FrozenTrial of the start set (start_params)
        - trials: every evaluated set, list of FrozenTrial
    """
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with warnings.catch_warnings():  # multivariate TPE: ExperimentalWarning
        warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
        sampler = TPESampler(n_startup_trials=n_startup_trials, multivariate=True, seed=seed)
    study = optuna.create_study(study_name="search", storage=storage, direction="maximize", sampler=sampler,
                                load_if_exists=True)
    if not study.get_trials(deepcopy=False):  # First set: the start one
        study.enqueue_trial(start_params(), user_attrs={"start": True})

    def objective(trial):
        metrics = evaluate(suggest_params(trial))
        for name, value in metrics.items():
            trial.set_user_attr(name, value)
        return metrics["S"]

    remaining = n_trials - len(completed_trials(study))
    if remaining > 0:
        callbacks = [lambda s, t: on_trial(s, t)] if on_trial else None
        study.optimize(objective, n_trials=remaining, callbacks=callbacks)

    trials = completed_trials(study)
    start = next(t for t in trials if t.user_attrs.get("start"))
    best = max(trials, key=lambda t: (t.value, -t.number))  # Ties: the first one
    return dict(best=best, start=start, trials=trials)


def trials_table(trials: list[FrozenTrial]) -> pd.DataFrame:
    """
    One row per evaluated set of thresholds, in the order of evaluation: number of the trial, whether it is the start
    set, thresholds (<case>:<feature>, widths in s) and metrics
    """
    return pd.DataFrame([{"trial": t.number, "start": bool(t.user_attrs.get("start", False)), **trial_params(t),
                          **{name: value for name, value in t.user_attrs.items() if name != "start"}}
                         for t in trials])
