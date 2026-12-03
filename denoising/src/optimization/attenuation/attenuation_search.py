"""
attenuation_search.py

Protocol of the Bayesian search of the parameters of the attenuation (phase 4 of parameter_optimization.ipynb, section
7; PARAMETER_OPTIMIZATION.md 4): search space, the search with Optuna (TPE) and the choice of the best configuration.
Used by search_attenuation.py, which runs it on each fold of the nested cross-validation and on the whole tuning set
(the folds are those of phase 1, fold_sets of candidate_search.py).

The filter is run outside this module (search_attenuation.py, a script): the search receives a function
evaluate(params) -> scores.

Protocol (one run = one fold, or the whole tuning set):
    - The candidates, features and click rules are those of C3 and do not change; only G_FAC, GAIN_SMOOTH and LOCAL_BG
      are searched
    - Each configuration is a run of experiment 1 (remove_noise on every training mixture of the run and on its controls)
      and its score S (attenuation_score.py)
    - The first configuration is that of C3 (the default constants of remove_noise), then TPE (multivariate) maximizes S
    - Choice: the configuration with the highest S (in the run all: C4)
"""

import warnings
from typing import Callable

import optuna
import pandas as pd
from optuna.samplers import TPESampler
from optuna.trial import FrozenTrial, TrialState

from ...algorithm import remove_noise_legacy as rn


# ====================================================================================================================
# Constants
# ====================================================================================================================

RANDOM_STATE = 42  # Seed of the sampler

# Search space: parameter -> (low, high, log scale)
SEARCH_SPACE = {
    "G_FAC": (0, 5, False),          # Times the reference (0: the events are removed; ~K: almost no attenuation)
    "GAIN_SMOOTH": (0, 0.05, False),  # s (0: no smoothing of the gain)
    "LOCAL_BG": (0, 0.5, False),      # s (0: the reference of the detection, no immediate background)
}
DEFAULTS = {name: getattr(rn, name) for name in SEARCH_SPACE}  # Attenuation of C3, taken when the module is imported
TIME_PARAMS = ["GAIN_SMOOTH", "LOCAL_BG"]  # In s, shown in ms

N_TRIALS = 100         # Configurations evaluated in each run (that of C3 included)
N_STARTUP_TRIALS = 10  # Configurations before TPE starts (that of C3 + random ones)


# ====================================================================================================================
# Search space
# ====================================================================================================================

def suggest_params(trial: optuna.Trial) -> dict:
    """Configuration of a trial: values of the constants of remove_noise of the attenuation"""
    return {name: trial.suggest_float(name, low, high, log=log) for name, (low, high, log) in SEARCH_SPACE.items()}


def trial_params(trial: FrozenTrial) -> dict:
    """Configuration of an evaluated trial"""
    return {name: trial.params[name] for name in SEARCH_SPACE}


def default_params() -> dict:
    """Attenuation of C3 (default constants of remove_noise)"""
    return dict(DEFAULTS)


def format_params(params: dict) -> str:
    """Configuration as text (times in ms), for the logs"""
    return ", ".join(f"{name} = {1000*value:.1f} ms" if name in TIME_PARAMS else f"{name} = {value:.2f}"
                     for name, value in params.items())


# ====================================================================================================================
# Search
# ====================================================================================================================

def completed_trials(study: optuna.Study) -> list[FrozenTrial]:
    """Evaluated configurations of a study"""
    return study.get_trials(deepcopy=False, states=[TrialState.COMPLETE])


def run_search(evaluate: Callable[[dict], dict], storage: str, n_trials: int = N_TRIALS,
               n_startup_trials: int = N_STARTUP_TRIALS, seed: int = RANDOM_STATE,
               on_trial: Callable | None = None) -> dict:
    """
    Search of one run (a fold, or the whole tuning set) and choice of the best configuration. The study is saved in
    storage (study "search"), so an interrupted run continues where it stopped.

    Parameters
    ----------
    evaluate: callable
        evaluate(params) -> dict with the scores of attenuation_score.experiment_score (S, Q, FP, ...): runs experiment 1
        on the training mixtures of the run with the constants of C3 and params
    storage: str
        Optuna storage, e.g. "sqlite:///.../fold_1.db"
    n_trials: int
        Configurations evaluated (that of C3 included)
    n_startup_trials: int
        Configurations before TPE starts (that of C3 included)
    seed: int
        Seed of the sampler
    on_trial: callable or None
        on_trial(study, trial), called after each evaluated configuration (progress bar, log)

    Returns
    -------
    result: dict
        - best: FrozenTrial of the configuration with the highest S (C4 in the run all)
        - c3: FrozenTrial of the attenuation of C3
        - trials: every evaluated configuration, list of FrozenTrial
    """
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with warnings.catch_warnings():  # multivariate TPE: ExperimentalWarning
        warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
        sampler = TPESampler(n_startup_trials=n_startup_trials, multivariate=True, seed=seed)
    study = optuna.create_study(study_name="search", storage=storage, direction="maximize", sampler=sampler,
                                load_if_exists=True)
    if not study.get_trials(deepcopy=False):  # First configuration: the attenuation of C3
        study.enqueue_trial(default_params(), user_attrs={"C3": True})

    def objective(trial):
        scores = evaluate(suggest_params(trial))
        for name, value in scores.items():
            trial.set_user_attr(name, value)
        return scores["S"]

    remaining = n_trials - len(completed_trials(study))
    if remaining > 0:
        callbacks = [lambda s, t: on_trial(s, t)] if on_trial else None
        study.optimize(objective, n_trials=remaining, callbacks=callbacks)

    trials = completed_trials(study)
    c3 = next(t for t in trials if t.user_attrs.get("C3"))
    best = max(trials, key=lambda t: (t.value, -t.number))  # Ties: the first one
    return dict(best=best, c3=c3, trials=trials)


def trials_table(trials: list[FrozenTrial]) -> pd.DataFrame:
    """
    One row per evaluated configuration, in the order of evaluation: number of the trial, whether it is the attenuation
    of C3, configuration and scores
    """
    return pd.DataFrame([{"trial": t.number, "C3": bool(t.user_attrs.get("C3", False)), **trial_params(t),
                          **{name: value for name, value in t.user_attrs.items() if name != "C3"}}
                         for t in trials])
