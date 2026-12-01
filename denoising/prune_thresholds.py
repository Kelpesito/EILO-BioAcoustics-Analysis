"""
prune_thresholds.py

BACKWARD PRUNING OF THE CONDITIONS OF THE CLICK RULES OF THE TRANSIENT REMOVAL FILTER (remove_noise)
--------------------------------------------------------------------------------------------------
Section 6.5 of parameter_optimization.ipynb (phase 3, backward pruning; PARAMETER_OPTIMIZATION.md 3.4). Starting from
the 23 conditions of the provisional optimization (structure of src/optimization/thresholds/threshold_search.py), each
step of the pruning:
    1. Optimization: Bayesian search of the thresholds of the current structure, with the nested cross-validation of
       search_thresholds.py (same Ŝ, protocol and folds): runs fold_1 ... fold_5 (search on the training mixtures of the
       fold, best set evaluated on its validation mixtures) and all (whole tuning set), one after the other. The first
       set of thresholds of each run is the best set of the same run in the previous step without the removed condition
       (step 0: the start set of search_thresholds.py)
    2. Importance (src/optimization/thresholds/threshold_importance.py): ablation of each condition, ΔŜ = Ŝ without −
       Ŝ with, on the training mixtures of each run and on the validation mixtures of each fold (with the best set of
       thresholds of the fold)
    3. Pruning: the removable condition with the highest ΔŜ is removed (criterion --importance, default: mean over the
       folds of ΔŜ on validation; ties: ΔŜ of the other criterion, then the lowest strictness). The main condition of a
       case (bands of broadband, z_max of impulsive, isolation of transient, misalign of aligned) is only removable when
       it is the last condition of its case, and then the case is removed
until a single condition remains (23 structures). Choice (1-SE rule, paired): the best structure is the one with the
highest mean Ŝ on validation over the folds; each structure is compared with it fold by fold (d_k = Ŝ_k − Ŝ_k of the
best, on the same validation mixtures, so the different difficulty of the folds cancels out), and the chosen one is the
structure with the fewest conditions with mean(d) + SE(d) >= 0 (SE: SD over the folds / sqrt(5)); its final thresholds
are the best set of its run all (search on the whole tuning set).

The filter is not run: each set of thresholds is evaluated with Ŝ (src/optimization/thresholds/threshold_score.py), from
the candidates of C2 and the full run of C2, as in search_thresholds.py. The searches are kept in memory (not in an
Optuna database): an interrupted execution continues from the last finished run.

Requires:
    denoising/results/optimization/features/C2/tune.csv
        Candidate table of C2 on the tuning set (get_features.py -c C2 -s tune)
    denoising/results/experiments/C2/experiment_1.csv
        Full run of C2 (run_experiment.py -e 1 -c C2)
    denoising/splits/{clean, artifact}_split.csv, denoising/splits/cv_{clean, artifact}_folds.csv
        Tuning/test split and folds of the cross-validation (get_splits.py)

Generates:
    denoising/results/optimization/thresholds/pruning/
        settings.json           Settings of the execution (trials, startup, seed, importance, λ): a later execution
                                with other settings stops (delete the folder to start again)
        step_<nn>/              One folder per step (nn: 00, 01, ...; step nn has 23 − nn conditions)
            <run>_trials.csv    One row per evaluated set of thresholds: trial, start, thresholds (<case>:<feature>,
                                widths in s), Ŝ, Q̂, FP̂, detection and number of click candidates
            <run>.json          Summary of the run: start and best set of thresholds, Ŝ of the best, start and v4 sets
                                (training and, in the folds, validation) and importance of each condition (training
                                and, in the folds, validation). A run with its .json is skipped
            importance.csv      Importance of each condition over the runs (aggregate_importance)
            step.json           Structure of the step and condition removed after it
        pruning.csv             One row per step: structure, removed condition, Ŝ (Q̂, FP̂, detection) of the run all,
                                mean over the folds on training, mean, SD and SE over the folds on validation, Ŝ of each
                                fold on validation, the same for v4 (C2) and the difference with it, and (at the end)
                                the difference with the best step (mean and SE over the folds) and whether it is within
                                1 SE
        selection.json          Choice with the 1-SE rule: best and chosen step, structure and final thresholds (run
                                all) of the chosen one
        prune.log               Log of the execution, identical to the terminal (appended)

Execution:
    python denoising/prune_thresholds.py [--trials <n>] [--startup <n>] [--seed <n>] [--importance <criterion>]
        --trials: sets of thresholds evaluated per run and step, the start one included (default: 500)
        --startup: random sets before TPE starts (default: 50)
        --seed: seed of the sampler (default: 42)
        --importance: criterion of the removed condition: validation or all (default: validation)
"""


import argparse
import json
import time

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from search_thresholds import (CANDIDATES_FILE, CONFIG, FULL_RUN_FILE, RUNS, THRESHOLDS_PATH, format_metrics, indent,
                               n_mixtures, set_inputs)
from search_thresholds import get_logger as thresholds_logger
from src.evaluation import evaluation as ev
from src.optimization.candidates import candidate_search as cs
from src.optimization.splits import N_CV_FOLDS, load_cv_folds, split_results
from src.optimization.thresholds import threshold_importance as ti
from src.optimization.thresholds import threshold_score as ts
from src.optimization.thresholds import threshold_search as tsearch


# Paths
PRUNING_PATH = THRESHOLDS_PATH / "pruning"  # denoising/results/optimization/thresholds/pruning
RUN_NAMES = [f"fold_{r}" for r in RUNS[:-1]] + ["all"]
FOLDS = RUN_NAMES[:-1]


# ====================================================================================================================
# Helpers
# ====================================================================================================================

def step_path(step: int):
    """Folder of a step of the pruning"""
    return PRUNING_PATH / f"step_{step:02d}"


def get_logger():
    """Logger of the execution (terminal + pruning/prune.log), as search_thresholds.py"""
    PRUNING_PATH.mkdir(parents=True, exist_ok=True)
    return thresholds_logger("pruning/prune")


def check_settings(settings: dict) -> None:
    """Saves the settings of the execution, or checks that they are those of the previous executions"""
    file = PRUNING_PATH / "settings.json"
    if file.exists():
        previous = json.loads(file.read_text(encoding="utf-8"))
        if previous != settings:
            raise RuntimeError(f"The results in {PRUNING_PATH} were obtained with other settings ({previous}, now "
                               f"{settings}): use the same ones, or delete the folder to start again")
    else:
        file.write_text(json.dumps(settings, indent=2), encoding="utf-8")


def read_json(file) -> dict:
    return json.loads(file.read_text(encoding="utf-8"))


def to_json(obj) -> str:
    """JSON of a summary (numpy scalars converted)"""
    return json.dumps(obj, indent=2, default=lambda o: o.item() if isinstance(o, np.generic) else str(o))


# ====================================================================================================================
# One run
# ====================================================================================================================

def importance_records(inputs: dict | None, params: dict) -> list[dict] | None:
    """Importance of each condition (threshold_importance.condition_importance) as a list of rows (None without
    inputs)"""
    return None if inputs is None else ti.condition_importance(inputs, params).to_dict("records")


def scores(inputs: dict, best: dict, start: dict) -> dict:
    """Ŝ of the best, start and v4 sets of thresholds on a set"""
    return {"best": ts.estimated_score(inputs, *tsearch.params_rules(best)),
            "start": ts.estimated_score(inputs, *tsearch.params_rules(start)),
            "v4": ts.estimated_score(inputs, *ts.v4_rules())}


def search_run(step: int, run: str, train: dict, validation: dict | None, start: dict, n_trials: int, n_startup: int,
               seed: int) -> tuple[dict, pd.DataFrame]:
    """
    Search of the thresholds of one run in one step (in memory), best set, Ŝ of the best, start and v4 sets and
    importance of each condition of the best set.

    Parameters
    ----------
    step: int
        Step of the pruning
    run: str
        fold_1 ... fold_5 or all
    train, validation: dict
        Inputs of Ŝ (threshold_score.score_inputs) of the training and validation mixtures of the run (validation: None
        in the run all)
    start: dict
        First set of thresholds (its keys: the structure of the search)
    n_trials, n_startup, seed: int
        Sets of thresholds evaluated, random sets before TPE starts and seed of the sampler

    Returns
    -------
    summary: dict
        Content of <run>.json
    trials: pd.DataFrame
        Content of <run>_trials.csv
    """
    t0 = time.time()
    result = tsearch.run_search(lambda p: ts.estimated_score(train, *tsearch.params_rules(p)), None,
                                n_trials=n_trials, n_startup_trials=n_startup, seed=seed, start=start)
    best = result["best"]
    params = tsearch.trial_params(best)
    summary = {
        "step": step, "run": run, "config": CONFIG, "lam": ts.LAM, "n_trials": len(result["trials"]),
        "structure": [list(c) for c in tsearch.structure_of(params)],
        "start_params": start,
        "best": {"trial": best.number, "start": bool(best.user_attrs.get("start", False)), "params": params},
        "train": scores(train, params, start),
        "validation": None if validation is None else scores(validation, params, start),
        "importance": {"train": importance_records(train, params),
                       "validation": importance_records(validation, params)},
        "minutes": (time.time() - t0) / 60,
    }
    return summary, tsearch.trials_table(result["trials"])


# ====================================================================================================================
# Steps
# ====================================================================================================================

def start_sets(step: int, previous: dict | None, removed: str | None) -> dict:
    """First set of thresholds of each run: step 0, the start set of search_thresholds.py; then, the best set of the
    same run in the previous step without the removed condition"""
    if step == 0:
        return {run: tsearch.start_params() for run in RUN_NAMES}
    case, feature = removed.split(":")
    return {run: ti.remove_condition(previous[run]["best"]["params"], case, feature) for run in RUN_NAMES}


def run_step(step: int, starts: dict, inputs: dict, args, logger) -> dict:
    """Runs of one step (those without their .json), one after the other; returns run -> summary"""
    path = step_path(step)
    path.mkdir(parents=True, exist_ok=True)
    for run in tqdm(RUN_NAMES, desc=f"Step {step:02d} (runs)", position=1, leave=False):
        if (path / f"{run}.json").exists():
            logger.info(f"[step {step:02d}] run {run} already finished ({run}.json): skipped")
            continue
        summary, trials = search_run(step, run, *inputs[run], starts[run], args.trials, args.startup, args.seed)
        trials.to_csv(path / f"{run}_trials.csv", index=False)
        (path / f"{run}.json").write_text(to_json(summary), encoding="utf-8")
        train, validation = summary["train"], summary["validation"]
        text = (f"[step {step:02d}] run {run} ({summary['minutes']:.1f} min): training "
                f"{format_metrics(train['best'], train['v4'])}")
        if validation is not None:
            text += (f"; validation Ŝ {validation['best']['S']:.4f} "
                     f"(Δ vs v4 {validation['best']['S'] - validation['v4']['S']:+.4f})")
        logger.info(text)
    return {run: read_json(path / f"{run}.json") for run in RUN_NAMES}


def step_importance(summaries: dict) -> pd.DataFrame:
    """Importance of each condition over the runs of a step (threshold_importance.aggregate_importance)"""
    tables = {run: {part: None if s["importance"][part] is None else pd.DataFrame(s["importance"][part])
                    for part in ("train", "validation")} for run, s in summaries.items()}
    return ti.aggregate_importance(tables, FOLDS)


def step_row(step: int, structure: list, summaries: dict, removed: str | None) -> dict:
    """Row of pruning.csv of a step"""
    row = {"step": step, "n_conditions": len(structure),
           "n_cases": len({case for case, _, _ in structure}), "structure": ti.structure_text(structure),
           "removed": removed}
    for name, value in summaries["all"]["train"]["best"].items():
        row[f"{name}_all"] = value
    for who in ("best", "v4"):
        suffix = "" if who == "best" else "_v4"
        row[f"S_train_mean{suffix}"] = np.mean([summaries[run]["train"][who]["S"] for run in FOLDS])
        val = {run: {m: summaries[run]["validation"][who][m] for m in ("S", "Q", "FP")} for run in FOLDS}
        s_val = np.array([val[run]["S"] for run in FOLDS])
        row[f"S_val_mean{suffix}"] = s_val.mean()
        row[f"S_val_sd{suffix}"] = s_val.std(ddof=1)
        row[f"S_val_se{suffix}"] = s_val.std(ddof=1) / np.sqrt(len(FOLDS))
        row[f"Q_val_mean{suffix}"] = np.mean([val[run]["Q"] for run in FOLDS])
        row[f"FP_val_mean{suffix}"] = np.mean([val[run]["FP"] for run in FOLDS])
        for run in FOLDS:
            row[f"S_val_{run}{suffix}"] = val[run]["S"]
    diff = np.array([row[f"S_val_{run}"] - row[f"S_val_{run}_v4"] for run in FOLDS])
    row["dS_val_vs_v4_mean"] = diff.mean()
    row["dS_val_vs_v4_se"] = diff.std(ddof=1) / np.sqrt(len(FOLDS))
    return row


def log_importance(step: int, importance: pd.DataFrame, criterion: str, logger) -> None:
    """Importance of each condition of a step, sorted by the criterion"""
    column = "dS_val" if criterion == "validation" else "dS_all"
    table = importance.sort_values(column, ascending=False)[
        ["removable", "dS_val", "dS_val_sd", "dS_all", "dQ_all", "dFP_all", "strictness_mean"]]
    logger.info(f"[step {step:02d}] importance (ablation, Δ = without − with; sorted by {column}):\n"
                + table.round(4).to_string())


# ====================================================================================================================
# Main
# ====================================================================================================================

def main():
    parser = argparse.ArgumentParser(description="Backward pruning of the conditions of the click rules (phase 3), "
                                                 "with a nested cross-validation and Ŝ")
    parser.add_argument("--trials", type=int, default=tsearch.N_TRIALS,
                        help=f"Sets of thresholds evaluated per run and step (default: {tsearch.N_TRIALS})")
    parser.add_argument("--startup", type=int, default=tsearch.N_STARTUP_TRIALS,
                        help=f"Random sets before TPE starts (default: {tsearch.N_STARTUP_TRIALS})")
    parser.add_argument("--seed", type=int, default=tsearch.RANDOM_STATE, help="Seed of the sampler (default: 42)")
    parser.add_argument("--importance", choices=ti.CRITERIA, default=ti.DEFAULT_CRITERION,
                        help="Criterion of the removed condition: mean ΔŜ on validation over the folds, or ΔŜ on the "
                             f"whole tuning set (default: {ti.DEFAULT_CRITERION})")
    args = parser.parse_args()

    logger = get_logger()
    settings = {"trials": args.trials, "startup": args.startup, "seed": args.seed, "importance": args.importance,
                "lam": ts.LAM, "config": CONFIG}
    logger.info(f"=== Backward pruning of the conditions of the click rules (Ŝ, λ = {ts.LAM}) ===")
    logger.info(f"{args.trials} sets of thresholds per run and step ({args.startup} random); seed {args.seed}; "
                f"criterion of the removed condition: {args.importance}")
    check_settings(settings)

    for file in (CANDIDATES_FILE, ev.RESULTS_DIR / FULL_RUN_FILE):
        if not file.exists():
            raise FileNotFoundError(f"{file} not found (run get_features.py -c {CONFIG} -s tune and "
                                    f"run_experiment.py -e 1 -c {CONFIG})")
    logger.info(f"Reading the candidates ({CANDIDATES_FILE.name}), the full run ({FULL_RUN_FILE}) and the folds...")
    candidates = pd.read_csv(CANDIDATES_FILE, low_memory=False)
    results = split_results(ev.read_results(FULL_RUN_FILE))["tune"]
    clean_folds, artifact_folds = load_cv_folds()
    inputs = {"all": (set_inputs(candidates, results), None)}
    for fold in range(1, N_CV_FOLDS + 1):
        (ct, cv), (rt, rv) = (cs.fold_sets(df, clean_folds, artifact_folds, fold) for df in (candidates, results))
        inputs[f"fold_{fold}"] = (set_inputs(ct, rt), set_inputs(cv, rv))
    logger.info(f"Tuning set: {n_mixtures(inputs['all'][0])}")

    structure = tsearch.conditions()
    previous, removed, rows = None, None, []
    steps_bar = tqdm(total=len(structure), desc="Pruning (steps)", position=0)
    step = 0
    while True:
        logger.info(f"=== Step {step:02d}: {len(structure)} conditions: {ti.structure_text(structure)} ===")
        summaries = run_step(step, start_sets(step, previous, removed), inputs, args, logger)
        if any(s["structure"] != [list(c) for c in structure] for s in summaries.values()):
            raise RuntimeError(f"The runs of {step_path(step)} have another structure: delete the folder")
        importance = step_importance(summaries)
        importance.to_csv(step_path(step) / "importance.csv")
        log_importance(step, importance, args.importance, logger)

        removed = None if len(structure) == 1 else ti.choose_removal(importance, args.importance)
        rows.append(step_row(step, structure, summaries, removed))
        (step_path(step) / "step.json").write_text(to_json({
            "step": step, "structure": [list(c) for c in structure], "removed": removed,
            "importance_criterion": args.importance,
            "removed_importance": None if removed is None else importance.loc[removed, [
                "dS_val", "dS_val_sd", "dS_all", "dQ_all", "dFP_all", "strictness_mean"]].to_dict()}),
            encoding="utf-8")
        pd.DataFrame(rows).to_csv(PRUNING_PATH / "pruning.csv", index=False)
        row = rows[-1]
        logger.info(f"[step {step:02d}] Ŝ all {row['S_all']:.4f}; validation {row['S_val_mean']:.4f} ± "
                    f"{row['S_val_se']:.4f} (SE; v4 {row['S_val_mean_v4']:.4f}, Δ {row['dS_val_vs_v4_mean']:+.4f} "
                    f"± {row['dS_val_vs_v4_se']:.4f})")
        steps_bar.update(1)
        if removed is None:
            break
        logger.info(f"[step {step:02d}] removed: {removed}")
        case, feature = removed.split(":")
        structure = [c for c in structure if c[:2] != (case, feature)]
        previous, step = summaries, step + 1
    steps_bar.close()

    # Choice: 1-SE rule on Ŝ on validation, with the differences with the best step fold by fold
    steps = pd.DataFrame(rows)
    choice, paired = ti.one_se_choice(steps, FOLDS)
    steps = steps.join(paired, on="step")
    steps.to_csv(PRUNING_PATH / "pruning.csv", index=False)
    chosen = read_json(step_path(choice["chosen_step"]) / "all.json")
    chosen_row = steps.set_index("step").loc[choice["chosen_step"]]
    selection = {**choice, "n_conditions": int(chosen_row["n_conditions"]), "structure": chosen["structure"],
                 "params": chosen["best"]["params"], "all": chosen["train"]["best"],
                 "validation": {"S_mean": float(chosen_row["S_val_mean"]), "S_se": float(chosen_row["S_val_se"])},
                 "settings": settings}
    (PRUNING_PATH / "selection.json").write_text(to_json(selection), encoding="utf-8")
    logger.info(f"=== Choice (1-SE rule, paired): best validation Ŝ {choice['best_S_val_mean']:.4f} "
                f"(step {choice['best_step']:02d}) ===")
    logger.info("Difference of each step with the best one on validation (mean ± SE over the folds):\n"
                + steps.set_index("step")[["n_conditions", "S_val_mean", "dS_val_vs_best_mean", "dS_val_vs_best_se",
                                           "within_1se"]].round(4).to_string())
    logger.info(f"Chosen: step {choice['chosen_step']:02d}, {selection['n_conditions']} conditions; validation Ŝ "
                f"{chosen_row['S_val_mean']:.4f} (Δ vs best {choice['chosen_dS_val_vs_best_mean']:+.4f} ± "
                f"{choice['chosen_dS_val_vs_best_se']:.4f}); whole tuning set "
                f"{format_metrics(chosen['train']['best'])}")
    logger.info("Final thresholds (run all):" + indent(tsearch.format_params(chosen["best"]["params"])))
    logger.info(f"Results in {PRUNING_PATH}")
    for handler in logger.handlers:
        handler.close()


if __name__ == "__main__":
    main()
