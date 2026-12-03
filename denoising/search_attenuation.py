"""
search_attenuation.py

BAYESIAN SEARCH OF THE PARAMETERS OF THE ATTENUATION OF THE TRANSIENT REMOVAL FILTER (remove_noise)
-------------------------------------------------------------------------------------------------
Section 7 of parameter_optimization.ipynb (phase 4, attenuation) with a nested cross-validation: G_FAC, GAIN_SMOOTH and
LOCAL_BG are searched to maximize the score S, with the rest of the constants of C3. The protocol of
src/optimization/attenuation/attenuation_search.py (attenuation of C3 + TPE, choice of the configuration with the
highest S) is run
    - on each of the N_CV_FOLDS = 5 folds of the tuning set (runs fold_1 ... fold_5): search on the training mixtures of
      the fold, and its best configuration (and C3) evaluated on the validation mixtures of the fold
    - on the whole tuning set (run all): its best configuration is C4
The folds are those of phase 1 (fold_sets of candidate_search.py). Each configuration evaluated is a run of experiment 1
on the training mixtures of the run and on their controls (each one rebuilt and processed with remove_noise, as
run_experiment.py, in parallel: one worker process per CPU core by default) and its score S
(src/optimization/attenuation/attenuation_score.py). The mixtures and the scores of C3 are those of its full run: the
first configuration of each run (that of C3) must give the same S.

Requires:
    denoising/results/experiments/C3/experiment_1.csv
        Full run of C3 (run_experiment.py -e 1 -c C3): mixtures of experiment 1 and scores of C3
    denoising/audio/{id}.wav
        The 38 clean signals and the 32 fragments the artifacts are cut from
    denoising/results/optimization/candidates/search/all.json, .../features/search/{width, isolation, impulsiveness}/
    all.json, .../thresholds/grid/all.json
        C3 (search_candidates.py, search_features.py, grid_thresholds.py)
    denoising/splits/{clean, artifact}_split.csv, denoising/splits/cv_{clean, artifact}_folds.csv
        Tuning/test split and folds of the cross-validation (get_splits.py)

Generates:
    denoising/results/optimization/attenuation/
        <run>.db           Optuna study of the run (SQLite): an interrupted run continues where it stopped when it is
                            launched again
        <run>_trials.csv    One row per evaluated configuration: trial, C3 (attenuation of C3), configuration, S, Q, FP,
                            detection, Q_<s> (quality at each SNR), err_loc_<s> (median local RMS error of the detected
                            artifacts at each SNR), nmse_false (median NMSE out of the zone of the mixtures with false
                            positives) and nmse_controls (median NMSE of the controls)
        <run>.json          Summary of the run: best configuration (C4 in the run all) and the scores of the best
                            configuration and of C3 (training and, in the folds, validation). A run with its .json is
                            skipped
        <runs>.log          Log of the execution, identical to the terminal (appended when the same runs are launched
                            again)
        summary.csv         One row per finished run (rebuilt from the .json after each run)

Execution:
    python denoising/search_attenuation.py [--runs <run> ...] [--trials <n>] [--startup <n>] [-p <processes>]
                                           [--seed <n>]
        --runs: folds 1-5 and/or all (whole tuning set) (default: 1 2 3 4 5 all). The runs are independent: they can
                be launched in separate jobs at the same time
        --trials: configurations evaluated per run, that of C3 included (default: 100)
        --startup: configurations before TPE starts, that of C3 included (default: 10)
        -p, --processes: number of worker processes (default: as many as CPU cores)
        --seed: seed of the sampler (default: 42)
"""


import argparse
import json
import logging
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from get_features import FEATURES_PATH
from run_experiment import load_artifacts, load_clean_signals
from src.algorithm import remove_noise_legacy as rn
from src.evaluation import evaluation as ev
from src.optimization.attenuation import attenuation_score as asc
from src.optimization.attenuation import attenuation_search as asearch
from src.optimization.candidates import candidate_search as cs
from src.optimization.configs import configuration
from src.optimization.splits import N_CV_FOLDS, load_cv_folds, split_results


# Paths
ATTENUATION_PATH = FEATURES_PATH.parent / "attenuation"  # denoising/results/optimization/attenuation
CONFIG = "C3"                                             # Configuration of the rest of the constants
FULL_RUN_FILE = ev.experiment_file(1, CONFIG)             # run_experiment.py -e 1 -c C3 (in ev.RESULTS_DIR)

RUNS = [str(k) for k in range(1, N_CV_FOLDS + 1)] + ["all"]
ID_COLUMNS = ["id", "clean_id", "art_id", "k0", "snr_db"]  # Columns of a mixture needed by process_mixture


# ====================================================================================================================
# Experiment 1 (worker processes)
# ====================================================================================================================

def experiment_rows(results: pd.DataFrame) -> list[dict]:
    """
    Mixtures (and controls) of a set as rows of process_mixture (types of get_mixes_1 of run_experiment.py: art_id and
    k0 integers, snr_db number; controls: art_id = snr_db = "Control"), from the rows of experiment_1.csv
    """
    rows = []
    for row in results[ID_COLUMNS].to_dict("records"):
        if str(row["art_id"]) == "Control":
            row.update(clean_id=int(row["clean_id"]), art_id="Control", k0=None, snr_db="Control")
        else:
            row.update(clean_id=int(row["clean_id"]), art_id=int(row["art_id"]), k0=int(row["k0"]),
                       snr_db=float(row["snr_db"]))
        rows.append(row)
    return rows


def run_experiment_rows(rows: list[dict], clean_dict: dict, artifact_dict: dict, processes: int | None = None,
                        position: int = 0, leave: bool = True) -> pd.DataFrame:
    """
    Experiment 1 on the mixtures of rows (evaluation.process_mixture: rebuilt, processed with remove_noise and
    evaluated), in parallel, with the current constants of remove_noise (copied to the workers by
    evaluation.init_worker). Same as evaluation.run_experiment, without saving the results.

    Parameters
    ----------
    rows: list of dict
        Mixtures and controls (experiment_rows)
    clean_dict, artifact_dict: dict
        Clean signals (clean_id -> {"signal", "id", "label"}) and artifacts (art_id -> signal)
    processes: int or None
        Number of worker processes (None -> as many as CPU cores)
    position, leave: int, bool
        Line of the progress bar of the mixtures and whether it is kept when it ends

    Returns
    -------
    results: pd.DataFrame
        One row per mixture (format of experiment_1.csv), in the order of rows
    """
    params = {"remove_noise": ev.constants(rn), "evaluation": ev.constants(ev)}
    with Pool(processes, initializer=ev.init_worker, initargs=(clean_dict, artifact_dict, params)) as pool:
        results = list(tqdm(pool.imap(ev.process_mixture, rows, chunksize=ev.CHUNKSIZE), total=len(rows),
                            desc="Mixtures", position=position, leave=leave))
    return pd.DataFrame(results)


def make_evaluate(rows: list[dict], c3: dict, clean_dict: dict, artifact_dict: dict, processes: int | None):
    """evaluate(params) -> scores of experiment 1 on the mixtures of rows with the constants of C3 and params"""
    def evaluate(params):
        with cs.remove_noise_params({**c3, **params}):
            results = run_experiment_rows(rows, clean_dict, artifact_dict, processes, position=2, leave=False)
        return asc.experiment_score(results)
    return evaluate


# ====================================================================================================================
# Helpers
# ====================================================================================================================

class TqdmHandler(logging.Handler):
    """Logging handler that writes with tqdm.write, so the messages do not break the progress bars"""

    def emit(self, record):
        tqdm.write(self.format(record))


def get_logger(name: str) -> logging.Logger:
    """Logger of the execution: the same messages, with the same format, to the terminal and to <name>.log"""
    ATTENUATION_PATH.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"search_attenuation.{name}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s  %(message)s", "%Y-%m-%d %H:%M:%S")
    for handler in (logging.FileHandler(ATTENUATION_PATH / f"{name}.log", encoding="utf-8"), TqdmHandler()):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def n_mixtures(results: pd.DataFrame) -> str:
    """Number of mixtures, clean signals, artifacts and controls of a set, as text"""
    is_control = results["art_id"].astype(str) == "Control"
    mix = results[~is_control]
    return (f"{len(mix)} mixtures ({mix['clean_id'].nunique()} signals x {mix['art_id'].nunique()} artifacts) + "
            f"{int(is_control.sum())} controls")


def format_metrics(metrics: dict, reference: dict | None = None) -> str:
    """S, Q, FP and detection as text; with reference, also the difference of S with it"""
    text = (f"S = {metrics['S']:.4f} (Q {metrics['Q']:.4f}, FP {metrics['FP']:.4f}, detection "
            f"{metrics['detection']:.3f})")
    if reference is not None:
        text += f"  (Δ vs C3 {metrics['S'] - reference['S']:+.4f})"
    return text


def write_summary() -> pd.DataFrame:
    """summary.csv: one row per finished run (from the .json of the runs)"""
    rows = []
    for run in ["fold_" + r for r in RUNS[:-1]] + ["all"]:
        file = ATTENUATION_PATH / f"{run}.json"
        if not file.exists():
            continue
        s = json.loads(file.read_text(encoding="utf-8"))
        row = {"run": run, "best_trial": s["best"]["trial"], **s["best"]["params"]}
        for part in ("train", "validation"):
            for who in ("best", "C3"):
                metrics = s[part][who] if s.get(part) else {}
                row.update({f"{part}_{who}_{name}": value for name, value in metrics.items()})
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(ATTENUATION_PATH / "summary.csv", index=False)
    return summary


def log_cv_summary(summary: pd.DataFrame, logger: logging.Logger) -> None:
    """Validation of the folds: best configuration of each fold and best − C3 (mean ± SD and SE over the folds)"""
    if summary.empty or "validation_best_S" not in summary:
        return
    folds = summary[summary["run"].str.startswith("fold_")].dropna(subset=["validation_best_S"])
    if folds.empty:
        return
    logger.info(f"=== Cross-validation: {len(folds)} of {N_CV_FOLDS} folds finished ===")
    params = folds.set_index("run")[list(asearch.SEARCH_SPACE)].copy()
    for name in asearch.TIME_PARAMS:
        params[name] = 1000*params[name]  # ms
    logger.info("Best configuration of each fold (times in ms):\n" + params.round(2).to_string())
    for part in ("train", "validation"):
        d = folds[f"{part}_best_S"] - folds[f"{part}_C3_S"]
        se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan
        logger.info(f"{part.capitalize()} S, best − C3: {d.mean():+.4f} ± {d.std(ddof=1):.4f} (mean ± SD over the "
                    f"folds; SE {se:.4f})")


# ====================================================================================================================
# One run
# ====================================================================================================================

def run_one(run: str, train: pd.DataFrame, validation: pd.DataFrame | None, c3: dict, clean_dict: dict,
            artifact_dict: dict, args, runs_bar: tqdm, logger: logging.Logger) -> None:
    """Search, choice and validation of one run (a fold or the whole tuning set); saves <run>_trials.csv and <run>.json"""
    t0 = time.time()
    logger.info(f"=== Run {run} ===")
    logger.info(f"Training: {n_mixtures(train)}")
    if validation is not None:
        logger.info(f"Validation: {n_mixtures(validation)}")
    c3_train = asc.experiment_score(train)  # Full run of C3
    logger.info(f"C3 (training, full run): {format_metrics(c3_train)}")

    bar = tqdm(total=args.trials, desc="Configurations", position=1, leave=False)
    state = {"best": None}

    def on_trial(study, trial):
        m = trial.user_attrs
        seconds = trial.duration.total_seconds() if trial.duration else float("nan")
        label = "C3" if m.get("C3") else asearch.format_params(asearch.trial_params(trial))
        logger.info(f"[{run} {trial.number + 1:3d}] {format_metrics(m, c3_train)} | {label} | {seconds:.0f} s")
        if state["best"] is None or m["S"] > state["best"]:
            state["best"] = m["S"]
        bar.set_postfix_str(f"best S {state['best']:.4f}")
        bar.update(1)

    evaluate = make_evaluate(experiment_rows(train), c3, clean_dict, artifact_dict, args.processes)
    storage = f"sqlite:///{(ATTENUATION_PATH / f'{run}.db').as_posix()}"
    bar.update(0)
    result = asearch.run_search(evaluate, storage, n_trials=args.trials, n_startup_trials=args.startup,
                                seed=args.seed, on_trial=on_trial)
    bar.close()

    trials = asearch.trials_table(result["trials"])
    trials.to_csv(ATTENUATION_PATH / f"{run}_trials.csv", index=False)
    best, c3_trial = result["best"], result["c3"]
    logger.info(f"Evaluated configurations: {len(trials)}")
    if abs(c3_trial.user_attrs["S"] - c3_train["S"]) > 1e-9:
        logger.info(f"WARNING: S of the attenuation of C3 recomputed ({c3_trial.user_attrs['S']:.6f}) differs from the "
                    f"full run of C3 ({c3_train['S']:.6f})")

    # Best configuration: scores on the training mixtures and, in the folds, on the validation mixtures
    params = asearch.trial_params(best)
    best_train = {name: value for name, value in best.user_attrs.items() if name != "C3"}
    summary = {"run": run, "config": CONFIG, "lam": asc.LAM, "n_trials": len(trials), "n_startup": args.startup,
               "seed": args.seed, "C3_params": asearch.default_params(),
               "best": {"trial": best.number, "C3": bool(best.user_attrs.get("C3", False)), "params": params},
               "train": {"best": best_train, "C3": c3_train}, "validation": None}
    logger.info(f"Best configuration (trial {best.number + 1}): {asearch.format_params(params)}")
    logger.info(f"Best (training): {format_metrics(best_train, c3_train)}")
    if validation is not None:
        runs_bar.set_postfix_str(f"{run}, validation")
        c3_validation = asc.experiment_score(validation)  # Full run of C3
        best_validation = make_evaluate(experiment_rows(validation), c3, clean_dict, artifact_dict,
                                        args.processes)(params)
        summary["validation"] = {"best": best_validation, "C3": c3_validation}
        logger.info(f"C3 (validation, full run): {format_metrics(c3_validation)}")
        logger.info(f"Best (validation): {format_metrics(best_validation, c3_validation)}")
    logger.info(f"Run {run} finished in {(time.time() - t0)/60:.0f} min")

    (ATTENUATION_PATH / f"{run}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


# ====================================================================================================================
# Main
# ====================================================================================================================

def main():
    parser = argparse.ArgumentParser(description="Bayesian search of the parameters of the attenuation (phase 4), with "
                                                 "a nested cross-validation and the score S of experiment 1")
    parser.add_argument("--runs", nargs="+", choices=RUNS, default=RUNS,
                        help="Folds (1-5) and/or all (whole tuning set) (default: all of them)")
    parser.add_argument("--trials", type=int, default=asearch.N_TRIALS,
                        help=f"Configurations evaluated per run, that of C3 included (default: {asearch.N_TRIALS})")
    parser.add_argument("--startup", type=int, default=asearch.N_STARTUP_TRIALS,
                        help=f"Configurations before TPE starts, that of C3 included (default: "
                             f"{asearch.N_STARTUP_TRIALS})")
    parser.add_argument("-p", "--processes", type=int, default=None,
                        help="Number of worker processes (default: as many as CPU cores)")
    parser.add_argument("--seed", type=int, default=asearch.RANDOM_STATE, help="Seed of the sampler (default: 42)")
    args = parser.parse_args()
    runs = ["all" if r == "all" else f"fold_{r}" for r in args.runs]

    logger = get_logger("_".join(runs))
    logger.info(f"=== Bayesian search of the parameters of the attenuation (S, λ = {asc.LAM}): runs "
                f"{', '.join(runs)} ===")
    logger.info("Search space: " + ", ".join(f"{name} [{low}, {high}]{' (log)' if log else ''}"
                                             for name, (low, high, log) in asearch.SEARCH_SPACE.items()))
    logger.info(f"Attenuation of C3 (first configuration): {asearch.format_params(asearch.default_params())}")
    logger.info(f"{args.trials} configurations per run ({args.startup} before TPE); seed {args.seed}")

    c3 = configuration(CONFIG)
    logger.info(f"C3: {cs.format_params(c3)}")
    if not (ev.RESULTS_DIR / FULL_RUN_FILE).exists():
        raise FileNotFoundError(f"{ev.RESULTS_DIR / FULL_RUN_FILE} not found (run run_experiment.py -e 1 -c {CONFIG})")
    logger.info(f"Reading the full run of C3 ({FULL_RUN_FILE}) and the folds...")
    results = split_results(ev.read_results(FULL_RUN_FILE))["tune"]
    clean_folds, artifact_folds = load_cv_folds()
    logger.info(f"Tuning set: {n_mixtures(results)}")

    logger.info("Loading signals...")
    clean_dict = load_clean_signals()
    artifact_dict = load_artifacts()
    logger.info(f"{len(clean_dict)} clean signals, {len(artifact_dict)} artifacts")
    logger.info(f"C3 (whole tuning set, full run): {format_metrics(asc.experiment_score(results))}")
    logger.info(f"Results in {ATTENUATION_PATH.relative_to(Path(__file__).resolve().parent.parent)}")

    # Progress bar of the runs (1st line); the configurations (2nd) and the mixtures (3rd) below it
    runs_bar = tqdm(runs, desc="Cross-validation", position=0)
    for run in runs_bar:
        runs_bar.set_postfix_str(run)
        if (ATTENUATION_PATH / f"{run}.json").exists():
            logger.info(f"Run {run} already finished ({run}.json): skipped")
            continue
        if run == "all":
            train, validation = results, None
        else:
            train, validation = cs.fold_sets(results, clean_folds, artifact_folds, int(run.removeprefix("fold_")))
        run_one(run, train, validation, c3, clean_dict, artifact_dict, args, runs_bar, logger)
        log_cv_summary(write_summary(), logger)
    runs_bar.close()

    if (ATTENUATION_PATH / "all.json").exists():
        s = json.loads((ATTENUATION_PATH / "all.json").read_text(encoding="utf-8"))
        logger.info(f"C4 (best configuration of the whole tuning set): {asearch.format_params(s['best']['params'])}")
    for handler in logger.handlers:
        handler.close()


if __name__ == "__main__":  # Required by multiprocessing (spawn) on Windows
    main()
