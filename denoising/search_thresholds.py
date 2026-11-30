"""
search_thresholds.py

BAYESIAN SEARCH OF THE THRESHOLDS OF THE CLICK RULES OF THE TRANSIENT REMOVAL FILTER (remove_noise)
--------------------------------------------------------------------------------------------------
Section 6.3 of parameter_optimization.ipynb (phase 3, provisional optimization) with a nested cross-validation: the
protocol of src/optimization/thresholds/threshold_search.py (start set of thresholds + TPE, choice of the set with the
highest estimated score Ŝ) is run
    - on each of the N_CV_FOLDS = 5 folds of the tuning set (runs fold_1 ... fold_5): search on the training mixtures
      of the fold, and its best set of thresholds (and the start one and v4) evaluated on the validation mixtures of the
      fold
    - on the whole tuning set (run all)
The folds are those of phase 1 (fold_sets of candidate_search.py). The filter is not run: each set of thresholds is
evaluated with Ŝ (src/optimization/thresholds/threshold_score.py), from the candidates of C2 and the full run of C2
(detection and false positives recomputed from the click candidates of the rules, quality of the detected and
undetected positions of each cell measured in the full run). With the rules of v4, Ŝ = S of the full run (checked at the start of each run).

Requires:
    denoising/results/optimization/features/C2/tune.csv
        Candidate table of C2 on the tuning set (get_features.py -c C2 -s tune): features of each candidate, whether it
        touches the zone of the artifact and whether it is at a border
    denoising/results/experiments/C2/experiment_1.csv
        Full run of C2 (run_experiment.py -e 1 -c C2): quality, detection and false positives of each mixture
    denoising/splits/{clean, artifact}_split.csv, denoising/splits/cv_{clean, artifact}_folds.csv
        Tuning/test split and folds of the cross-validation (get_splits.py)

Generates:
    denoising/results/optimization/thresholds/
        <run>.db           Optuna study of the run (SQLite): an interrupted run continues where it stopped when it is
                            launched again
        <run>_trials.csv    One row per evaluated set of thresholds: trial, start (start set), thresholds
                            (<case>:<feature>, widths in s), Ŝ, Q̂, FP̂, detection and number of click candidates
        <run>.json          Summary of the run: best set of thresholds and Ŝ of the best, start and v4 sets (training
                            and, in the folds, validation). A run with its .json is skipped
        <runs>.log          Log of the execution, identical to the terminal (appended when the same runs are launched
                            again)
        summary.csv         One row per finished run (rebuilt from the .json after each run)

Execution:
    python denoising/search_thresholds.py [--runs <run> ...] [--trials <n>] [--startup <n>] [--seed <n>]
        --runs: folds 1-5 and/or all (whole tuning set) (default: 1 2 3 4 5 all). The runs are independent: they can
                be launched in separate jobs at the same time
        --trials: sets of thresholds evaluated per run, the start one included (default: 2000)
        --startup: random sets before TPE starts (default: 100)
        --seed: seed of the sampler (default: 42)
"""


import argparse
import json
import logging
import time
from pathlib import Path

import pandas as pd
from tqdm.auto import tqdm

from get_features import FEATURES_PATH
from src.evaluation import evaluation as ev
from src.optimization.candidates import candidate_search as cs
from src.optimization.thresholds import threshold_score as ts
from src.optimization.thresholds import threshold_search as tsearch
from src.optimization.splits import N_CV_FOLDS, load_cv_folds, split_results


# Paths
THRESHOLDS_PATH = FEATURES_PATH.parent / "thresholds"   # denoising/results/optimization/thresholds
CONFIG = "C2"                                           # Configuration of the candidates and of the full run
CANDIDATES_FILE = FEATURES_PATH / CONFIG / "tune.csv"   # get_features.py -c C2 -s tune
FULL_RUN_FILE = ev.experiment_file(1, CONFIG)           # run_experiment.py -e 1 -c C2 (in ev.RESULTS_DIR)

RUNS = [str(k) for k in range(1, N_CV_FOLDS + 1)] + ["all"]


# ====================================================================================================================
# Helpers
# ====================================================================================================================

def create_folder_structure() -> None:
    """
    Creates the following folders:
    - denoising/results/optimization
    - denoising/results/optimization/thresholds
    """
    THRESHOLDS_PATH.mkdir(parents=True, exist_ok=True)


class TqdmHandler(logging.Handler):
    """Logging handler that writes with tqdm.write, so the messages do not break the progress bars"""

    def emit(self, record):
        tqdm.write(self.format(record))


def get_logger(name: str) -> logging.Logger:
    """Logger of the execution: the same messages, with the same format, to the terminal and to <name>.log"""
    logger = logging.getLogger(f"search_thresholds.{name}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s  %(message)s", "%Y-%m-%d %H:%M:%S")
    for handler in (logging.FileHandler(THRESHOLDS_PATH / f"{name}.log", encoding="utf-8"), TqdmHandler()):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def n_mixtures(inputs: dict) -> str:
    """Number of mixtures, cells and candidates of a set, as text"""
    cells = inputs["cells"].index.to_frame(index=False)
    return (f"{len(inputs['cell_of_mixture'])} mixtures, {len(cells)} cells ({cells['clean_id'].nunique()} signals x "
            f"{cells['art_id'].nunique()} artifacts x {cells['snr_db'].nunique()} SNR), {len(inputs['mixture'])} "
            "candidates")


def format_metrics(metrics: dict, reference: dict | None = None) -> str:
    """Ŝ, Q̂, FP̂, detection and click candidates as text; with reference, also the difference of Ŝ with it"""
    text = (f"Ŝ = {metrics['S']:.4f} (Q̂ {metrics['Q']:.4f}, FP̂ {metrics['FP']:.4f}, detection "
            f"{metrics['detection']:.3f}, {metrics['click_candidates']} click candidates)")
    if reference is not None:
        text += f"  (Δ vs v4 {metrics['S'] - reference['S']:+.4f})"
    return text


def indent(text: str) -> str:
    """Multi-line text (format_params) indented under a log line"""
    return "\n" + "\n".join("    " + line for line in text.split("\n"))


def set_inputs(candidates: pd.DataFrame, results: pd.DataFrame) -> dict:
    """Inputs of Ŝ of a set, checking that Ŝ of the rules of v4 is S of the full run"""
    inputs = ts.score_inputs(candidates, results)
    measured, v4 = ts.measured_score(inputs), ts.estimated_score(inputs, *ts.v4_rules())
    if abs(measured["S"] - v4["S"]) > 1e-9:
        raise RuntimeError(f"Ŝ of the rules of v4 ({v4['S']:.6f}) differs from S of the full run "
                           f"({measured['S']:.6f}): are the candidate table and the full run of the same "
                           "configuration?")
    return inputs


def scores(inputs: dict, params: dict) -> dict:
    """Ŝ of the best (params), start and v4 sets of thresholds on a set"""
    return {"best": ts.estimated_score(inputs, *tsearch.params_rules(params)),
            "start": ts.estimated_score(inputs, *tsearch.params_rules(tsearch.start_params())),
            "v4": ts.estimated_score(inputs, *ts.v4_rules())}


def write_summary() -> pd.DataFrame:
    """summary.csv: one row per finished run (from the .json of the runs)"""
    rows = []
    for run in ["fold_" + r for r in RUNS[:-1]] + ["all"]:
        file = THRESHOLDS_PATH / f"{run}.json"
        if not file.exists():
            continue
        s = json.loads(file.read_text(encoding="utf-8"))
        row = {"run": run, "best_trial": s["best"]["trial"], **s["best"]["params"]}
        for part in ("train", "validation"):
            for who in ("best", "start", "v4"):
                metrics = s[part][who] if s.get(part) else {}
                row.update({f"{part}_{who}_{name}": value for name, value in metrics.items()})
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(THRESHOLDS_PATH / "summary.csv", index=False)
    return summary


def log_cv_summary(summary: pd.DataFrame, logger: logging.Logger) -> None:
    """Validation of the folds: thresholds of each fold and mean ± SD of Ŝ of the best set and of v4"""
    if summary.empty or "validation_best_S" not in summary:
        return
    folds = summary[summary["run"].str.startswith("fold_")].dropna(subset=["validation_best_S"])
    if folds.empty:
        return
    logger.info(f"=== Cross-validation: {len(folds)} of {N_CV_FOLDS} folds finished ===")
    names = [tsearch.param_name(case, feature) for case, feature, _ in tsearch.conditions()]
    params = folds.set_index("run")[names].T
    for case, feature, _ in tsearch.conditions():
        if feature in tsearch.TIME_FEATURES:
            params.loc[tsearch.param_name(case, feature)] *= 1000  # ms
    logger.info("Thresholds of each fold (widths in ms):\n" + params.round(3).to_string())
    for part in ("train", "validation"):
        best, v4 = folds[f"{part}_best_S"], folds[f"{part}_v4_S"]
        logger.info(f"{part.capitalize()} Ŝ: best {best.mean():.4f} ± {best.std():.4f}, v4 {v4.mean():.4f} ± "
                    f"{v4.std():.4f}, Δ {(best - v4).mean():+.4f} ± {(best - v4).std():.4f} (mean ± SD over the folds)")


# ====================================================================================================================
# One run
# ====================================================================================================================

def run_one(run: str, train: dict, validation: dict | None, args, runs_bar: tqdm, logger: logging.Logger) -> None:
    """Search, choice and validation of one run (a fold or the whole tuning set); saves <run>_trials.csv, <run>.json"""
    t0 = time.time()
    logger.info(f"=== Run {run} ===")
    logger.info(f"Training: {n_mixtures(train)}")
    if validation is not None:
        logger.info(f"Validation: {n_mixtures(validation)}")
    v4_train = ts.estimated_score(train, *ts.v4_rules())
    logger.info(f"v4 (training): {format_metrics(v4_train)} = S of the full run")

    bar = tqdm(total=args.trials, desc="Sets of thresholds", position=1, leave=False)
    state = {"best": None}

    def on_trial(study, trial):
        m = trial.user_attrs
        if m.get("start"):
            logger.info(f"[{run} {trial.number + 1:4d}] start: {format_metrics(m, v4_train)}")
        if state["best"] is None or m["S"] > state["best"]:  # Only the improvements are logged
            state["best"] = m["S"]
            logger.info(f"[{run} {trial.number + 1:4d}] new best: {format_metrics(m, v4_train)}")
        bar.set_postfix_str(f"best Ŝ {state['best']:.4f}")
        bar.update(1)

    def evaluate(params):
        return ts.estimated_score(train, *tsearch.params_rules(params))

    storage = f"sqlite:///{(THRESHOLDS_PATH / f'{run}.db').as_posix()}"
    result = tsearch.run_search(evaluate, storage, n_trials=args.trials, n_startup_trials=args.startup, seed=args.seed,
                                on_trial=on_trial)
    bar.close()

    trials = tsearch.trials_table(result["trials"])
    trials.to_csv(THRESHOLDS_PATH / f"{run}_trials.csv", index=False)
    best = result["best"]
    params = tsearch.trial_params(best)
    logger.info(f"Evaluated sets of thresholds: {len(trials)}")
    logger.info(f"Best set of thresholds (trial {best.number + 1}):" + indent(tsearch.format_params(params)))

    # Best, start and v4: Ŝ on the training mixtures and, in the folds, on the validation mixtures
    summary = {"run": run, "config": CONFIG, "lam": ts.LAM, "n_trials": len(trials),
               "best": {"trial": best.number, "start": bool(best.user_attrs.get("start", False)), "params": params},
               "train": scores(train, params), "validation": None}
    for who in ("best", "start"):
        logger.info(f"{who.capitalize()} (training): {format_metrics(summary['train'][who], v4_train)}")
    if validation is not None:
        runs_bar.set_postfix_str(f"{run}, validation")
        summary["validation"] = scores(validation, params)
        for who in ("v4", "start", "best"):
            logger.info(f"{who.capitalize()} (validation): "
                        f"{format_metrics(summary['validation'][who], summary['validation']['v4'])}")
    logger.info(f"Run {run} finished in {(time.time() - t0)/60:.1f} min")

    (THRESHOLDS_PATH / f"{run}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


# ====================================================================================================================
# Main
# ====================================================================================================================

def main():
    parser = argparse.ArgumentParser(description="Bayesian search of the thresholds of the click rules (phase 3, "
                                                 "provisional optimization with Ŝ), with a nested cross-validation")
    parser.add_argument("--runs", nargs="+", choices=RUNS, default=RUNS,
                        help="Folds (1-5) and/or all (whole tuning set) (default: all of them)")
    parser.add_argument("--trials", type=int, default=tsearch.N_TRIALS,
                        help="Sets of thresholds evaluated per run, the start one included "
                             f"(default: {tsearch.N_TRIALS})")
    parser.add_argument("--startup", type=int, default=tsearch.N_STARTUP_TRIALS,
                        help=f"Random sets before TPE starts (default: {tsearch.N_STARTUP_TRIALS})")
    parser.add_argument("--seed", type=int, default=tsearch.RANDOM_STATE, help="Seed of the sampler (default: 42)")
    args = parser.parse_args()
    runs = ["all" if r == "all" else f"fold_{r}" for r in args.runs]

    create_folder_structure()
    logger = get_logger("_".join(runs))
    logger.info(f"=== Bayesian search of the thresholds of the click rules (Ŝ, λ = {ts.LAM}): "
                f"runs {', '.join(runs)} ===")
    logger.info("Search space (widths in s): " + "; ".join(
        f"{tsearch.param_name(case, feature)} {tsearch.OP_SYMBOL[op]} [{low:g}, {high:g}]{' (log)' if log else ''}"
        f"{' (int)' if integer else ''}" for case, feature, op in tsearch.conditions()
        for low, high, log, integer in [tsearch.RANGES[(feature, op)]]))
    logger.info("Start set of thresholds (v4 where it applies):"
                + indent(tsearch.format_params(tsearch.start_params())))
    logger.info(f"{args.trials} sets of thresholds per run ({args.startup} random); seed {args.seed}")

    for file in (CANDIDATES_FILE, ev.RESULTS_DIR / FULL_RUN_FILE):
        if not file.exists():
            raise FileNotFoundError(f"{file} not found (run get_features.py -c {CONFIG} -s tune and "
                                    f"run_experiment.py -e 1 -c {CONFIG})")
    logger.info(f"Reading the candidates ({CANDIDATES_FILE.name}), the full run ({FULL_RUN_FILE}) and the folds...")
    candidates = pd.read_csv(CANDIDATES_FILE, low_memory=False)
    results = split_results(ev.read_results(FULL_RUN_FILE))["tune"]
    clean_folds, artifact_folds = load_cv_folds()
    tune = set_inputs(candidates, results)
    logger.info(f"Tuning set: {n_mixtures(tune)}")
    logger.info(f"v4 (whole tuning set): {format_metrics(ts.estimated_score(tune, *ts.v4_rules()))}")
    logger.info(f"Results in {THRESHOLDS_PATH.relative_to(Path(__file__).resolve().parent.parent)}")

    # Progress bar of the runs (1st line); the sets of thresholds below it (2nd)
    runs_bar = tqdm(runs, desc="Cross-validation", position=0)
    for run in runs_bar:
        runs_bar.set_postfix_str(run)
        if (THRESHOLDS_PATH / f"{run}.json").exists():
            logger.info(f"Run {run} already finished ({run}.json): skipped")
            continue
        if run == "all":
            train, validation = tune, None
        else:
            fold = int(run.removeprefix("fold_"))
            cand_train, cand_validation = cs.fold_sets(candidates, clean_folds, artifact_folds, fold)
            res_train, res_validation = cs.fold_sets(results, clean_folds, artifact_folds, fold)
            train, validation = set_inputs(cand_train, res_train), set_inputs(cand_validation, res_validation)
        run_one(run, train, validation, args, runs_bar, logger)
        log_cv_summary(write_summary(), logger)
    runs_bar.close()

    for handler in logger.handlers:
        handler.close()


if __name__ == "__main__":
    main()
