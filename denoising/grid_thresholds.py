"""
grid_thresholds.py

GRID SEARCH OF THE FINAL THRESHOLDS OF THE CLICK RULES OF THE TRANSIENT REMOVAL FILTER (remove_noise)
---------------------------------------------------------------------------------------------------
Section 6.6 of parameter_optimization.ipynb (phase 3, final thresholds) with a nested cross-validation: the protocol
of src/optimization/thresholds/threshold_grid.py is run
    - on each of the N_CV_FOLDS = 5 folds of the tuning set (runs fold_1 ... fold_5): grid on the training mixtures of
      the fold, and its best point (and C2 and T1) evaluated on the validation mixtures of the fold
    - on the whole tuning set (run all): its best point is C3
Structure: T1 (best rules of the backward pruning, prune_thresholds.py) without its (almost) switched off conditions and
without the isolated and aligned transients: broadband click (bands >= b and r_med >= r) or impulsive click
(z_max >= z), plus the fixed border rule. Every point of the grid (bands 1-10 x N_POINTS values of r_med x N_POINTS
values of z_max, log scale) is evaluated with Ŝ (src/optimization/thresholds/threshold_score.py), from the candidates
of C2 and the full run of C2, as in search_thresholds.py. Choice: the best point (highest Ŝ). Diagnostic of the flatness
of the optimum: region within 1 SE (paired, bootstrap grouped by clean signal and artifact) of the best point.

Requires:
    denoising/results/optimization/features/C2/tune.csv
        Candidate table of C2 on the tuning set (get_features.py -c C2 -s tune)
    denoising/results/experiments/C2/experiment_1.csv
        Full run of C2 (run_experiment.py -e 1 -c C2)
    denoising/results/optimization/thresholds/pruning/
        Backward pruning (prune_thresholds.py): T1 of each run (chosen step), only for the comparison
    denoising/splits/{clean, artifact}_split.csv, denoising/splits/cv_{clean, artifact}_folds.csv
        Tuning/test split and folds of the cross-validation (get_splits.py)

Generates:
    denoising/results/optimization/thresholds/grid/
        <run>_grid.csv.gz   One row per point of the grid: indices and values of the thresholds (bands, r_med, z_max),
                            Ŝ, Q̂, FP̂, detection, click candidates, d (Ŝ − Ŝ of the best point), se_d (paired SE;
                            empty if not bootstrapped) and within (within 1 SE of the best point)
        <run>.json          Summary of the run: grid, best point (thresholds and metrics; params: in the format of
                            threshold_search, C3 in the run all), SE of Ŝ of the best point, size of the region, and Ŝ
                            of the best point, C2 (v4) and T1 on the training and, in the folds, validation mixtures. A
                            run with its .json is skipped
        <runs>.log          Log of the execution, identical to the terminal (appended when the same runs are launched
                            again)
        summary.csv         One row per finished run (rebuilt from the .json after each run)

Execution:
    python denoising/grid_thresholds.py [--runs <run> ...] [--points <n>] [--boot <n>] [--seed <n>]
        --runs: folds 1-5 and/or all (whole tuning set) (default: 1 2 3 4 5 all)
        --points: values of r_med and of z_max in the grid (default: 100)
        --boot: bootstrap resamples of the paired SE (default: 500)
        --seed: seed of the bootstrap (default: 42)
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
from src.optimization.thresholds import threshold_grid as tg
from src.optimization.thresholds import threshold_score as ts
from src.optimization.thresholds import threshold_search as tsearch


# Paths
GRID_PATH = THRESHOLDS_PATH / "grid"          # denoising/results/optimization/thresholds/grid
PRUNING_PATH = THRESHOLDS_PATH / "pruning"    # Results of prune_thresholds.py (T1)
RUN_NAMES = {r: ("all" if r == "all" else f"fold_{r}") for r in RUNS}
METRICS = ["S", "Q", "FP", "detection", "click_candidates"]


# ====================================================================================================================
# Helpers
# ====================================================================================================================

def get_logger(name: str):
    """Logger of the execution (terminal + grid/<name>.log), as search_thresholds.py"""
    GRID_PATH.mkdir(parents=True, exist_ok=True)
    return thresholds_logger(f"grid/{name}")


def t1_params(run: str) -> dict:
    """T1 of a run: best set of thresholds of the run in the chosen step of the backward pruning"""
    selection = PRUNING_PATH / "selection.json"
    if not selection.exists():
        raise FileNotFoundError(f"{selection} not found (run prune_thresholds.py)")
    step = json.loads(selection.read_text(encoding="utf-8"))["chosen_step"]
    summary = json.loads((PRUNING_PATH / f"step_{step:02d}" / f"{run}.json").read_text(encoding="utf-8"))
    return summary["best"]["params"]


def point_text(point: dict) -> str:
    """Thresholds of a point of the grid as text"""
    return f"bands ≥ {point['bands']:.0f}, r_med ≥ {point['r_med']:.3g}, z_max ≥ {point['z_max']:.3g}"


def scores(inputs: dict, params: dict, t1: dict) -> dict:
    """Ŝ of the best point (params), C2 (v4) and T1 on a set"""
    return {"best": ts.estimated_score(inputs, *tsearch.params_rules(params)),
            "v4": ts.estimated_score(inputs, *ts.v4_rules()),
            "T1": ts.estimated_score(inputs, *tsearch.params_rules(t1))}


def write_summary() -> pd.DataFrame:
    """summary.csv: one row per finished run (from the .json of the runs)"""
    rows = []
    for run in RUN_NAMES.values():
        file = GRID_PATH / f"{run}.json"
        if not file.exists():
            continue
        s = json.loads(file.read_text(encoding="utf-8"))
        row = {"run": run, **{f"best_{name}": s["choice"]["best"][name] for name in ("bands", "r_med", "z_max")}}
        row.update(se_best=s["choice"]["se_best"], region_points=s["choice"]["region_points"])
        for part in ("train", "validation"):
            for who in ("best", "v4", "T1"):
                metrics = s[part][who] if s.get(part) else {}
                row.update({f"{part}_{who}_{name}": value for name, value in metrics.items()})
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(GRID_PATH / "summary.csv", index=False)
    return summary


def log_cv_summary(summary: pd.DataFrame, logger) -> None:
    """Validation of the folds: best point − C2 and − T1, mean ± SE over the folds"""
    if summary.empty or "validation_best_S" not in summary:
        return
    folds = summary[summary["run"].str.startswith("fold_")].dropna(subset=["validation_best_S"])
    if folds.empty:
        return
    logger.info(f"=== Cross-validation: {len(folds)} of {N_CV_FOLDS} folds finished ===")
    logger.info("Best point of each fold:\n" + folds.set_index("run")[["best_bands", "best_r_med",
                                                                        "best_z_max"]].round(3).to_string())
    for ref in ("v4", "T1"):
        d = folds["validation_best_S"] - folds[f"validation_{ref}_S"]
        se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan
        logger.info(f"Validation Ŝ, best point − {'C2' if ref == 'v4' else ref}: {d.mean():+.4f} ± {se:.4f} "
                    "(mean ± SE over the folds)")


# ====================================================================================================================
# One run
# ====================================================================================================================

def run_one(run: str, train: dict, validation: dict | None, values: dict, args, logger) -> None:
    """Grid, best point and its Ŝ (training and, in the folds, validation) of one run"""
    t0 = time.time()
    logger.info(f"=== Run {run} ===")
    logger.info(f"Training: {n_mixtures(train)}")
    if validation is not None:
        logger.info(f"Validation: {n_mixtures(validation)}")
    n_points = int(np.prod([len(v) for v in values.values()]))
    with tqdm(total=n_points, desc="Points of the grid", position=1, leave=False) as bar:
        table = tg.grid_scores(train, values, progress=bar.update)
    logger.info(f"Grid: {n_points} points in {(time.time() - t0)/60:.1f} min")

    t1 = time.time()
    choice, table = tg.grid_choice(train, table, n_boot=args.boot, seed=args.seed)
    logger.info(f"Region within 1 SE of the best point: {choice['region_points']} points (bootstrapped: "
                f"{choice['bootstrapped']}; SE of Ŝ of the best point {choice['se_best']:.4f}) in "
                f"{(time.time() - t1)/60:.1f} min")
    columns = ["i_bands", "i_r_med", "i_z_max", "bands", "r_med", "z_max", *METRICS, "d", "se_d", "within"]
    table[columns].to_csv(GRID_PATH / f"{run}_grid.csv.gz", index=False, float_format="%.8g")

    t1_run = t1_params(run)
    best = choice["best"]
    params = tg.point_params(best["bands"], best["r_med"], best["z_max"])
    summary = {
        "run": run, "config": CONFIG, "lam": ts.LAM, "n_points": args.points, "n_boot": args.boot, "seed": args.seed,
        "structure": [list(c) for c in tg.STRUCTURE],
        "grid": {feature: [float(v.min()), float(v.max()), len(v)] for feature, v in values.items()},
        "choice": choice,
        "params": params,
        "train": scores(train, params, t1_run),
        "validation": None if validation is None else scores(validation, params, t1_run),
    }
    logger.info(f"Best point: {point_text(best)}; training "
                f"{format_metrics(summary['train']['best'], summary['train']['v4'])}")
    logger.info(f"T1 (training): {format_metrics(summary['train']['T1'], summary['train']['v4'])}")
    if validation is not None:
        val = summary["validation"]
        logger.info("Validation Ŝ: " + ", ".join(f"{name} {val[who]['S']:.4f}" for name, who in
                                                  (("C2", "v4"), ("T1", "T1"), ("best point", "best"))))
    logger.info(f"Run {run} finished in {(time.time() - t0)/60:.1f} min")
    (GRID_PATH / f"{run}.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")


# ====================================================================================================================
# Main
# ====================================================================================================================

def main():
    parser = argparse.ArgumentParser(description="Grid search of the final thresholds of the click rules (phase 3), "
                                                 "with a nested cross-validation and Ŝ")
    parser.add_argument("--runs", nargs="+", choices=RUNS, default=RUNS,
                        help="Folds (1-5) and/or all (whole tuning set) (default: all of them)")
    parser.add_argument("--points", type=int, default=tg.N_POINTS,
                        help=f"Values of r_med and of z_max in the grid (default: {tg.N_POINTS})")
    parser.add_argument("--boot", type=int, default=tg.N_BOOT,
                        help=f"Bootstrap resamples of the paired SE (default: {tg.N_BOOT})")
    parser.add_argument("--seed", type=int, default=tg.RANDOM_STATE, help="Seed of the bootstrap (default: 42)")
    args = parser.parse_args()
    runs = [RUN_NAMES[r] for r in args.runs]

    logger = get_logger("_".join(runs))
    values = tg.grid_values(args.points)
    logger.info(f"=== Grid search of the final thresholds of the click rules (Ŝ, λ = {ts.LAM}): runs "
                f"{', '.join(runs)} ===")
    logger.info("Structure: " + " | ".join(f"{case}: {feature} {tsearch.OP_SYMBOL[op]}" for case, feature, op in
                                          tg.STRUCTURE) + f" | border (fixed): z_max > {ts.v4_rules()[1][2]:g}")
    logger.info("Grid: " + "; ".join(f"{feature} {v.min():g}-{v.max():g} ({len(v)} values)"
                                     for feature, v in values.items())
                + f"; {args.boot} bootstrap resamples, seed {args.seed}")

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
    logger.info(f"Results in {GRID_PATH}")

    runs_bar = tqdm(runs, desc="Cross-validation", position=0)
    for run in runs_bar:
        runs_bar.set_postfix_str(run)
        if (GRID_PATH / f"{run}.json").exists():
            logger.info(f"Run {run} already finished ({run}.json): skipped")
            continue
        if run == "all":
            train, validation = tune, None
        else:
            fold = int(run.removeprefix("fold_"))
            cand_train, cand_validation = cs.fold_sets(candidates, clean_folds, artifact_folds, fold)
            res_train, res_validation = cs.fold_sets(results, clean_folds, artifact_folds, fold)
            train, validation = set_inputs(cand_train, res_train), set_inputs(cand_validation, res_validation)
        run_one(run, train, validation, values, args, logger)
        log_cv_summary(write_summary(), logger)
    runs_bar.close()

    if (GRID_PATH / "all.json").exists():
        s = json.loads((GRID_PATH / "all.json").read_text(encoding="utf-8"))
        logger.info("C3 (best point of the whole tuning set):" + indent(tsearch.format_params(s["params"])))
    for handler in logger.handlers:
        handler.close()


if __name__ == "__main__":
    main()
