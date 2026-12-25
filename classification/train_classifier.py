"""
train_classifier.py

TRAINING CLASSIFIER PIPELINE (2/?)
----------------------------------
Trains the classification model (2D-CNN) with the best hyperparameters of the tuning
(hyperparameter_tuning.py --save):
    1. Load the hyperparameters of the best trial of the Optuna study
    2. 5-fold Cross-Validation: one model per fold (see `train_cv` in src/training/train.py)
    3. Optimize the decision thresholds of each model on its validation fold (see
       src/training/thresholds.py), and overwrite the model with them. Objective:
        - multiclass: macro F1
        - binary: F1 of the Adventitious class
       The temperature of each model is also fitted on its validation fold (see
       src/training/calibration.py)
    4. Final model: ensemble of the models of the folds, which averages their distances to their
       thresholds in the logit domain (see src/models/ensemble.py)
    5. Summary of the metrics, with all the folds and corrected: without fold 1, since the
       hyperparameters were selected with it
    6. Save the figures

The test set (fold -1) is not used. The metrics with the optimized thresholds are optimistic,
since the thresholds are optimized on the same fold.

The model is named as the Optuna study: {model} = {type} (multiclass) or {type}_binary (binary).
Existing results of the same model are overwritten.

Requires:
    classification/splits/splits.csv
    classification/results/{model}/optuna/{model}.db
    dataset/dataset/{RTF}/{x}.tiff

Generates:
    classification/results/{model}/tensorboard/cv/fold_{k}
        TensorBoard logs of each fold
    classification/results/{model}/cv/
        cv_history.csv: metrics of each epoch of each fold
        cv_results.csv: final metrics of each fold (default thresholds)
        cv_predictions.csv: validation probabilities and predictions of each fragment
        cv_thresholds.csv: optimized thresholds and temperature of each fold, and metrics with the
            default and the optimized thresholds
        cv_summary.csv: mean and standard deviation of the metrics, with all the folds and corrected
        figures/{figure}.{png, svg, html}: learning_curves, pr_curves, thresholds,
            confusion_matrices and metrics
    classification/results/{model}/models/cv/{model}_fold_{k}.pt
        Model of each fold, with its optimized thresholds
    classification/models/{model}_ensemble.pt
        Final model
    (to load the models: `load_model` in src/utils/checkpoint.py)

Execution:
    python classification/train_classifier.py -t <type> [-c <classification>] [--skip-cv | --only-figures]
        - type: RTF used as input of the model:
            - STFT
            - STFT_no_denoise
            - STFT_dB
        - classification: classification task (default = multiclass):
            - multiclass
            - binary
        --skip-cv: Do not train; use the models of the folds already saved (steps 3 to 6)
        --only-figures: Only save the figures (step 6), from the .csv files already saved. Neither
            the models nor the images are needed
"""


import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from hyperparameter_tuning import DF_CONFIG, PATHS, RTFS, SPLITS_PATH, TASKS, save_figure
from save_study_figures import load_study
from src.data.dataset import CachedImageDataset
from src.data.transforms import get_deterministic_transforms
from src.models.cnn2d import is_binary
from src.models.ensemble import CNNEnsemble
from src.training.calibration import fit_temperature
from src.training.summary import summarize_folds
from src.training.thresholds import apply_thresholds, compute_metrics, default_thresholds, optimize_thresholds
from src.training.train import DEVICE, IMG_SIZE, train_cv
from src.utils.checkpoint import load_model, save_model
from src.utils.cv_figures import (
    plot_confusion_matrices, plot_learning_curves, plot_metrics, plot_pr_curves, plot_thresholds
)
from src.utils.paths import RESULTS_PATH, get_cv_path, get_ensemble_path, get_fold_model_path


BATCH_SIZE = 128  # Only for inference


def load_best_params(study_name: str) -> dict:
    """
    Loads the hyperparameters of the best trial of a stored Optuna study.

    Parameters
    ----------
    study_name: str
        Name of the study (e.g., "STFT" or "STFT_binary")

    Returns
    -------
    dict
        Hyperparameters (actual values), as expected by `train_cv`
    """
    best_trial = load_study(study_name).best_trial
    params = best_trial.user_attrs["params"]

    print(f"Study {study_name}: best trial {best_trial.number}, score (EMA of PR-AUC) {best_trial.value:.4f}")
    for param, value in params.items():
        print(f"    {param}: {value}")

    return params


def predict_fold(
        model: torch.nn.Module,
        df_val: pd.DataFrame,
        df_config: dict[str, str],
        origin: Path,
        class_to_idx: dict[str, int],
    ) -> tuple[np.ndarray, np.ndarray]:
    """
    Computes the probabilities of the validation fragments of a fold.

    Parameters
    ----------
    model: torch.nn.Module
        Model of the fold, in eval mode and in DEVICE
    df_val: pd.DataFrame
        Validation fragments of the fold
    df_config: dict[str, str]
        Dictionary with the name of the columns of the DataFrame (see DF_CONFIG)
    origin: Path
        Path with the input images
    class_to_idx: dict[str, int]
        Dictionary relating the original label to ordinal encoding label

    Returns
    -------
    y_true: np.ndarray
        True classes, of shape (N,), in the order of df_val
    y_prob: np.ndarray
        Probabilities: (N,), of the positive class (binary) or (N, C) (multiclass)
    """
    dataset = CachedImageDataset(
        df_val, origin, class_to_idx, df_config["image_col"], df_config["label_col"],
        pre_transform=get_deterministic_transforms(None, None, IMG_SIZE),
    )
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
    y_prob = torch.cat([model.predict_proba(images.to(DEVICE)).cpu() for images, _ in loader])

    return dataset.labels.numpy(), y_prob.numpy().astype(np.float64)


def optimize_fold_thresholds(
        df: pd.DataFrame,
        df_config: dict[str, str],
        origin: Path,
        class_to_idx: dict[str, int],
        model_name: str,
        folds: list[int],
    ) -> list[float]:
    """
    Optimizes the decision thresholds of the model of each fold on its validation set, prints them
    and overwrites the saved model with the new thresholds. It also fits the temperature of each
    model. Saves cv_predictions.csv (validation probabilities and predictions of every fold) and
    cv_thresholds.csv (thresholds and temperature of each fold, and metrics with the default and the
    optimized thresholds).

    Parameters
    ----------
    df: pd.DataFrame
        The DataFrame containing the data information
    df_config: dict[str, str]
        Dictionary with the name of the columns of the DataFrame (see DF_CONFIG)
    origin: Path
        Path with the input images
    class_to_idx: dict[str, int]
        Dictionary relating the original label to ordinal encoding label
    model_name: str
        Model name
    folds: list[int]
        Cross-Validation folds

    Returns
    -------
    list[float]
        Temperature of the model of each fold, only used in the ensemble
    """
    binary = is_binary(len(class_to_idx))
    classes = np.array(sorted(class_to_idx, key=class_to_idx.get))
    prob_classes = classes[1:] if binary else classes
    f1_name = f"F1 ({classes[1]})" if binary else "F1 (macro)"

    predictions, rows, temperatures = [], [], []
    for fold in folds:
        path = get_fold_model_path(model_name, fold)
        model, checkpoint = load_model(path, DEVICE)
        df_val = df[df[df_config["fold_col"]] == fold]
        y_true, y_prob = predict_fold(model, df_val, df_config, origin, class_to_idx)

        default = default_thresholds(y_prob)
        optimized = optimize_thresholds(y_true, y_prob)
        temperature = fit_temperature(y_true, y_prob)
        temperatures.append(temperature)
        metrics_default = compute_metrics(y_true, y_prob, default)
        metrics_optimized = compute_metrics(y_true, y_prob, optimized)

        # Overwrite the model with its new thresholds
        model.set_thresholds(optimized)
        save_model(model, path, checkpoint["config"], class_to_idx)

        values = " | ".join(f"{cls}: {t:.4f}" for cls, t in zip(prob_classes, optimized))
        print(
            f"Fold {fold}: {values} (default: {default[0]:.4f}) -> "
            f"{f1_name}: {metrics_default['f1']:.4f} -> {metrics_optimized['f1']:.4f} | "
            f"Temperature: {temperature:.4f}"
        )

        rows.append({
            "fold": fold,
            **{f"threshold_{cls}": t for cls, t in zip(prob_classes, optimized)},
            "temperature": temperature,
            **{f"{metric}_default": value for metric, value in metrics_default.items()},
            **{f"{metric}_optimized": value for metric, value in metrics_optimized.items()},
        })
        predictions.append(pd.DataFrame({
            "id": df_val[df_config["image_col"]].to_numpy(),
            "fold": fold,
            "true": classes[y_true],
            **{f"prob_{cls}": p for cls, p in zip(prob_classes, y_prob.reshape(len(y_prob), -1).T)},
            "pred_default": classes[apply_thresholds(y_prob, default)],
            "pred_optimized": classes[apply_thresholds(y_prob, optimized)],
        }))

    results_path = get_cv_path(model_name)
    pd.concat(predictions, ignore_index=True).to_csv(results_path / "cv_predictions.csv", index=False)
    pd.DataFrame(rows).to_csv(results_path / "cv_thresholds.csv", index=False)

    return temperatures


def save_ensemble(model_name: str, folds: list[int], temperatures: list[float]) -> None:
    """
    Builds the final model, the ensemble of the models of the folds (with their optimized
    thresholds and their temperatures), and saves it.

    Parameters
    ----------
    model_name: str
        Model name
    folds: list[int]
        Cross-Validation folds
    temperatures: list[float]
        Temperature of the model of each fold (output of `optimize_fold_thresholds`)
    """
    models, checkpoints = zip(*[load_model(get_fold_model_path(model_name, fold)) for fold in folds])
    ensemble = CNNEnsemble(list(models), temperatures)

    path = get_ensemble_path(model_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_model(ensemble, path, checkpoints[0]["config"], checkpoints[0]["class_to_idx"])

    print(f"Final model saved in {path}")


def save_cv_summary(model_name: str) -> None:
    """
    Saves cv_summary.csv and prints it: mean and standard deviation over the folds of the PR-AUC,
    the thresholds, the temperature and the metrics, with all the folds and corrected (see
    `summarize_folds`).

    Parameters
    ----------
    model_name: str
        Model name
    """
    results_path = get_cv_path(model_name)
    results_df = pd.read_csv(results_path / "cv_results.csv")
    thresholds_df = pd.read_csv(results_path / "cv_thresholds.csv")

    pr_auc_cols = [col for col in results_df.columns if col.startswith("pr_auc")]
    summary = summarize_folds(results_df[["fold", *pr_auc_cols]].merge(thresholds_df, on="fold"))
    summary.to_csv(results_path / "cv_summary.csv", index_label="metric")
    print(summary.to_string(float_format="{:.4f}".format))


def save_cv_figures(model_name: str, class_to_idx: dict[str, int]) -> None:
    """
    Saves the figures of the Cross-Validation and of the thresholds (see src/utils/cv_figures.py).
    Only the stored results (.csv files of classification/results/{model}/cv/) are needed: neither
    the models nor the images are loaded.

    Parameters
    ----------
    model_name: str
        Model name
    class_to_idx: dict[str, int]
        Dictionary relating the original label to ordinal encoding label
    """
    results_path = get_cv_path(model_name)
    names = ["cv_history", "cv_results", "cv_predictions", "cv_thresholds"]
    missing = [f"{name}.csv" for name in names if not (results_path / f"{name}.csv").is_file()]
    if missing:
        raise FileNotFoundError(f"Missing in {results_path}: {', '.join(missing)} (run it from the project root)")

    # round_trip: exactly the same probabilities and thresholds that were saved
    history_df, results_df, predictions, thresholds_df = [
        pd.read_csv(results_path / f"{name}.csv", float_precision="round_trip") for name in names
    ]
    threshold_cols = [col for col in thresholds_df.columns if col.startswith("threshold_")]
    thresholds = dict(zip(thresholds_df["fold"].tolist(), thresholds_df[threshold_cols].to_numpy()))
    classes = sorted(class_to_idx, key=class_to_idx.get)

    figures = {
        "learning_curves": plot_learning_curves(history_df, results_df),
        "pr_curves": plot_pr_curves(predictions, thresholds),
        "thresholds": plot_thresholds(predictions, thresholds),
        "confusion_matrices": plot_confusion_matrices(predictions, classes),
        "metrics": plot_metrics(thresholds_df, binary=is_binary(len(class_to_idx))),
    }
    for name, fig in figures.items():
        save_figure(fig, results_path / "figures", name, scale=3)
    print(f"Figures folder: {results_path / 'figures'}")


def save_classifier_figures(rtf_type: str, task: str) -> None:
    """
    Saves only the figures of a model already trained, without training or modifying anything else.

    Parameters
    ----------
    rtf_type: str
        The type of RTF (e.g., "STFT") used as input of the model
    task: str
        Classification task: "multiclass" or "binary" (see TASKS)
    """
    save_cv_figures(f"{rtf_type}{TASKS[task]['suffix']}", TASKS[task]["class_to_idx"])


def train_classifier(rtf_type: str, task: str, skip_cv: bool) -> None:
    """
    Trains the classification model for the given RTF and classification task (see the steps in the
    description of the script).

    Parameters
    ----------
    rtf_type: str
        The type of RTF (e.g., "STFT") used as input of the model
    task: str
        Classification task: "multiclass" or "binary" (see TASKS)
    skip_cv: bool
        Whether to use the models of the folds already saved instead of training them
    """
    task_config = TASKS[task]
    class_to_idx = task_config["class_to_idx"]
    df_config = {**DF_CONFIG, "label_col": task_config["label_col"]}
    model_name = f"{rtf_type}{task_config['suffix']}"
    origin = PATHS[rtf_type]

    df = pd.read_csv(SPLITS_PATH)
    folds = sorted(fold for fold in df[df_config["fold_col"]].unique().tolist() if fold != -1)

    if not skip_cv:
        print("Loading hyperparameters...")
        params = load_best_params(model_name)

        print(f"\nCross-validation ({len(folds)} folds)...", flush=True)
        train_cv(
            df=df,
            df_config=df_config,
            origin=origin,
            params=params,
            class_to_idx=class_to_idx,
            model_name=model_name,
            n_folds=len(folds),
            in_channels=1,
            num_classes=len(class_to_idx),
            save=True,
        )

    print("\nOptimizing thresholds...", flush=True)
    temperatures = optimize_fold_thresholds(df, df_config, origin, class_to_idx, model_name, folds)

    print("\nBuilding the ensemble...", flush=True)
    save_ensemble(model_name, folds, temperatures)

    print("\nCV summary (corrected: without the fold of the hyperparameter tuning)", flush=True)
    save_cv_summary(model_name)

    print("\nSaving figures...", flush=True)
    save_cv_figures(model_name, class_to_idx)
    print(f"\nResults folder: {RESULTS_PATH / model_name}")


def main():
    print()
    parser = argparse.ArgumentParser(description="Train the classification model with the best hyperparameters of the tuning")
    parser.add_argument("-t", "--type", required=True, choices=RTFS, help="Type of RTF used as input of the model")
    parser.add_argument("-c", "--classification", required=False, choices=list(TASKS), default="multiclass", help="Classification task (default = multiclass)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--skip-cv", action="store_true", help="Do not train: use the models of the folds already saved")
    mode.add_argument("--only-figures", action="store_true", help="Only save the figures, from the results already saved")
    args = parser.parse_args()

    if args.only_figures:
        save_classifier_figures(args.type, args.classification)
    else:
        train_classifier(args.type, args.classification, args.skip_cv)


if __name__ == "__main__":
    main()
