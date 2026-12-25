"""
evaluate_classifier.py

Evaluates the final model (ensemble of the models of the folds, see train_classifier.py) on the
test set (fold -1), which is not used in any of the previous steps:
    1. Predict the test set. The decision thresholds of the models are already included in the
       scores of the ensemble (see src/models/ensemble.py), so its threshold is 0.5 (binary)
    2. Compute the metrics, with 95 % confidence intervals (bootstrap of the patients: the fragments
       of the same patient are not independent)
    3. Save the figures

The test set must not be used to choose anything (hyperparameters, thresholds, etc.). Otherwise, its
metrics are optimistic.

{model} = {type} (multiclass) or {type}_binary (binary), as in train_classifier.py.
Existing results of the same model are overwritten.

Requires:
    classification/splits/splits.csv
    classification/models/{model}_ensemble.pt
    dataset/dataset/{RTF}/{x}.tiff

Generates:
    classification/results/{model}/test/
        test_metrics.csv: metrics and their confidence intervals. Precision, recall and F1: of the
            Adventitious class (binary) or macro (multiclass)
        test_class_metrics.csv: threshold and metrics of each class
        test_predictions.csv: scores (between 0 and 1) and prediction of each fragment
        figures/{figure}.{png, svg, html}: pr_curves, confusion_matrix and metrics

Execution:
    python classification/evaluate_classifier.py -t <type> [-c <classification>] [--only-figures]
        - type: RTF used as input of the model:
            - STFT
            - STFT_no_denoise
            - STFT_dB
        - classification: classification task (default = multiclass):
            - multiclass
            - binary
        --only-figures: Only save the figures (step 3), from the .csv files already saved. Neither
            the model nor the images are needed
"""


import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_fscore_support

from hyperparameter_tuning import DF_CONFIG, PATHS, RTFS, SPLITS_PATH, TASKS, save_figure
from src.models.cnn2d import is_binary
from src.training.thresholds import apply_thresholds, compute_metrics
from src.training.train import DEVICE
from src.utils.checkpoint import load_model
from src.utils.paths import get_ensemble_path, get_test_path
from src.utils.test_figures import plot_confusion_matrix, plot_pr_curves, plot_test_metrics
from train_classifier import predict_fold


TEST_FOLD = -1
PATIENT_COL = "name"

N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 42
CONFIDENCE = 0.95


def compute_test_metrics(y_true: np.ndarray, y_prob: np.ndarray, thresholds: np.ndarray) -> dict[str, float]:
    """
    Computes the global metrics.

    Parameters
    ----------
    y_true: np.ndarray
        True classes, of shape (N,)
    y_prob: np.ndarray
        Probabilities: (N,), of the positive class (binary) or (N, C) (multiclass)
    thresholds: np.ndarray
        Decision thresholds, of shape (1,) (binary) or (C,) (multiclass)

    Returns
    -------
    dict[str, float]
        pr_auc (binary: of the positive class; multiclass: macro) and the metrics of
        `compute_metrics`
    """
    if y_prob.ndim == 1:
        pr_auc = average_precision_score(y_true, y_prob)
    else:
        pr_auc = np.mean([average_precision_score(y_true == c, y_prob[:, c]) for c in range(y_prob.shape[1])])

    return {"pr_auc": float(pr_auc), **compute_metrics(y_true, y_prob, thresholds)}


def bootstrap_metrics(
        y_true: np.ndarray,
        y_prob: np.ndarray,
        thresholds: np.ndarray,
        patients: np.ndarray,
        n_bootstrap: int = N_BOOTSTRAP,
    ) -> pd.DataFrame:
    """
    Computes the global metrics and their percentile confidence intervals. In each resample, the
    patients are drawn with replacement, with all their fragments. The resamples without fragments
    of some class are drawn again.

    Parameters
    ----------
    y_true, y_prob, thresholds
        See `compute_test_metrics`
    patients: np.ndarray
        Patient of each fragment, of shape (N,)
    n_bootstrap: int, optional
        Number of resamples (default = N_BOOTSTRAP)

    Returns
    -------
    pd.DataFrame
        Columns metric, value, ci_low and ci_high. Saved as test_metrics.csv
    """
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n_classes = len(np.unique(y_true))
    fragments = [np.flatnonzero(patients == patient) for patient in np.unique(patients)]

    samples = []
    while len(samples) < n_bootstrap:
        drawn = rng.integers(len(fragments), size=len(fragments))
        idx = np.concatenate([fragments[i] for i in drawn])
        if len(np.unique(y_true[idx])) == n_classes:
            samples.append(compute_test_metrics(y_true[idx], y_prob[idx], thresholds))

    metrics = compute_test_metrics(y_true, y_prob, thresholds)
    samples = pd.DataFrame(samples)
    tail = (1 - CONFIDENCE) / 2

    return pd.DataFrame([
        {
            "metric": metric,
            "value": value,
            "ci_low": samples[metric].quantile(tail),
            "ci_high": samples[metric].quantile(1 - tail),
        }
        for metric, value in metrics.items()
    ])


def compute_class_metrics(
        y_true: np.ndarray,
        y_prob: np.ndarray,
        thresholds: np.ndarray,
        classes: list[str],
    ) -> pd.DataFrame:
    """
    Computes the metrics of each class.

    Parameters
    ----------
    y_true, y_prob, thresholds
        See `compute_test_metrics`
    classes: list[str]
        Names of the classes, in order

    Returns
    -------
    pd.DataFrame
        One row per class: threshold, precision, recall, f1, pr_auc and support. In the binary task,
        the threshold of Normal is 1 - t. Saved as test_class_metrics.csv
    """
    y_pred = apply_thresholds(y_prob, thresholds)
    if y_prob.ndim == 1:
        y_prob = np.column_stack([1 - y_prob, y_prob])
        thresholds = np.array([1 - thresholds[0], thresholds[0]])
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(classes))), zero_division=0
    )

    return pd.DataFrame({
        "class": classes,
        "threshold": thresholds,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "pr_auc": [average_precision_score(y_true == c, y_prob[:, c]) for c in range(len(classes))],
        "support": support,
    })


def save_test_figures(rtf_type: str, task: str) -> None:
    """
    Saves the figures of the evaluation (see src/utils/test_figures.py). Only the stored results
    (.csv files of classification/results/{model}/test/) are needed: neither the model nor the
    images are loaded.

    Parameters
    ----------
    rtf_type: str
        The type of RTF (e.g., "STFT") used as input of the model
    task: str
        Classification task: "multiclass" or "binary" (see TASKS)
    """
    results_path = get_test_path(f"{rtf_type}{TASKS[task]['suffix']}")
    names = ["test_metrics", "test_predictions"]
    missing = [f"{name}.csv" for name in names if not (results_path / f"{name}.csv").is_file()]
    if missing:
        raise FileNotFoundError(f"Missing in {results_path}: {', '.join(missing)} (run it from the project root)")

    metrics_df, predictions = [
        pd.read_csv(results_path / f"{name}.csv", float_precision="round_trip") for name in names
    ]
    class_to_idx = TASKS[task]["class_to_idx"]
    classes = sorted(class_to_idx, key=class_to_idx.get)

    figures = {
        "pr_curves": plot_pr_curves(predictions),
        "confusion_matrix": plot_confusion_matrix(predictions, classes),
        "metrics": plot_test_metrics(metrics_df, binary=is_binary(len(classes))),
    }
    for name, fig in figures.items():
        save_figure(fig, results_path / "figures", name, scale=3)
    print(f"Figures folder: {results_path / 'figures'}")


def evaluate_classifier(rtf_type: str, task: str) -> None:
    """
    Evaluates the final model of the given RTF and classification task on the test set (see the
    steps in the description of the script).

    Parameters
    ----------
    rtf_type: str
        The type of RTF (e.g., "STFT") used as input of the model
    task: str
        Classification task: "multiclass" or "binary" (see TASKS)
    """
    task_config = TASKS[task]
    df_config = {**DF_CONFIG, "label_col": task_config["label_col"]}
    model_name = f"{rtf_type}{task_config['suffix']}"

    model_path = get_ensemble_path(model_name)
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path} (run train_classifier.py first, from the project root)")
    model, checkpoint = load_model(model_path, DEVICE)
    class_to_idx = checkpoint["class_to_idx"]
    classes = sorted(class_to_idx, key=class_to_idx.get)
    prob_classes = classes[1:] if is_binary(len(classes)) else classes
    thresholds = model.thresholds.cpu().numpy().astype(np.float64)

    print(f"Model: {model_path} ({checkpoint['n_models']} models)")
    print("Thresholds: " + " | ".join(f"{cls}: {t:.4f}" for cls, t in zip(prob_classes, thresholds)))

    df = pd.read_csv(SPLITS_PATH)
    df_test = df[df[df_config["fold_col"]] == TEST_FOLD]
    print(f"Test set: {len(df_test)} fragments of {df_test[PATIENT_COL].nunique()} patients")

    print("\nPredicting...", flush=True)
    y_true, y_prob = predict_fold(model, df_test, df_config, PATHS[rtf_type], class_to_idx)
    y_pred = apply_thresholds(y_prob, thresholds)

    print(f"Computing metrics ({N_BOOTSTRAP} bootstrap resamples)...", flush=True)
    metrics_df = bootstrap_metrics(y_true, y_prob, thresholds, df_test[PATIENT_COL].to_numpy())
    class_metrics_df = compute_class_metrics(y_true, y_prob, thresholds, classes)
    predictions = pd.DataFrame({
        "id": df_test[df_config["image_col"]].to_numpy(),
        "label": df_test["label"].to_numpy(),  # In the binary task, type of adventitious sound
        "true": np.array(classes)[y_true],
        **{f"prob_{cls}": p for cls, p in zip(prob_classes, y_prob.reshape(len(y_prob), -1).T)},
        "pred": np.array(classes)[y_pred],
    })

    results_path = get_test_path(model_name)
    results_path.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(results_path / "test_metrics.csv", index=False)
    class_metrics_df.to_csv(results_path / "test_class_metrics.csv", index=False)
    predictions.to_csv(results_path / "test_predictions.csv", index=False)

    average = f"of {classes[1]}" if len(prob_classes) == 1 else "macro"
    print(f"\nTEST METRICS (PR-AUC, precision, recall and F1: {average}; {CONFIDENCE:.0%} CI)")
    print(metrics_df.to_string(index=False, float_format="{:.4f}".format))
    print("\nBY CLASS")
    print(class_metrics_df.to_string(index=False, float_format="{:.4f}".format))

    print("\nSaving figures...", flush=True)
    save_test_figures(rtf_type, task)
    print(f"\nResults folder: {results_path}")


def main():
    print()
    parser = argparse.ArgumentParser(description="Evaluate the final model (ensemble) on the test set")
    parser.add_argument("-t", "--type", required=True, choices=RTFS, help="Type of RTF used as input of the model")
    parser.add_argument("-c", "--classification", required=False, choices=list(TASKS), default="multiclass", help="Classification task (default = multiclass)")
    parser.add_argument("--only-figures", action="store_true", help="Only save the figures, from the results already saved")
    args = parser.parse_args()

    if args.only_figures:
        save_test_figures(args.type, args.classification)
    else:
        evaluate_classifier(args.type, args.classification)


if __name__ == "__main__":
    main()
