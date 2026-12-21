"""
thresholds.py

Module to optimize the decision thresholds of a trained classifier.

Decision rule:
    - Binary: positive class if p >= t (default: t = 0.5)
    - Multiclass: class with the highest p_c / t_c, with sum(t_c) = 1 (default: t_c = 1 / C, i.e.
      argmax). With 2 classes it is the binary rule, with thresholds (1 - t, t)

Objective:
    - Binary: F1 of the positive class
    - Multiclass: macro F1
"""


import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score, matthews_corrcoef, precision_recall_curve, precision_recall_fscore_support
)


MAX_ROUNDS = 50  # Maximum number of rounds of the coordinate ascent (multiclass)


def default_thresholds(y_prob: np.ndarray) -> np.ndarray:
    """
    Returns the default thresholds: 0.5 (binary) or 1 / C for each class (multiclass)

    Parameters
    ----------
    y_prob: np.ndarray
        Probabilities: (N,), of the positive class (binary) or (N, C) (multiclass)

    Returns
    -------
    np.ndarray
        Thresholds, of shape (1,) (binary) or (C,) (multiclass)
    """
    if y_prob.ndim == 1:
        return np.array([0.5])
    return np.full(y_prob.shape[1], 1 / y_prob.shape[1])


def apply_thresholds(y_prob: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """
    Returns the predicted classes, with the same rule as `predict` of the models

    Parameters
    ----------
    y_prob: np.ndarray
        Probabilities: (N,), of the positive class (binary) or (N, C) (multiclass)
    thresholds: np.ndarray
        Thresholds, of shape (1,) (binary) or (C,) (multiclass)

    Returns
    -------
    np.ndarray
        Predicted classes, of shape (N,)
    """
    if y_prob.ndim == 1:
        return (y_prob >= thresholds[0]).astype(int)
    return np.argmax(y_prob / thresholds, axis=1)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, thresholds: np.ndarray) -> dict[str, float]:
    """
    Computes the metrics that depend on the decision thresholds

    Parameters
    ----------
    y_true: np.ndarray
        True classes, of shape (N,)
    y_prob: np.ndarray
        Probabilities: (N,), of the positive class (binary) or (N, C) (multiclass)
    thresholds: np.ndarray
        Thresholds, of shape (1,) (binary) or (C,) (multiclass)

    Returns
    -------
    dict[str, float]
        precision, recall and f1 (binary: of the positive class; multiclass: macro),
        balanced_accuracy and mcc
    """
    y_pred = apply_thresholds(y_prob, thresholds)
    labels = [1] if y_prob.ndim == 1 else list(range(y_prob.shape[1]))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
    }


def _optimize_binary(y_true: np.ndarray, y_prob: np.ndarray) -> np.ndarray:
    """
    Threshold with the highest F1 of the positive class, among all the possible ones
    """
    precision, recall, scores = precision_recall_curve(y_true, y_prob)
    precision, recall = precision[:-1], recall[:-1]  # The last point has no threshold
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)

    best = int(np.argmax(f1))
    # Midpoint with the previous score: same predictions, but not equal to the score of a fragment
    previous = scores[best - 1] if best > 0 else 0.0
    return np.array([(previous + scores[best]) / 2])


def _optimize_multiclass(y_true: np.ndarray, y_prob: np.ndarray) -> np.ndarray:
    """
    Thresholds with the highest macro F1, by coordinate ascent from the default ones: in each step,
    the threshold of one class is set to the best of all the possible ones, with the rest fixed.
    The result is a local optimum, never worse than the default thresholds.

    In the log domain, the rule is argmax_c (log(p_c) + b_c), with b_c = -log(t_c)
    """
    n, n_classes = y_prob.shape
    log_prob = np.log(np.clip(y_prob, 1e-12, None))
    true = np.eye(n_classes, dtype=int)[y_true]  # [N, C]
    support = true.sum(axis=0)

    bias = np.zeros(n_classes)
    best_f1 = -1.0
    for _ in range(MAX_ROUNDS):
        improved = False
        for c in range(n_classes):
            # Best class without c. Fragment i is assigned to c if b_c > delta_i
            scores = log_prob + bias
            scores[:, c] = -np.inf
            other = np.argmax(scores, axis=1)
            delta = scores[np.arange(n), other] - log_prob[:, c]
            order = np.argsort(delta)
            delta = delta[order]

            # k = 0, ..., N: the k fragments with the lowest delta are assigned to c
            other = np.eye(n_classes, dtype=int)[other][order]  # [N, C]
            moved_pred = np.vstack([np.zeros(n_classes, dtype=int), np.cumsum(other, axis=0)])
            moved_tp = np.vstack([np.zeros(n_classes, dtype=int), np.cumsum(other * true[order], axis=0)])
            n_pred = moved_pred[-1] - moved_pred  # [N + 1, C]
            tp = moved_tp[-1] - moved_tp
            n_pred[:, c] = np.arange(n + 1)
            tp[:, c] = np.concatenate([[0], np.cumsum(true[order, c])])
            f1 = (2 * tp / np.clip(n_pred + support, 1, None)).mean(axis=1)

            # Fragments with the same delta cannot be separated
            f1[1:-1][np.diff(delta) <= 1e-9] = -1.0

            k = int(np.argmax(f1))
            if f1[k] > best_f1 + 1e-12:
                best_f1 = f1[k]
                improved = True
                if k == 0:
                    bias[c] = delta[0] - 1.0
                elif k == n:
                    bias[c] = delta[-1] + 1.0
                else:
                    bias[c] = (delta[k - 1] + delta[k]) / 2

        if not improved:
            break

    thresholds = np.exp(-(bias - bias.min()))
    return thresholds / thresholds.sum()


def optimize_thresholds(y_true: np.ndarray, y_prob: np.ndarray) -> np.ndarray:
    """
    Optimizes the decision thresholds: the ones with the highest F1 of the positive class (binary)
    or macro F1 (multiclass).

    The F1 obtained with them on the same data is optimistic (they are fitted to it).

    Parameters
    ----------
    y_true: np.ndarray
        True classes, of shape (N,)
    y_prob: np.ndarray
        Probabilities: (N,), of the positive class (binary) or (N, C) (multiclass)

    Returns
    -------
    np.ndarray
        Thresholds, of shape (1,) (binary) or (C,) (multiclass, sum = 1)
    """
    if y_prob.ndim == 1:
        return _optimize_binary(y_true, y_prob)
    return _optimize_multiclass(y_true, y_prob)
