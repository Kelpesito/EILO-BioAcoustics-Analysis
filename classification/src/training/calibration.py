"""
calibration.py

Module to calibrate the confidence of a trained classifier (temperature scaling).

An overfitted model is overconfident: its logits are larger than those of the other models, so it
would dominate an average of logits. Dividing the logits of each model by its temperature sets all
of them to a common scale (T > 1: overconfident model; T < 1: underconfident).
"""


import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


EPS = 1e-7
MAX_TEMPERATURE = 20.0


def fit_temperature(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """
    Fits the temperature that minimizes the cross-entropy of softmax(z / T + b).

    The bias b of each class absorbs the shift of the probabilities caused by the class weights of
    the loss. Without it, the temperature would be distorted to compensate for this shift. It is not
    returned because it is not needed: it cancels out in the distance to the decision threshold
    (see src/models/ensemble.py).

    Parameters
    ----------
    y_true: np.ndarray
        True classes, of shape (N,)
    y_prob: np.ndarray
        Probabilities: (N,), of the positive class (binary) or (N, C) (multiclass)

    Returns
    -------
    float
        Temperature
    """
    if y_prob.ndim == 1:
        y_prob = np.column_stack([1 - y_prob, y_prob])
    logits = np.log(np.clip(y_prob, EPS, None))
    n, n_classes = logits.shape
    true = np.eye(n_classes)[y_true]

    def loss(params: np.ndarray) -> tuple[float, np.ndarray]:
        """
        Cross-entropy and its gradient. params: 1 / T and the biases (first class: 0)
        """
        scores = params[0] * logits + np.concatenate([[0.0], params[1:]])
        log_prob = scores - logsumexp(scores, axis=1, keepdims=True)
        error = np.exp(log_prob) - true
        gradient = np.concatenate([[(error * logits).sum()], error[:, 1:].sum(axis=0)])
        return -(true * log_prob).sum() / n, gradient / n

    # Convex problem
    bounds = [(1 / MAX_TEMPERATURE, MAX_TEMPERATURE)] + [(None, None)] * (n_classes - 1)
    result = minimize(loss, np.array([1.0] + [0.0] * (n_classes - 1)), jac=True, method="L-BFGS-B", bounds=bounds)

    return float(1 / result.x[0])
