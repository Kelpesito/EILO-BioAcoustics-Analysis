"""
ensemble.py

Module to build the ensemble of the 2D-CNN classifiers trained in the Cross-Validation folds.
"""


import torch
import torch.nn as nn

from src.models.cnn2d import CNNClassifier_Binary, CNNClassifier_MultiClass, build


class CNNEnsemble(nn.Module):
    """
    Ensemble of classifiers of the same task. Each model gives a score to each class, its distance
    to the decision threshold in the logit domain, divided by the temperature of the model:
        - Binary: s_k = (z_k - logit(t_k)) / T_k
        - Multiclass: s_kc = (log(p_kc) - log(t_kc)) / T_k

    The score of the ensemble is the mean of the scores of the models. It predicts the positive class
    if s >= 0 (binary) or the class with the highest s_c (multiclass). With a single model, the
    predictions are the ones of the model with its own thresholds.

    The temperatures set the logits of all the models to a common scale, so that the overconfident
    ones do not dominate the mean (see src/training/calibration.py).

    It has the same interface as the individual models (forward, predict_proba, predict). The
    thresholds are already included in the scores, so the ones of the ensemble are the default ones:
    0.5 (binary) or 1 / C (multiclass).

    Parameters
    ----------
    models: list[CNNClassifier_MultiClass | CNNClassifier_Binary]
        Classifiers of the ensemble, with their decision thresholds already set
    temperatures: list[float] | None, optional
        Temperature of each model (default = None: 1 for all of them)
    """
    def __init__(
            self,
            models: list[CNNClassifier_MultiClass | CNNClassifier_Binary],
            temperatures: list[float] | None = None,
        ):
        super().__init__()

        if not models:
            raise ValueError("The ensemble needs at least one model")
        if len({(type(model), model.thresholds.numel()) for model in models}) > 1:
            raise ValueError("All the models of the ensemble must have the same task")
        if temperatures is None:
            temperatures = [1.0] * len(models)
        if len(temperatures) != len(models) or min(temperatures) <= 0:
            raise ValueError("The ensemble needs one positive temperature per model")

        self.models = nn.ModuleList(models)
        self.binary = isinstance(models[0], CNNClassifier_Binary)
        self.register_buffer("temperatures", torch.tensor(temperatures, dtype=torch.float32))
        n_thresholds = models[0].thresholds.numel()
        self.register_buffer(
            "thresholds", torch.full((n_thresholds,), 0.5 if self.binary else 1 / n_thresholds)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns the scores (mean of the distances of the models to their thresholds), of shape
        (batch, num_classes); binary: (batch,)
        """
        scores = []
        for model, temperature in zip(self.models, self.temperatures):
            logits = model(x)
            if self.binary:
                distance = logits - torch.logit(model.thresholds)
            else:
                distance = torch.log_softmax(logits, dim=-1) - torch.log(model.thresholds)
            scores.append(distance / temperature)
        return torch.stack(scores).mean(dim=0)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns the scores between 0 and 1: their softmax, of shape (batch, num_classes); binary:
        their sigmoid, of shape (batch,), where 0.5 is the decision threshold. They are not
        calibrated probabilities.
        The model must be set in eval mode by the caller.
        """
        scores = self.forward(x)
        return torch.sigmoid(scores) if self.binary else torch.softmax(scores, dim=-1)

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns the predicted class, of shape (batch,).
        The model must be set in eval mode by the caller.
        """
        scores = self.forward(x)
        return (scores >= 0).long() if self.binary else torch.argmax(scores, dim=1)


def build_ensemble(config: dict, n_models: int) -> CNNEnsemble:
    """
    Returns an ensemble of `n_models` classifiers with the same architecture and random weights
    (to load the state_dict of a saved ensemble, with its thresholds and temperatures).

    Parameters
    ----------
    config: dict
        Arguments of `build` (src/models/cnn2d.py)
    n_models: int
        Number of models of the ensemble

    Returns
    -------
    CNNEnsemble
        Instance model
    """
    return CNNEnsemble([build(**config) for _ in range(n_models)])
