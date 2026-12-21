"""
ensemble.py

Module to build the ensemble of the 2D-CNN classifiers trained in the Cross-Validation folds.
"""


import torch
import torch.nn as nn

from src.models.cnn2d import CNNClassifier_Binary, CNNClassifier_MultiClass, build


class CNNEnsemble(nn.Module):
    """
    Ensemble of classifiers of the same task (soft voting):
        - Probability: mean of the probabilities of the models
        - Decision thresholds: mean of the thresholds of the models

    In the binary task, the ensemble predicts the positive class if mean_k(p_k) >= mean_k(t_k),
    i.e. if mean_k(p_k - t_k) >= 0: the average margin of the models over their own thresholds.

    It has the same interface as the individual models (forward, predict_proba, predict).

    Parameters
    ----------
    models: list[CNNClassifier_MultiClass | CNNClassifier_Binary]
        Classifiers of the ensemble, with their decision thresholds already set
    """
    def __init__(self, models: list[CNNClassifier_MultiClass | CNNClassifier_Binary]):
        super().__init__()

        if not models:
            raise ValueError("The ensemble needs at least one model")
        if len({(type(model), model.thresholds.numel()) for model in models}) > 1:
            raise ValueError("All the models of the ensemble must have the same task")

        self.models = nn.ModuleList(models)
        self.binary = isinstance(models[0], CNNClassifier_Binary)
        self.register_buffer(
            "thresholds", torch.stack([model.thresholds for model in models]).mean(dim=0)
        )

    def _mean_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Mean of the probabilities of the models: (batch, num_classes); binary: (batch,)
        """
        logits = torch.stack([model(x) for model in self.models])
        probs = torch.sigmoid(logits) if self.binary else torch.softmax(logits, dim=-1)
        return probs.mean(dim=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns the logits equivalent to the mean probabilities (their softmax, or sigmoid if
        binary, are the mean probabilities), of shape (batch, num_classes); binary: (batch,)
        """
        proba = self._mean_proba(x)
        if self.binary:
            return torch.logit(proba, eps=1e-7)
        return torch.log(proba.clamp_min(1e-12))

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns the mean of the probabilities of the models: class probabilities, of shape
        (batch, num_classes); binary: probability of the positive class, of shape (batch,).
        The model must be set in eval mode by the caller.
        """
        return self._mean_proba(x)

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns the predicted class, of shape (batch,), with the thresholds of the ensemble (same
        rule as the individual models).
        The model must be set in eval mode by the caller.
        """
        proba = self.predict_proba(x)
        if self.binary:
            return (proba >= self.thresholds).long()
        return torch.argmax(proba / self.thresholds, dim=1)


def build_ensemble(config: dict, n_models: int) -> CNNEnsemble:
    """
    Returns an ensemble of `n_models` classifiers with the same architecture and random weights
    (to load the state_dict of a saved ensemble).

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
