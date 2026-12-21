"""
checkpoint.py

Util functions to save and load trained models (individual classifiers and ensembles).

Each file contains everything needed to rebuild the model:
    - config: arguments of `build` (src/models/cnn2d.py)
    - n_models: number of models of the ensemble (None if it is an individual classifier)
    - class_to_idx: dictionary relating the original label to ordinal encoding label
    - state_dict: weights and decision thresholds
"""


from pathlib import Path

import torch
import torch.nn as nn

from src.models.cnn2d import build
from src.models.ensemble import CNNEnsemble, build_ensemble


def save_model(model: nn.Module, path: Path, config: dict, class_to_idx: dict[str, int]) -> None:
    """
    Saves a model, with its decision thresholds (if the file exists, it is overwritten).

    Parameters
    ----------
    model: nn.Module
        Individual classifier or ensemble
    path: Path
        Output file (.pt)
    config: dict
        Arguments of `build` used to create the model (or each model of the ensemble)
    class_to_idx: dict[str, int]
        Dictionary relating the original label to ordinal encoding label
    """
    torch.save(
        {
            "config": config,
            "n_models": len(model.models) if isinstance(model, CNNEnsemble) else None,
            "class_to_idx": class_to_idx,
            "state_dict": model.state_dict(),
        },
        path,
    )


def load_model(path: Path, device: torch.device | str = "cpu") -> tuple[nn.Module, dict]:
    """
    Loads a model saved with `save_model`, in eval mode.

    Parameters
    ----------
    path: Path
        File of the model (.pt)
    device: torch.device | str, optional
        The device where the model is loaded (default = "cpu")

    Returns
    -------
    model: nn.Module
        Individual classifier or ensemble, with its weights and decision thresholds
    checkpoint: dict
        Content of the file ("config", "n_models", "class_to_idx" and "state_dict")
    """
    checkpoint = torch.load(path, map_location=device, weights_only=True)

    if checkpoint["n_models"] is None:
        model = build(**checkpoint["config"])
    else:
        model = build_ensemble(checkpoint["config"], checkpoint["n_models"])
    model.load_state_dict(checkpoint["state_dict"])

    return model.to(device).eval(), checkpoint
