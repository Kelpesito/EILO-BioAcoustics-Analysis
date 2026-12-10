"""
build_loss.py

Util function to build the loss function
"""


import torch.nn as nn

from src.training.losses import BinaryFocalLoss, FocalLoss


def build_loss_function(**kwargs) -> nn.Module:
    """
    Returns a loss function object by its name and arguments, if needed.

    Loss functions available:
    - "ce": CrossEntropyLoss (binary: BinaryFocalLoss with gamma = 0, i.e. weighted binary
      cross-entropy)
    - "fl": FocalLoss (binary: BinaryFocalLoss)

    If a "class_weights" tensor is passed, it is used to weight the loss per class to handle
    class imbalance ("weight" for CrossEntropyLoss, "alpha" for FocalLoss and BinaryFocalLoss).

    If "binary" is True, the loss expects the single logit of the binary classifier
    (CNNClassifier_Binary), of shape (batch,), instead of one logit per class.

    Returns
    -------
    nn.Module
        The loss function
    """
    class_weights = kwargs.get("class_weights")
    binary = kwargs.get("binary", False)

    match kwargs["loss_name"]:
        case "ce":
            if binary:
                return BinaryFocalLoss(0.0, alpha=class_weights)
            return nn.CrossEntropyLoss(weight=class_weights)

        case "fl":
            if binary:
                return BinaryFocalLoss(kwargs["gamma_focal"], alpha=class_weights)
            return FocalLoss(kwargs["gamma_focal"], alpha=class_weights)

    raise ValueError(f"Unknown loss function: {kwargs["loss_name"]}")
