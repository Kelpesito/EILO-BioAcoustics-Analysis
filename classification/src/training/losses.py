import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    r"""
    The Focal Loss implementation. 

    Focal Loss is defined as:
        FL = \sum_{i=1}^K -\alpha_i * (1-p_i)^\gamma * \log(p_i)
    
    where p_i is the model's estimated probability for the true class,
    gamma >= 0 is the focusing parameter that down-weights easy examples
    (high p_t), and alpha_t is an optional per-class weighting factor
    used to address class imbalance.

    Parameters
    ----------
    gamma: float
        Gamma hyperparameter
    alpha: torch.Tensor
        Class weights
    reduction: str, optional
        Type of reduction: "mean" or "sum" (default = "mean")
    """
    def __init__(
        self,
        gamma: float,
        alpha: torch.Tensor | None = None,
        reduction: str = "mean"
    ):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        if alpha is not None:
            self.register_buffer("alpha", alpha)
        else:
            self.alpha = None
    
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # logits: [B, C], targets: [B] (class indices, not one-hot)
        log_probs = F.log_softmax(logits, dim=1)            # [B, C]
        probs = log_probs.exp()                             # [B, C]

        # Select the log-probability and prob of the true class for each sample
        log_pt = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)  # [B]
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)          # [B]

        focal_term = (1 - pt) ** self.gamma
        loss = -focal_term * log_pt                          # [B]

        alpha_t = None
        if self.alpha is not None:
            alpha_t = self.alpha.gather(0, targets)          # [B]
            loss = alpha_t * loss

        if self.reduction == "mean":
            # Weighted mean (normalized by the sum of weights used), matching
            # nn.CrossEntropyLoss(weight=...) behavior, so alpha doesn't rescale the loss/gradient.
            if alpha_t is not None:
                return loss.sum() / alpha_t.sum()
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss  # "none"


class BinaryFocalLoss(nn.Module):
    r"""
    The Focal Loss implementation for a binary classifier with a single logit z (positive class).

    Binary Focal Loss is defined as:
        FL = -\alpha_t * (1-p_t)^\gamma * \log(p_t)

    where p_t = \sigma(z) if the target is 1 and p_t = 1 - \sigma(z) if it is 0, gamma >= 0 is the
    focusing parameter that down-weights easy examples (high p_t), and alpha_t is an optional
    per-class weighting factor used to address class imbalance.

    With gamma = 0 it is the weighted binary cross-entropy, equal to nn.CrossEntropyLoss(weight=alpha)
    of a 2-class model with logits (0, z), and to FocalLoss with 2 classes.

    Parameters
    ----------
    gamma: float
        Gamma hyperparameter
    alpha: torch.Tensor
        Class weights, of shape (2,): (negative class, positive class)
    reduction: str, optional
        Type of reduction: "mean" or "sum" (default = "mean")
    """
    def __init__(
        self,
        gamma: float,
        alpha: torch.Tensor | None = None,
        reduction: str = "mean"
    ):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        if alpha is not None:
            if alpha.numel() != 2:
                raise ValueError(f"alpha must have 2 elements, got {alpha.numel()}")
            self.register_buffer("alpha", alpha)
        else:
            self.alpha = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # logits: [B] (logit of the positive class), targets: [B] (class indices: 0 or 1)
        z_t = torch.where(targets == 1, logits, -logits)    # [B], logit of the true class
        log_pt = F.logsigmoid(z_t)                          # [B], log(p_t)
        log_1m_pt = F.logsigmoid(-z_t)                      # [B], log(1 - p_t), numerically stable

        focal_term = torch.exp(self.gamma * log_1m_pt)      # [B], (1 - p_t)^gamma
        loss = -focal_term * log_pt                         # [B]

        alpha_t = None
        if self.alpha is not None:
            alpha_t = self.alpha.gather(0, targets.long())  # [B]
            loss = alpha_t * loss

        if self.reduction == "mean":
            # Weighted mean (normalized by the sum of weights used), as in FocalLoss
            if alpha_t is not None:
                return loss.sum() / alpha_t.sum()
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss  # "none"
