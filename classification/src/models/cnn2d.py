"""
cnn2d.py

Module to build 2D-CNN classifiers (multiclass and binary).
"""


from collections.abc import Sequence

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """
    A convolutional block:
    Conv2D -> BatchNorm -> LeakyReLU -> Dropout ->
    Conv2D -> BatchNorm -> LeakyReLU -> Dropout -> MaxPool

    Parameters
    ----------
    in_channels: int
        Number of 2D channels of input
    out_channels: int
        Number of 2D channels of output
    alpha_leaky_relu: float, optional
        Slope of negative values in LeakyReLU (default = 0.01)
    dropout: float, optional
        Dropout value (default = 0.0)
    """
    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            alpha_leaky_relu: float = 0.01,
            dropout: float = 0.0
        ):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=alpha_leaky_relu, inplace=True),
            nn.Dropout2d(dropout),

            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=alpha_leaky_relu, inplace=True),
            nn.Dropout2d(dropout),

            nn.MaxPool2d(kernel_size=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Performs a forward pass through the convolutional block
        """
        return self.block(x)


class CNNClassifierBase(nn.Module):
    """
    Encoder -> embedding -> classifier stack shared by the multiclass and binary classifiers:
    n x ConvBlock -> AdaptiveAvgPool + Flatten -> Linear + BatchNorm (embedding)
    -> LeakyReLU -> Linear + BatchNorm + LeakyReLU + Dropout -> Linear (logits)

    Parameters
    ----------
    depth: int
        Number of convolutional blocks
    base_filters: int
        Number of filters in the initial convolutional block.
        The number of filters doubles at every convolutional block, up to max_filters.
    alpha_leaky_relu: float
        Slope of negative values in LeakyReLU
    embedding_dim: int
        Number of features of the embedding
    hidden_dim: int
        Number of neurons in the hidden layer
    dropout_cnn: float
        Dropout value for convolutional layers
    dropout_fc: float
        Dropout value for fully connected layers
    in_channels: int
        Number of input channels
    out_features: int
        Number of logits returned by the last linear layer
    max_filters: int, optional
        Maximum number of filters of a convolutional block (default = 1024)
    """
    def __init__(
        self,
        depth: int,
        base_filters: int,
        alpha_leaky_relu: float,
        embedding_dim: int,
        hidden_dim: int,
        dropout_cnn: float,
        dropout_fc: float,
        in_channels: int,
        out_features: int,
        max_filters: int = 1024,
    ):
        super().__init__()

        if depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth}")

        filters = [min(base_filters * (2 ** i), max_filters) for i in range(depth)]

        ## Convolutional blocks

        current_channels = in_channels
        blocks = []
        for f in filters:
            blocks.append(
                ConvBlock(current_channels, f, alpha_leaky_relu=alpha_leaky_relu, dropout=dropout_cnn)
            )
            current_channels = f

        self.encoder = nn.Sequential(*blocks)

        ## Embedding head

        self.feature_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(filters[-1], embedding_dim),
            nn.BatchNorm1d(embedding_dim),
        )

        ## Classifier head

        self.classifier = nn.Sequential(
            nn.LeakyReLU(negative_slope=alpha_leaky_relu),
            nn.Linear(embedding_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(negative_slope=alpha_leaky_relu, inplace=True),
            nn.Dropout(dropout_fc),

            nn.Linear(hidden_dim, out_features),
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Performs a forward pass through the encoder and returns the feature embedding,
        of shape (batch, embedding_dim)
        """
        x = self.encoder(x)
        x = self.feature_head(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Performs a forward pass through the classifier and returns the logits,
        of shape (batch, out_features)
        """
        features = self.forward_features(x)
        logits = self.classifier(features)
        return logits

    def set_thresholds(self, thresholds: Sequence[float]) -> None:
        """
        Sets the decision thresholds used by `predict` (stored in the state_dict of the model)

        Parameters
        ----------
        thresholds: Sequence[float]
            Decision thresholds: one per class (multiclass) or only the one of the positive class
            (binary)
        """
        thresholds = torch.as_tensor(
            thresholds, dtype=self.thresholds.dtype, device=self.thresholds.device
        )
        if thresholds.shape != self.thresholds.shape:
            raise ValueError(
                f"Expected {self.thresholds.numel()} threshold(s), got {tuple(thresholds.shape)}"
            )
        self.thresholds.copy_(thresholds)


class CNNClassifier_MultiClass(CNNClassifierBase):
    """
    A multiclass classifier (one logit per class, for a softmax-based loss):
    n x ConvBlock -> AdaptiveAvgPool + Flatten -> Linear + BatchNorm (embedding)
    -> LeakyReLU -> Linear + BatchNorm + LeakyReLU + Dropout -> Linear (logits)

    Parameters
    ----------
    depth: int
        Number of convolutional blocks
    base_filters: int
        Number of filters in the initial convolutional block.
        The number of filters doubles at every convolutional block, up to max_filters.
    alpha_leaky_relu: float
        Slope of negative values in LeakyReLU
    embedding_dim: int
        Number of features of the embedding
    hidden_dim: int
        Number of neurons in the hidden layer
    dropout_cnn: float
        Dropout value for convolutional layers
    dropout_fc: float
        Dropout value for fully connected layers
    in_channels: int, optional
        Number of input channels (default = 1)
    num_classes: int, optional
        Number of output classes (default = 7)
    max_filters: int, optional
        Maximum number of filters of a convolutional block (default = 1024)
    """
    def __init__(
        self,
        depth: int,
        base_filters: int,
        alpha_leaky_relu: float,
        embedding_dim: int,
        hidden_dim: int,
        dropout_cnn: float,
        dropout_fc: float,
        in_channels: int = 1,
        num_classes: int = 7,
        max_filters: int = 1024,
    ):
        if num_classes < 2:
            raise ValueError(
                f"num_classes must be >= 2, got {num_classes} (use CNNClassifier_Binary instead)"
            )

        super().__init__(
            depth,
            base_filters,
            alpha_leaky_relu,
            embedding_dim,
            hidden_dim,
            dropout_cnn,
            dropout_fc,
            in_channels=in_channels,
            out_features=num_classes,
            max_filters=max_filters,
        )
        # Decision thresholds (default: equal for every class, i.e. argmax of the probabilities)
        self.register_buffer("thresholds", torch.full((num_classes,), 1 / num_classes))

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Performs a forward pass through the classifier, applies softmax and returns the
        class probabilities, of shape (batch, num_classes).
        The model must be set in eval mode by the caller.
        """
        logits = self.forward(x)
        return torch.softmax(logits, dim=1)

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Performs a forward pass through the classifier and returns the predicted class,
        of shape (batch,): the one with the highest probability / threshold ratio (with the default
        thresholds, the most probable class).
        The model must be set in eval mode by the caller.
        """
        proba = self.predict_proba(x)
        return torch.argmax(proba / self.thresholds, dim=1)


class CNNClassifier_Binary(CNNClassifierBase):
    """
    A binary classifier (a single logit for the positive class, for a sigmoid-based loss,
    e.g. BCEWithLogitsLoss with float targets of shape (batch,)):
    n x ConvBlock -> AdaptiveAvgPool + Flatten -> Linear + BatchNorm (embedding)
    -> LeakyReLU -> Linear + BatchNorm + LeakyReLU + Dropout -> Linear (logit)

    Parameters
    ----------
    depth: int
        Number of convolutional blocks
    base_filters: int
        Number of filters in the initial convolutional block.
        The number of filters doubles at every convolutional block, up to max_filters.
    alpha_leaky_relu: float
        Slope of negative values in LeakyReLU
    embedding_dim: int
        Number of features of the embedding
    hidden_dim: int
        Number of neurons in the hidden layer
    dropout_cnn: float
        Dropout value for convolutional layers
    dropout_fc: float
        Dropout value for fully connected layers
    in_channels: int, optional
        Number of input channels (default = 1)
    max_filters: int, optional
        Maximum number of filters of a convolutional block (default = 1024)
    """
    def __init__(
        self,
        depth: int,
        base_filters: int,
        alpha_leaky_relu: float,
        embedding_dim: int,
        hidden_dim: int,
        dropout_cnn: float,
        dropout_fc: float,
        in_channels: int = 1,
        max_filters: int = 1024,
    ):
        super().__init__(
            depth,
            base_filters,
            alpha_leaky_relu,
            embedding_dim,
            hidden_dim,
            dropout_cnn,
            dropout_fc,
            in_channels=in_channels,
            out_features=1,
            max_filters=max_filters,
        )
        # Decision threshold of the positive class
        self.register_buffer("thresholds", torch.full((1,), 0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Performs a forward pass through the classifier and returns the logit of the
        positive class, of shape (batch,)
        """
        return super().forward(x).squeeze(1)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Performs a forward pass through the classifier, applies sigmoid and returns the
        probability of the positive class, of shape (batch,).
        The model must be set in eval mode by the caller.
        """
        logits = self.forward(x)
        return torch.sigmoid(logits)

    @torch.no_grad()
    def predict(self, x: torch.Tensor, threshold: float | None = None) -> torch.Tensor:
        """
        Performs a forward pass through the classifier and returns the predicted class,
        of shape (batch,): 1 if the probability of the positive class is >= threshold, else 0.
        If threshold is None, the one stored in the model is used (0.5 by default).
        The model must be set in eval mode by the caller.
        """
        proba = self.predict_proba(x)
        return (proba >= (self.thresholds if threshold is None else threshold)).long()


def is_binary(num_classes: int) -> bool:
    """
    Whether a number of output classes corresponds to the binary classifier (single logit).
    Shared by `build` and the training pipeline (loss function and metrics).

    Parameters
    ----------
    num_classes: int
        Number of output classes

    Returns
    -------
    bool
        True if num_classes is 1 or 2
    """
    return num_classes in (1, 2)


def build(
    depth: int,
    base_filters: int,
    alpha_leaky_relu: float,
    embedding_dim: int,
    hidden_dim: int,
    dropout_cnn: float,
    dropout_fc: float,
    in_channels: int = 1,
    num_classes: int = 7,
    max_filters: int = 1024,
) -> CNNClassifier_MultiClass | CNNClassifier_Binary:
    """
    Given the parameters of the classifier, returns the instance model:
    CNNClassifier_Binary (single logit) if num_classes is 1 or 2, else CNNClassifier_MultiClass.

    Parameters
    ----------
    depth: int
        Number of convolutional blocks
    base_filters: int
        Number of filters in the initial convolutional block.
        The number of filters doubles at every convolutional block, up to max_filters.
    alpha_leaky_relu: float
        Slope of negative values in LeakyReLU
    embedding_dim: int
        Number of features of the embedding
    hidden_dim: int
        Number of neurons in the hidden layer
    dropout_cnn: float
        Dropout value for convolutional layers
    dropout_fc: float
        Dropout value for fully connected layers
    in_channels: int, optional
        Number of input channels (default = 1)
    num_classes: int, optional
        Number of output classes (default = 7): 1 or 2 builds the binary classifier,
        >= 3 builds the multiclass classifier
    max_filters: int, optional
        Maximum number of filters of a convolutional block (default = 1024)

    Returns
    -------
    CNNClassifier_MultiClass | CNNClassifier_Binary
        Instance model
    """
    kwargs = dict(
        depth=depth,
        base_filters=base_filters,
        alpha_leaky_relu=alpha_leaky_relu,
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
        dropout_cnn=dropout_cnn,
        dropout_fc=dropout_fc,
        in_channels=in_channels,
        max_filters=max_filters,
    )

    if is_binary(num_classes):
        return CNNClassifier_Binary(**kwargs)

    return CNNClassifier_MultiClass(**kwargs, num_classes=num_classes)
