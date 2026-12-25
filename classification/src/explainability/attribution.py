"""
attribution.py

Explainability of the 2D-CNN classifiers of the binary task: which regions of the input spectrogram
change the score of the positive class (Adventitious).

Score s of an image: logit of the positive class minus the logit of the decision threshold
(individual classifier), or score of the ensemble (mean of these distances divided by the
temperatures, see src/models/ensemble.py). s >= 0: Adventitious.

    - Grad-CAM (Selvaraju et al., 2017): activations A_c of a convolutional layer weighted by the mean
      gradient of s over each channel, w_c = mean(ds / dA_c); map = ReLU(sum_c w_c A_c), upsampled to
      the size of the image. In an ensemble, s is a linear combination of the scores of its models,
      so the map is the sum of the maps of its models before the ReLU
    - Occlusion: drop of s when a band of frequencies (rows) or of times (columns) is replaced by 0,
      the mean of the normalized image. It is the value of FreqMask and TimeMask
      (src/data/transforms.py), so the occluded images are similar to the augmented ones of the
      training. Positive drop: the band is evidence of Adventitious

The layer of Grad-CAM is the activation of the last convolution of a convolutional block (before its
MaxPool, twice the resolution of its output): 224 / 2^(depth - 1) pixels per side for the last block.
"""


import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.cnn2d import CNNClassifierBase
from src.models.ensemble import CNNEnsemble


BATCH_SIZE = 32


def score(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    """
    Score s of each image (see the description of the module), of shape (B,)

    Parameters
    ----------
    model: nn.Module
        Binary classifier (CNNClassifier_Binary) or ensemble of binary classifiers, in eval mode
    images: torch.Tensor
        Normalized images, of shape (B, 1, H, W)
    """
    if isinstance(model, CNNEnsemble):
        return model(images)
    return model(images) - torch.logit(model.thresholds)


def _models(model: nn.Module) -> list[CNNClassifierBase]:
    """
    Classifiers of an ensemble, or the classifier itself
    """
    return list(model.models) if isinstance(model, CNNEnsemble) else [model]


def target_layer(model: CNNClassifierBase, block: int = -1, pre_pool: bool = True) -> nn.Module:
    """
    Layer whose output is used by Grad-CAM.

    Parameters
    ----------
    model: CNNClassifierBase
        Individual classifier
    block: int, optional
        Index of the convolutional block (default = -1: the last one)
    pre_pool: bool, optional
        If True (default), activation of the last convolution of the block, before the MaxPool (its
        Dropout2d, the identity in eval mode); else, output of the block

    Returns
    -------
    nn.Module
        The layer
    """
    conv_block = model.encoder[block]
    return conv_block.block[-2] if pre_pool else conv_block


def grad_cam(
        model: nn.Module,
        images: torch.Tensor,
        block: int = -1,
        pre_pool: bool = True,
        sign: int = 1,
        batch_size: int = BATCH_SIZE,
    ) -> tuple[np.ndarray, np.ndarray]:
    """
    Grad-CAM maps of the images (see the description of the module).

    Parameters
    ----------
    model: nn.Module
        Binary classifier or ensemble, in eval mode
    images: torch.Tensor
        Normalized images, of shape (B, 1, H, W), in the device of the model
    block, pre_pool
        Layer of the maps (see `target_layer`)
    sign: int, optional
        1 (default): evidence of Adventitious (gradient of s); -1: evidence of Normal (of -s)
    batch_size: int, optional
        Images per forward and backward pass (default = BATCH_SIZE)

    Returns
    -------
    cams: np.ndarray
        Maps, of shape (B, H, W), not normalized (same units for every image)
    scores: np.ndarray
        Score s of each image, of shape (B,)
    """
    activations = []

    def hook(module, inputs, output):
        output.retain_grad()
        activations.append(output)

    cams, scores = [], []
    handles = [target_layer(m, block, pre_pool).register_forward_hook(hook) for m in _models(model)]
    try:
        for start in range(0, len(images), batch_size):
            activations.clear()
            batch = images[start:start + batch_size]
            with torch.enable_grad():
                s = score(model, batch)
                (sign * s).sum().backward()
            cam = sum((A.grad.mean(dim=(2, 3), keepdim=True) * A).sum(dim=1, keepdim=True) for A in activations)
            cam = F.interpolate(cam.detach(), size=batch.shape[-2:], mode="bilinear", align_corners=False)
            cams.append(torch.relu(cam)[:, 0].cpu())
            scores.append(s.detach().cpu())
            model.zero_grad(set_to_none=True)
    finally:
        for handle in handles:
            handle.remove()
        activations.clear()

    return torch.cat(cams).numpy(), torch.cat(scores).numpy()


@torch.no_grad()
def predict_scores(model: nn.Module, images: torch.Tensor, batch_size: int = BATCH_SIZE) -> np.ndarray:
    """
    Score s of each image, of shape (B,), by batches
    """
    return torch.cat([score(model, images[i:i + batch_size]).cpu() for i in range(0, len(images), batch_size)]).numpy()


def band_edges(size: int, n_bands: int) -> np.ndarray:
    """
    Edges (indices) of `n_bands` contiguous bands of (approximately) equal size, of shape (n_bands + 1,)
    """
    return np.linspace(0, size, n_bands + 1).round().astype(int)


@torch.no_grad()
def occlusion(
        model: nn.Module,
        images: torch.Tensor,
        axis: str,
        n_bands: int = 16,
        fill: float = 0.0,
        batch_size: int = BATCH_SIZE,
    ) -> np.ndarray:
    """
    Drop of the score s when each band of the image is occluded (see the description of the module).

    Parameters
    ----------
    model: nn.Module
        Binary classifier or ensemble, in eval mode
    images: torch.Tensor
        Normalized images, of shape (B, 1, H, W), in the device of the model
    axis: str
        "frequency" (bands of rows, from the top of the image: highest frequencies first) or "time"
        (bands of columns)
    n_bands: int, optional
        Number of bands (default = 16)
    fill: float, optional
        Value of the occluded pixels (default = 0.0, the mean of the normalized image)
    batch_size: int, optional
        Images per forward pass (default = BATCH_SIZE)

    Returns
    -------
    np.ndarray
        s(image) - s(occluded image), of shape (B, n_bands)
    """
    if axis not in ("frequency", "time"):
        raise ValueError(f"axis must be 'frequency' or 'time', got {axis!r}")
    dim = 2 if axis == "frequency" else 3
    edges = band_edges(images.shape[dim], n_bands)

    base = predict_scores(model, images, batch_size)
    drops = np.empty((len(images), n_bands))
    for k in range(n_bands):
        occluded = images.clone()
        occluded.narrow(dim, edges[k], edges[k + 1] - edges[k]).fill_(fill)
        drops[:, k] = base - predict_scores(model, occluded, batch_size)
    return drops


def cam_profiles(cams: np.ndarray, axis: str, normalize: bool = True) -> np.ndarray:
    """
    Profile of the Grad-CAM maps along an axis: mean over the other one.

    Parameters
    ----------
    cams: np.ndarray
        Maps, of shape (B, H, W)
    axis: str
        "frequency" (profile of the rows, from the top of the image) or "time" (of the columns)
    normalize: bool, optional
        If True (default), each profile is divided by its sum (distribution of the attention of the
        image; zero maps stay zero)

    Returns
    -------
    np.ndarray
        Profiles, of shape (B, H) or (B, W)
    """
    profiles = cams.mean(axis=2 if axis == "frequency" else 1)
    if normalize:
        total = profiles.sum(axis=1, keepdims=True)
        profiles = np.divide(profiles, total, out=np.zeros_like(profiles), where=total > 0)
    return profiles
