"""
data.py

Models, images and axes for the explainability of the classifiers (see attribution.py).

The time and frequency axes of the images are computed with the parameters of the STFT of
dataset/src/calculate_rtf.py and of the pre-processing of dataset/pre_process_fragments.py, which
must match the constants below. The image is flipped vertically: its first row is the highest
frequency.
"""


from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import torch
import torch.nn as nn
from scipy.signal import ShortTimeFFT
from scipy.signal.windows import hann

from src.data.transforms import IMG_SIZE, get_deterministic_transforms
from src.explainability.attribution import band_edges
from src.utils.checkpoint import load_model
from src.utils.paths import get_ensemble_path, get_fold_model_path


# Must match dataset/pre_process_fragments.py and dataset/src/calculate_rtf.py
FS = 4000  # Sampling frequency of the fragments (Hz)
SEGMENT_DURATION = 2.0  # Duration of the fragments (s)
WINDOW = 400  # Samples per window of the STFT
HOP = 10  # Hop size of the STFT (samples)
NFFT = 2048  # Samples of the FFT
FMIN, FMAX = 50, 1050  # Frequencies of the spectrogram (Hz)


def image_axes(size: int = IMG_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """
    Time and frequency of the columns and rows of an image.

    Parameters
    ----------
    size: int, optional
        Pixels per side of the image (default = IMG_SIZE)

    Returns
    -------
    time: np.ndarray
        Time of each column (s), of shape (size,): centres of the windows of the STFT, from the
        first one (centred before the start of the fragment) to the last one
    frequency: np.ndarray
        Frequency of each row (Hz), of shape (size,), decreasing (first row: highest frequency)
    """
    stft = ShortTimeFFT(hann(WINDOW), HOP, FS, mfft=NFFT)
    t = stft.t(int(round(SEGMENT_DURATION * FS)))
    f = stft.f[(stft.f >= FMIN) & (stft.f <= FMAX)]
    return np.linspace(t[0], t[-1], size), np.linspace(f[-1], f[0], size)


def band_centers(n_bands: int, axis: str, size: int = IMG_SIZE) -> np.ndarray:
    """
    Time (s) or frequency (Hz) of the centre of each band of `attribution.occlusion`, in the same
    order (frequency: decreasing), of shape (n_bands,)
    """
    values = image_axes(size)[0 if axis == "time" else 1]
    edges = band_edges(size, n_bands)
    return np.array([values[edges[k]:edges[k + 1]].mean() for k in range(n_bands)])


@lru_cache(maxsize=None)
def get_model(model_name: str, fold: int | None = None, device: str = "cpu") -> nn.Module:
    """
    Final model (ensemble) or model of a cross-validation fold, in eval mode (cached).

    Parameters
    ----------
    model_name: str
        Name of the model (e.g. "STFT_binary")
    fold: int | None, optional
        Fold of the cross-validation (default = None: the ensemble). The validation fragments of a
        fold must be explained with its model: the ensemble was trained with them
    device: str, optional
        Device of the model (default = "cpu")

    Returns
    -------
    nn.Module
        The model
    """
    path = get_ensemble_path(model_name) if fold is None else get_fold_model_path(model_name, fold)
    if not path.is_file():
        raise FileNotFoundError(f"Model not found: {path} (run it from the project root)")
    model, _ = load_model(path, device)
    return model


def load_images(ids, origin: Path, device: str = "cpu") -> tuple[np.ndarray, torch.Tensor]:
    """
    Images of the fragments, as stored and as the input of the models.

    Parameters
    ----------
    ids: Iterable
        Ids of the fragments
    origin: Path
        Folder of the images ({id}.tiff)
    device: str, optional
        Device of the normalized images (default = "cpu")

    Returns
    -------
    raw: np.ndarray
        Stored images, of shape (B, H, W)
    images: torch.Tensor
        Images after the deterministic transforms of the training (resize and normalization of each
        image), of shape (B, 1, H, W)
    """
    transform = get_deterministic_transforms(None, None, IMG_SIZE)
    raw = np.stack([tifffile.imread(Path(origin) / f"{fragment_id}.tiff") for fragment_id in ids])
    images = torch.stack([transform(image) for image in raw]).to(device)
    return raw, images


def apply_by_model(
        fragments: pd.DataFrame,
        model_name: str,
        origin: Path,
        function: Callable,
        device: str = "cpu",
    ) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    """
    Applies a function of `attribution` (e.g. grad_cam or occlusion) to some fragments, each one with
    the model that has not been trained with it: the model of its fold (column "fold" from 1, as in
    cv_predictions.csv) or the ensemble (test set: no column "fold", or fold -1).

    Parameters
    ----------
    fragments: pd.DataFrame
        Fragments, with the columns "id" and, optionally, "fold"
    model_name: str
        Name of the model (e.g. "STFT_binary")
    origin: Path
        Folder of the images ({id}.tiff)
    function: Callable
        function(model, images) -> np.ndarray or tuple of np.ndarray, each one with the fragments
        in its first dimension
    device: str, optional
        Device of the models and the images (default = "cpu")

    Returns
    -------
    raw: np.ndarray
        Stored images, of shape (B, H, W), in the order of `fragments`
    outputs: tuple[np.ndarray, ...]
        Outputs of `function`, in the order of `fragments`
    """
    raw, images = load_images(fragments["id"], origin, device)
    folds = fragments["fold"].to_numpy() if "fold" in fragments else np.full(len(fragments), -1)
    outputs = None
    for fold in np.unique(folds):
        idx = np.flatnonzero(folds == fold)
        model = get_model(model_name, None if fold == -1 else int(fold), device)
        result = function(model, images[idx])
        result = result if isinstance(result, tuple) else (result,)
        if outputs is None:
            outputs = [np.empty((len(fragments), *r.shape[1:]), dtype=r.dtype) for r in result]
        for output, r in zip(outputs, result):
            output[idx] = r
    return raw, tuple(outputs)
