"""
pre_process_fragments.py

DATASET PREPARATION PIPELINE (5/7)
----------------------------------
Pre-processes each fragment and saves it as a .wav, ready for the computation of the RTFs (get_rtf.py):
    - Transient (click) removal (see src/remove_noise.py)
    - Duration normalization to 2 seconds (SEGMENT_DURATION):
        - If duration < 2 seconds: cyclic padding (the signal is repeated n times, consecutive copies joined
          with an equal-power crossfade of FADE_DURATION) and a random 2-second segment is selected (seeded
          per fragment: SEED + fragment id)
        - If duration >= 2 seconds: the 2-second window with the most energy is selected (energy filter)
    - Standardization (z-score)

Requires (4/7):
    dataset/dataset/audio/{x}.wav

Generates:
    dataset/dataset/preprocessed/{x}.wav

Execution:
    python dataset/pre_process_fragments.py
"""


import argparse
from functools import partial
from multiprocessing import Pool
from pathlib import Path
import os
import random

import numpy as np
from tqdm import tqdm
import soundfile as sf

from src.remove_noise import remove_noise


SEGMENT_DURATION = 2.0  # seconds
SEED = 42  # Base seed for the random window selection (per-fragment seed: SEED + fragment id)
CHUNKSIZE = 1  # Fragments sent to each worker per batch
SUBTYPE = "FLOAT"  # .wav format: 32-bit float (the default PCM_16 clips the values outside [-1, 1] and quantizes)
FADE_DURATION = 0.01  # s. Crossfade between consecutive copies of the cyclic padding (at most 1/4 of the fragment)

# Paths
DATASET_PATH = Path("dataset")
DATASET_DATASET_PATH = DATASET_PATH / "dataset"
FRAGMENTS_PATH = DATASET_DATASET_PATH / "audio"
PREPROCESSED_PATH = DATASET_DATASET_PATH / "preprocessed"
PREPROCESSED_NO_DENOISE_PATH = DATASET_DATASET_PATH / "preprocessed_no_denoise"  # Without transient removal


def get_preprocessed_path(denoise: bool = True) -> Path:
    """
    Folder of the pre-processed fragments: PREPROCESSED_PATH, or PREPROCESSED_NO_DENOISE_PATH without
    transient removal.

    Parameters
    ----------
    denoise: bool, optional
        Whether the transient removal is applied (default = True)

    Returns
    -------
    Path
        The folder
    """
    return PREPROCESSED_PATH if denoise else PREPROCESSED_NO_DENOISE_PATH


def create_folder_structure(denoise: bool = True) -> None:
    """
    Creates the folder of the pre-processed fragments (see get_preprocessed_path), if it does not exist.

    Parameters
    ----------
    denoise: bool, optional
        Whether the transient removal is applied (default = True)
    """
    get_preprocessed_path(denoise).mkdir(exist_ok=True)


def cyclic_pad_crossfade(signal: np.ndarray, n_target: int, fs: float,
                         fade_duration: float = FADE_DURATION) -> np.ndarray:
    """
    Repeats the signal cyclically, joining consecutive copies with an equal-power
    crossfade (sin/cos) to avoid discontinuities (clicks) at the junctions.

    Parameters
    ----------
    signal: np.ndarray
        Fragment to repeat
    n_target: int
        Desired length (samples) of the window that will be extracted afterwards
    fs: float
        Sampling frequency (Hz)
    fade_duration: float
        Crossfade duration (s)

    Returns
    -------
    out: np.ndarray
        Padded signal, with length >= n_target + len(signal), so that a window of
        n_target samples can start at any point of the first period
    """
    L = len(signal)
    fade = min(int(round(fade_duration * fs)), L // 4)  # Never more than 1/4 of the fragment
    hop = L - fade  # New samples contributed by each copy

    # Equal-power windows: w_in**2 + w_out**2 = 1 at every sample
    t = (np.arange(fade) + 0.5) / fade if fade > 0 else np.empty(0)
    w_in = np.sin(0.5 * np.pi * t)   # Fade in: 0 -> 1
    w_out = w_in[::-1]               # Fade out: 1 -> 0 (= cos)

    n_rep = int(np.ceil((n_target + L - fade) / hop))
    out = np.zeros(hop * n_rep + fade)

    for k in range(n_rep):
        seg = signal.astype(float)   # Copy
        if k > 0:
            seg[:fade] *= w_in       # Fade in (except the first copy)
        if k < n_rep - 1:
            seg[L - fade:] *= w_out  # Fade out (except the last copy)
        out[k * hop : k * hop + L] += seg  # Overlap-add

    return out


def cyclic_padding(signal: np.ndarray, fs: float, rng: random.Random) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Duration normalization of a fragment shorter than SEGMENT_DURATION: cyclic padding with crossfade (see
    cyclic_pad_crossfade) and selection of a random SEGMENT_DURATION window, starting within the first copy.

    Parameters
    ----------
    signal: np.ndarray
        The fragment
    fs: float
        Sample frequency
    rng: random.Random
        Random generator for the start of the window (seeded per fragment)

    Returns
    -------
    window: np.ndarray
        The selected SEGMENT_DURATION window
    cyclic: np.ndarray
        The padded signal
    start: int
        First sample of the window in cyclic
    """
    N = int(round(SEGMENT_DURATION * fs))
    cyclic = cyclic_pad_crossfade(signal, N, fs)

    # Select randomly a SEGMENT_DURATION window (starting within the first period)
    start = rng.randint(0, len(signal) - 1)
    window = cyclic[start : start + N]

    return window, cyclic, start


def most_energetic_window(signal: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Duration normalization of a fragment of at least SEGMENT_DURATION: selection of the SEGMENT_DURATION window
    with the most energy (energy filter: signal**2 convolved with a SEGMENT_DURATION moving sum).

    Parameters
    ----------
    signal: np.ndarray
        The fragment
    fs: float
        Sample frequency

    Returns
    -------
    window: np.ndarray
        The selected SEGMENT_DURATION window
    energy: np.ndarray
        Output of the energy filter ("full" convolution: energy[k] = energy of the window ending at sample k)
    ini: int
        First sample of the window in signal
    """
    N = int(SEGMENT_DURATION*fs)

    # Energy filter
    energy = np.convolve(signal**2, np.ones(N), mode="full")
    valid = energy[N-1 : len(signal)]  # Samples representing full windows in signal
    i_max = int(np.argmax(valid)) + N  # Most energetic window (last sample)

    ini = i_max - N
    fin = i_max
    window = signal[ini:fin]

    return window, energy, ini


def standardize(signal: np.ndarray) -> np.ndarray:
    """
    Standardization (z-score): zero mean and unit standard deviation.

    Parameters
    ----------
    signal: np.ndarray
        The signal

    Returns
    -------
    np.ndarray
        The standardized signal
    """
    mu = signal.mean()
    sigma = signal.std()

    return (signal - mu) / sigma


def pre_process(signal, fs, rng: random.Random, denoise: bool = True):
    """
    Pre-processes a fragment: transient (click) removal, duration normalization to SEGMENT_DURATION
    (cyclic padding + random window if shorter, most energetic window otherwise) and standardization.

    Parameters
    ----------
    signal: np.ndarray
        The fragment
    fs: float
        Sample frequency
    rng: random.Random
        Random generator for the window of the cyclic padding (seeded per fragment)
    denoise: bool, optional
        Whether the transient removal is applied (default = True)

    Returns
    -------
    pre_signal: np.ndarray
        The pre-processed fragment (SEGMENT_DURATION seconds, z-score)
    """
    # Transient (click) removal
    if denoise:
        signal = remove_noise(signal, fs)

    # Duration normalization
    duration = len(signal)/fs
    if duration < SEGMENT_DURATION:  # Cyclic padding with crossfade
        pre_signal, _, _ = cyclic_padding(signal, fs, rng)
    else:  # Select the most energetic window (SEGMENT_DURATION)
        pre_signal, _, _ = most_energetic_window(signal, fs)

    # Standardization
    return standardize(pre_signal)


def pre_process_file(file: str, denoise: bool = True) -> None:
    """
    Pre-processes a single fragment and saves it as .wav (see get_preprocessed_path).

    Parameters
    ----------
    file: str
        Fragment file name (.wav), relative to FRAGMENTS_PATH
    denoise: bool, optional
        Whether the transient removal is applied (default = True)
    """
    name = Path(file).stem
    wav_file = FRAGMENTS_PATH / file

    # Open file .wav
    signal, fs = sf.read(wav_file)

    # Pre-process fragment (seeded per fragment: reproducible regardless of processing order)
    rng = random.Random(SEED + int(name))
    pre_signal = pre_process(signal, fs, rng, denoise)

    # Save .wav
    sf.write(get_preprocessed_path(denoise) / f"{name}.wav", pre_signal, fs, subtype=SUBTYPE)


def pre_process_fragments(denoise: bool = True) -> None:
    """
    Pre-processes every fragment of FRAGMENTS_PATH and saves them (see get_preprocessed_path). The fragments
    are processed in parallel, one per worker process.

    Parameters
    ----------
    denoise: bool, optional
        Whether the transient removal is applied (default = True)
    """
    files = sorted(os.listdir(FRAGMENTS_PATH))
    worker = partial(pre_process_file, denoise=denoise)

    with Pool() as pool:  # As many workers as CPU cores
        results = pool.imap_unordered(worker, files, chunksize=CHUNKSIZE)
        for _ in tqdm(results, total=len(files), desc="Pre-processing signals"):
            pass

    
def main():
    parser = argparse.ArgumentParser(description="Pre-process the fragments and save them")
    parser.add_argument("--no-denoise", action="store_true", help="Do not apply the transient removal")
    denoise = not parser.parse_args().no_denoise

    # Create folder if it does not exists
    print("\nSetting up folder structure\n")
    create_folder_structure(denoise)
    
    # Preprocess signals
    pre_process_fragments(denoise)
    print()
    
if __name__ == "__main__":
    main()
    