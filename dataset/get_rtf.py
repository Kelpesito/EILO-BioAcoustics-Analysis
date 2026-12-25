"""
get_rtf.py

DATASET PREPARATION PIPELINE (6/7)
----------------------------------
Generates a folder with the desired Time-Frequency Representation (RTF) of each pre-processed fragment
(transient removal, 2 seconds and z-score: see pre_process_fragments.py).

Requires (5/7):
    dataset/dataset/preprocessed/{x}.wav (STFT_no_denoise: dataset/dataset/preprocessed_no_denoise/{x}.wav)

Generates:
    dataset/dataset/{RTF folder}/{x}.tiff

Execution:
    python dataset/get_rtf.py -t <type>
        - type: Desired RTF files to obtain:
            - STFT: linear amplitude -> spectrogram/
            - STFT_no_denoise: STFT without the transient removal -> spectrogram_no_denoise/
            - STFT_dB: log (dB) amplitude -> spectrogram_dB/
"""


import argparse
from functools import partial
from multiprocessing import Pool
from pathlib import Path
import os

from tqdm import tqdm
import soundfile as sf
import tifffile

from src.calculate_rtf import calculate_rtf


CHUNKSIZE = 1  # Fragments sent to each worker per batch

# Representaciones Tiempo-Frecuencia disponibles
RTFS = ["STFT", "STFT_no_denoise", "STFT_dB"]  # STFT_no_denoise: STFT without transient removal; STFT_dB: log amplitude

# Paths
DATASET_PATH = Path("dataset")
DATASET_DATASET_PATH = DATASET_PATH / "dataset"
PREPROCESSED_PATH = DATASET_DATASET_PATH / "preprocessed"
PREPROCESSED_NO_DENOISE_PATH = DATASET_DATASET_PATH / "preprocessed_no_denoise"
SPECTROGRAMS_PATH = DATASET_DATASET_PATH / "spectrogram"

PATHS = {
    "STFT": SPECTROGRAMS_PATH,
    "STFT_no_denoise": DATASET_DATASET_PATH / "spectrogram_no_denoise",
    "STFT_dB": DATASET_DATASET_PATH / "spectrogram_dB",
}

# Pre-processed fragments and RTF computed (see src/calculate_rtf.py) of each type
SOURCES = {
    "STFT": (PREPROCESSED_PATH, "STFT"),
    "STFT_no_denoise": (PREPROCESSED_NO_DENOISE_PATH, "STFT"),
    "STFT_dB": (PREPROCESSED_PATH, "STFT_dB"),
}


def create_folder(rtf_type: str) -> Path:
    """
    Given the name (key) of a folder, corresponding to a RTF, creates it and returns its path.
    
    Parameter
    ---------
    rtf_type: str
        The desired RTF type to generate
    
    Returns
    -------
    path: Path
        The folder path for the RTF images 
    """
    path = PATHS[rtf_type]
    path.mkdir(exist_ok=True)
    
    return path


def process_file(file: str, rtf_type: str, path: Path) -> None:
    """
    Calculates the desired rtf of a single fragment and saves it in the corresponding folder as
    .tiff.

    Parameters
    ----------
    file: str
        Pre-processed fragment file name (.wav), relative to the folder of the pre-processed fragments (SOURCES)
    rtf_type: str
        The desired RTF type to generate
    path: Path
        The folder path for the RTF images
    """
    name = Path(file).stem
    preprocessed_path, rtf_function = SOURCES[rtf_type]
    wav_file = preprocessed_path / file

    # Open file .wav
    signal, fs = sf.read(wav_file)

    # Calculate RTF
    rtf = calculate_rtf(rtf_function, signal, fs)

    # Save RTF
    tifffile.imwrite(f"{path / name}.tiff", rtf)


def get_RTFs(rtf_type: str, path: Path) -> None:
    """
    For each fragment, it calculates the desired rtf and saves them in the corresponding folder as
    .tiff. The fragments are processed in parallel, one per worker process.

    Parameters
    ----------
    rtf_type: str
        The desired RTF type to generate
    path: Path
        The folder path for the RTF images
    """
    files = sorted(os.listdir(SOURCES[rtf_type][0]))
    worker = partial(process_file, rtf_type=rtf_type, path=path)

    with Pool() as pool:  # As many workers as CPU cores
        results = pool.imap_unordered(worker, files, chunksize=CHUNKSIZE)
        for _ in tqdm(results, total=len(files), desc=f"Generating {rtf_type}"):
            pass

    
def main():
    print()
    parser = argparse.ArgumentParser(description="Calculate Time-Frequency representations and save them")
    parser.add_argument("-t", "--type", required=True, choices=RTFS, help="Type of RTF to generate")
    args = parser.parse_args()
    rtf = args.type
    
    # Create folder if it does not exists
    print("Setting up folder")
    path = create_folder(rtf)
    
    # Extract RTF
    get_RTFs(rtf, path)
    print()
    
if __name__ == "__main__":
    main()
    