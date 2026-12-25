"""
hyperparameter_tuning.py

TRAINING CLASSIFIER PIPELINE (1/?)
----------------------------------
Performs the hyperparameter tuning of the classification model (2D-CNN) with Optuna (TPE sampler +
Hyperband pruner), taking as input the desired Time-Frequency Representation (RTF) of each
fragment. Each trial is trained on the training folds and evaluated on one validation fold
(fold 1). The objective variable is the best EMA of the validation macro PR-AUC (binary: PR-AUC
of the Adventitious class) (see src/tuning/tune.py).

Two classification tasks are available:
    - multiclass: the 4 classes of FILTERED_IDX ("label" column), 2D-CNN with one logit per class
    - binary: Normal vs. Adventitious (BINARY_IDX, "category" column), 2D-CNN with a single logit

The study is named after the RTF type ({study} = {type}) for the multiclass task, and after the RTF
type with a "_binary" suffix ({study} = {type}_binary) for the binary task.

Requires:
    classification/splits/splits.csv
    dataset/dataset/{RTF}/{x}.tiff

Generates:
    classification/results/{study}/tensorboard/optuna/trial_{n}
        TensorBoard logs of each trial (training curves and hyperparameters)
    If --save:
        classification/results/{study}/optuna/{study}.db
            Optuna study (if it already exists, the study is resumed)
        classification/results/{study}/optuna/figures/{figure}.{png, svg, html}
            Optuna figures: optimization_history, param_importances, intermediate_values,
            parallel_coordinate and slice

Execution:
    python classification/hyperparameter_tuning.py -t <type> [-c <classification>] [-s]
        - type: RTF used as input of the model:
            - STFT
            - STFT_no_denoise
            - STFT_dB
        - classification: classification task (default = multiclass):
            - multiclass
            - binary
        --s, --save: Save the Optuna study and its figures
"""


import argparse
from pathlib import Path

import pandas as pd
import optuna
import optuna.visualization as vis
import plotly.graph_objects as go

from src.data.class_to_idx import BINARY_IDX, FILTERED_IDX
from src.training.summary import TUNING_FOLD
from src.tuning.tune import tune, with_actual_values
from src.utils.paths import CLASSIFICATION_PATH, get_optuna_path


# Config
DF_CONFIG = {
    "image_col": "id",
    "label_col": "label",
    "fold_col": "fold",
}
N_TRIALS = 150  # Number of trials for hyperparameter tuning
IMPORTANCE_SEED = 42  # Seed of the hyperparameter importances (fANOVA, based on random forests)
N_TOP_PARAMS = 5  # Number of hyperparameters in the parallel_coordinate and slice figures

# Classification tasks: label dictionary, label column and suffix of the study name
TASKS = {
    "multiclass": {"class_to_idx": FILTERED_IDX, "label_col": "label", "suffix": ""},
    "binary": {"class_to_idx": BINARY_IDX, "label_col": "category", "suffix": "_binary"},
}

# Representaciones Tiempo-Frecuencia disponibles
RTFS = ["STFT", "STFT_no_denoise", "STFT_dB"]  # STFT_no_denoise: STFT without transient removal; STFT_dB: log amplitude

# Paths
SPLITS_PATH = CLASSIFICATION_PATH / "splits" / "splits.csv"

DATASET_PATH = Path("dataset")
DATASET_DATASET_PATH = DATASET_PATH / "dataset"
SPECTROGRAMS_PATH = DATASET_DATASET_PATH / "spectrogram"

PATHS = {
    "STFT": SPECTROGRAMS_PATH,
    "STFT_no_denoise": DATASET_DATASET_PATH / "spectrogram_no_denoise",
    "STFT_dB": DATASET_DATASET_PATH / "spectrogram_dB",
}


def print_save_warning(file: str, error: Exception) -> None:
    """
    Prints a warning with the reason why a figure could not be saved.

    Parameters
    ----------
    file: str
        Name of the file that could not be saved
    error: Exception
        Error raised when saving it
    """
    # Only the first line: the message of kaleido when Chrome is missing has several
    reason = (str(error).strip().splitlines() or [""])[0]
    print(f"WARNING: {file} not saved ({type(error).__name__}: {reason})", flush=True)


def save_figure(
        fig: go.Figure,
        output_dir: Path,
        filename: str,
        formats: tuple[str]=("png", "svg", "html"),
        scale=5
    ) -> None:
    """
    Saves a Plotly figure (the kind returned by optuna.visualization functions) in various formats. 
    If a format cannot be saved (e.g. "png" and "svg" require Google Chrome), a warning is printed
    and the remaining ones are still saved.

    Parameters
    ----------
    fig: go.Figure
        Plotly figure (go.Figure) returned by optuna.visualization.plot_*

    output_dir: Path
        Directory where the files will be saved
    filename: str
        Base filename, without extension
    formats: tuple[str], optional
        Any combination of "png", "svg", "html" (default = ("png", "svg", "html")).
    scale: int, optional
        Resolution factor for PNG (default = 5).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if "png" in formats:
        print(f"Saving {filename}.png...", flush=True)
        try:
            fig.write_image(output_dir / f"{filename}.png", scale=scale)
        except Exception as error:
            print_save_warning(f"{filename}.png", error)

    if "svg" in formats:
        print(f"Saving {filename}.svg...", flush=True)
        try:
            fig.write_image(output_dir / f"{filename}.svg")
        except Exception as error:
            print_save_warning(f"{filename}.svg", error)

    if "html" in formats:
        print(f"Saving {filename}.html...", flush=True)
        # Versión interactiva: zoom, hover con valores exactos, pan, etc.
        try:
            fig.write_html(output_dir / f"{filename}.html", include_plotlyjs="cdn")
        except Exception as error:
            print_save_warning(f"{filename}.html", error)


def save_figures(study: optuna.study.Study, study_name: str) -> None:
    """
    Saves the figures generated by Optuna for hyperparameter tuning, with the actual values of the
    hyperparameters sampled through their exponent (see `with_actual_values`).

    The parallel_coordinate and slice figures only show the N_TOP_PARAMS most important
    hyperparameters, with the same importances as the param_importances figure (fixed seed).

    Parameters
    ----------
    study: optuna.study.Study
        The Optuna study object containing the results of the hyperparameter tuning.
    study_name: str
        Name of the study (e.g., "STFT" or "STFT_binary"), the folder where the figures are saved
    """

    FIGURES_PATH = get_optuna_path(study_name) / "figures"

    study_actual = with_actual_values(study)
    # Fixed seed: same importances in every figure and execution
    evaluator = optuna.importance.FanovaImportanceEvaluator(seed=IMPORTANCE_SEED)

    # Generate Figures
    fig1 = vis.plot_optimization_history(study)
    # Importances computed with the sampled values (exponents of the powers of 2)
    fig2 = vis.plot_param_importances(study, evaluator=evaluator)
    fig2.for_each_trace(lambda trace: trace.update(y=[name.removeprefix("log2_") for name in trace.y]))
    fig3 = vis.plot_intermediate_values(study)
    importances = optuna.importance.get_param_importances(study, evaluator=evaluator)
    top_params = [name.removeprefix("log2_") for name in list(importances)[:N_TOP_PARAMS]]
    fig4 = vis.plot_parallel_coordinate(study_actual, params=top_params)
    fig5 = vis.plot_slice(study_actual, params=top_params)

    # Save Figures
    save_figure(fig1, FIGURES_PATH, "optimization_history")
    save_figure(fig2, FIGURES_PATH, "param_importances")
    save_figure(fig3, FIGURES_PATH, "intermediate_values")
    save_figure(fig4, FIGURES_PATH, "parallel_coordinate")
    save_figure(fig5, FIGURES_PATH, "slice")


def hyperparameter_tuning(rtf_type: str, task: str, save: bool) -> None:
    """
    Performs the hyperparameter tuning of the classification model for the given RTF and
    classification task:
        1. Load the data splits
        2. Create and optimize the Optuna study (N_TRIALS trials, validation on fold 1), named as
           the RTF type (+ the suffix of the task)
        3. If `save`, save the figures of the study

    Parameters
    ----------
    rtf_type: str
        The type of RTF (e.g., "STFT") used as input of the model
    task: str
        Classification task: "multiclass" or "binary" (see TASKS)
    save: bool
        Whether to save the Optuna study and its figures or not
    """
    task_config = TASKS[task]
    class_to_idx = task_config["class_to_idx"]
    df_config = {**DF_CONFIG, "label_col": task_config["label_col"]}
    study_name = f"{rtf_type}{task_config['suffix']}"

    # Load data
    print("Loading data...")
    df = pd.read_csv(SPLITS_PATH)

    origin = PATHS[rtf_type]  # Origin folder for the input model

    study = tune(
        df=df,
        df_config=df_config,
        origin=origin,
        class_to_idx=class_to_idx,
        study_name=study_name,
        fold=TUNING_FOLD,
        n_trials=N_TRIALS,
        in_channels=1,
        num_classes=len(class_to_idx),
        save=save,
    )

    if save:
        save_figures(study, study_name)


def main():
    print()
    parser = argparse.ArgumentParser(description="Perform hyperparameter tuning for classification model, given the input")
    parser.add_argument("-t", "--type", required=True, choices=RTFS, help="Type of RTF used as input of the model")
    parser.add_argument("-c", "--classification", required=False, choices=list(TASKS), default="multiclass", help="Classification task (default = multiclass)")
    parser.add_argument("-s", "--save", required=False, action="store_true", help="Whether to save the results or not")
    args = parser.parse_args()
    rtf = args.type
    task = args.classification
    save = args.save

    hyperparameter_tuning(rtf, task, save)

    
if __name__ == "__main__":
    main()
