"""
save_study_figures.py

Saves the Optuna figures of a hyperparameter tuning study that is already stored, without training
any trial. It is the last step of `hyperparameter_tuning.py --save`, useful if the figures could not
be generated at the end of the tuning (e.g. Chrome, required by kaleido, was not installed).
The study is only read, not modified.

Requires:
    classification/results/{study}/optuna/{study}.db
    Google Chrome (.png and .svg figures). To install it: plotly_get_chrome

Generates:
    classification/results/{study}/optuna/figures/{figure}.{png, svg, html}
        Optuna figures: optimization_history, param_importances, intermediate_values,
        parallel_coordinate and slice

Execution:
    python classification/save_study_figures.py -t <type> [-c <classification>]
        - type: RTF used as input of the model:
            - STFT
            - STFT_no_denoise
            - STFT_dB
        - classification: classification task (default = multiclass):
            - multiclass
            - binary
"""


import argparse
from collections import Counter

import optuna

from hyperparameter_tuning import RTFS, TASKS, save_figures
from src.utils.paths import get_optuna_path, get_study_path


def load_study(study_name: str) -> optuna.study.Study:
    """
    Loads a stored Optuna study.

    Parameters
    ----------
    study_name: str
        Name of the study (e.g., "STFT" or "STFT_binary")

    Returns
    -------
    optuna.study.Study
        The stored study
    """
    db_path = get_study_path(study_name)
    # SQLite would create an empty database if the file did not exist
    if not db_path.is_file():
        raise FileNotFoundError(f"Study not found: {db_path} (run it from the project root)")

    return optuna.load_study(study_name=study_name, storage=f"sqlite:///{db_path}")


def save_study_figures(rtf_type: str, task: str) -> None:
    """
    Loads the study of the given RTF and classification task and saves its figures.

    Parameters
    ----------
    rtf_type: str
        The type of RTF (e.g., "STFT") used as input of the model
    task: str
        Classification task: "multiclass" or "binary" (see TASKS)
    """
    study_name = f"{rtf_type}{TASKS[task]['suffix']}"
    study = load_study(study_name)

    states = Counter(trial.state.name for trial in study.trials)
    print(f"Study {study_name}: {len(study.trials)} trials {dict(states)}")
    print(f"Best score (EMA of PR-AUC): {study.best_value} (trial {study.best_trial.number})")
    print("Best params:")
    for param, value in study.best_trial.user_attrs["params"].items():
        print(f"{param}: {value}")

    save_figures(study, study_name)
    print(f"Figures folder: {get_optuna_path(study_name) / 'figures'}")


def main():
    print()
    parser = argparse.ArgumentParser(description="Save the figures of a stored hyperparameter tuning study")
    parser.add_argument("-t", "--type", required=True, choices=RTFS, help="Type of RTF used as input of the model")
    parser.add_argument("-c", "--classification", required=False, choices=list(TASKS), default="multiclass", help="Classification task (default = multiclass)")
    args = parser.parse_args()

    save_study_figures(args.type, args.classification)


if __name__ == "__main__":
    main()
