"""
paths.py

Paths of the classification models and their results.

Final models:

classification/models/{model}_ensemble.pt

Results, with one folder per model:

classification/results/{model}/
    optuna/                       Hyperparameter tuning: {model}.db and figures/
    tensorboard/optuna/trial_{n}  TensorBoard logs of the hyperparameter tuning
    tensorboard/cv/fold_{k}       TensorBoard logs of the Cross-Validation
    cv/                           Cross-Validation: .csv files and figures/
    models/cv/                    Model of each fold: {model}_fold_{k}.pt
    test/                         Evaluation of the final model: .csv files and figures/

Statistical comparison of two models (compare_models.py):

classification/results/comparison/{model_a}_vs_{model_b}/   .csv files and figures/

The Optuna study has the same name as the model (e.g., "STFT" or "STFT_binary").
The paths are relative to the root of the project.
"""


from pathlib import Path


CLASSIFICATION_PATH = Path("classification")
RESULTS_PATH = CLASSIFICATION_PATH / "results"
MODELS_PATH = CLASSIFICATION_PATH / "models"


def get_optuna_path(model_name: str) -> Path:
    """
    Folder of the hyperparameter tuning of a model
    """
    return RESULTS_PATH / model_name / "optuna"


def get_study_path(model_name: str) -> Path:
    """
    Database (.db) with the Optuna study of a model
    """
    return get_optuna_path(model_name) / f"{model_name}.db"


def get_tensorboard_path(model_name: str, stage: str) -> Path:
    """
    Folder of the TensorBoard logs of a model in a stage: "optuna" or "cv"
    """
    return RESULTS_PATH / model_name / "tensorboard" / stage


def get_cv_path(model_name: str) -> Path:
    """
    Folder of the Cross-Validation results of a model
    """
    return RESULTS_PATH / model_name / "cv"


def get_test_path(model_name: str) -> Path:
    """
    Folder of the evaluation of the final model on the test set
    """
    return RESULTS_PATH / model_name / "test"


def get_comparison_path(model_a: str, model_b: str) -> Path:
    """
    Folder of the statistical comparison of two models
    """
    return RESULTS_PATH / "comparison" / f"{model_a}_vs_{model_b}"


def get_fold_model_path(model_name: str, fold: int) -> Path:
    """
    File (.pt) of the model trained in a Cross-Validation fold
    """
    return RESULTS_PATH / model_name / "models" / "cv" / f"{model_name}_fold_{fold}.pt"


def get_ensemble_path(model_name: str) -> Path:
    """
    File (.pt) of the final model: ensemble of the models of the folds
    """
    return MODELS_PATH / f"{model_name}_ensemble.pt"
