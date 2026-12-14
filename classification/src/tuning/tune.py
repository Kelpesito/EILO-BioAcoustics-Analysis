"""
tune.py

Module for hyperparameter tuning
"""


from pathlib import Path

import pandas as pd
import torch
from torch.utils.tensorboard import SummaryWriter
import optuna
from optuna.study import Study
from optuna.trial import Trial

from src.models.cnn2d import build
from src.training.train import MAX_EPOCHS, fit
from src.utils.seed import set_seed


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

N_TRIALS = 150
N_STARTUP_TRIALS = 15  # Random trials before the TPE sampler starts (10% of N_TRIALS)

# Hyperband pruner: a single bracket, which keeps approximately the best half of the trials at
# epochs 20, 40, 80 and 160
PRUNER_MIN_RESOURCE = 20  # First epoch with pruning (early stopping can still stop a trial before)
PRUNER_MAX_RESOURCE = 30  # Only sets the number of brackets (1 if < 40), it does not limit the epochs
PRUNER_REDUCTION_FACTOR = 2  # Keep the best 1/2 of the trials at each cut

CLASSIFICATION_PATH = Path("classification")
RESULTS_PATH = CLASSIFICATION_PATH / "results"
RESULTS_OPTUNA_PATH = RESULTS_PATH / "optuna"
TENSORBOARD_OPTUNA_PATH = RESULTS_PATH / "tensorboard" / "optuna"


def create_folder_structure(study_name: str) -> None:
    """
    Create the following folders:
    - classification/results
    - classification/results/optuna
    - classification/results/{study_name}

    Parameters
    ----------
    study_name: str
        Study names
    """
    RESULTS_PATH.mkdir(exist_ok=True)
    RESULTS_OPTUNA_PATH.mkdir(exist_ok=True)
    (RESULTS_OPTUNA_PATH / study_name).mkdir(exist_ok=True)


def log_hparams(writer: SummaryWriter, params: dict, score: float, state: str) -> None:
    """
    Writes the hyperparameters of a trial and its score to TensorBoard (HPARAMS tab), in the same
    run as the trial's training curves. The score is written both as the metric
    `hparam/best_score_ema` and as the hparam column `best_score_ema`.

    Parameters
    ----------
    writer: SummaryWriter
        TensorBoard writer of the trial
    params: dict
        Hyperparameters of the trial
    score: float
        Best smoothed monitored score reached by the trial
    state: str
        Final state of the trial: "complete" or "pruned"
    """
    hparams = {k: (v if v is not None else "None") for k, v in params.items()}
    hparams["state"] = state
    # Also as an hparam column: on Windows the HPARAMS tab does not show the metric values
    # (TensorBoard builds the run name with os.path.join -> "trial_x\\" never matches the run)
    hparams["best_score_ema"] = score
    writer.add_hparams(hparams, {"hparam/best_score_ema": score}, run_name=".")


def objective(
    trial: Trial,
    df: pd.DataFrame,
    df_config: dict[str, str],
    origin: str,
    class_to_idx: dict[str, int],
    fold: int = 1,
    in_channels: int = 1,
    num_classes: int = 7,
    max_epochs: int = MAX_EPOCHS,
    device: torch.device = DEVICE,
) -> float:
    """
    Objective function for hyperparameter tuning:
        1. Select hyperparameters
        2. Build the model
        3. Train the model
        4. Get objective variable: best EMA of validation macro PR-AUC (binary: PR-AUC of the
           positive class) (the same smoothed score that drives ReduceLROnPlateau, EarlyStopping
           and pruning in `fit`)

    The training curves and the hyperparameters of the trial (also if pruned) are logged to
    TensorBoard in classification/results/tensorboard/optuna/{study_name}/trial_{number}.

    The powers of 2 ({...} below) are sampled through their exponent, as `log2_{name}`. The actual
    values of all the hyperparameters are stored in the user attribute "params" of the trial.

    Hyperparameters:
    - **Model hyperparameters:**
        - depth: int [2, 7] (7 is the maximum for a 224x224 input: each block halves it, down to 1x1)
        - base_filters: {8, 16, 32, 64}
        - max_filters: {256, 512, 1024}
        - alpha_leaky_relu: float [0.001, 0.3] log
        - embedding_dim: {32, 64, 128, 256, 512, 1024}
        - hidden_dim: {32, 64, 128, 256, 512, 1024}
        - dropout_cnn: float [0.0, 0.1]
        - dropout_fc: float [0.0, 0.4]

    - **Training hyperparameters:**
        - batch_size: {16, 32, 64, 128}
        - lr_max: float [5e-5, 1e-3] log
        # - lr_min_ratio: float [3e-3, 1e-1] log
        # - num_epochs: int [20, 100]
        - weight_decay: float [5e-5, 5e-2] log
        - optimizer_name: "adamw" (fixed)
        - loss_name: "fl" (fixed)
        - gamma_focal: float [0.0, 4.0]
    
    Parameters
    ----------
    trial: Trial
        Trial information for hyperparameter tuning
    df: pd.DataFrame
        The DataFrame containing the data information
    df_config: dict[str, str]
        Dictionary with the name of the columns containing the image path names ("image_col"), the
        labels ("label_col") and the fold idx ("fold_col").
    origin: str
        Path with the input images
    class_to_idx: dict[str, int]
        Dictionary relating the original label to ordinal encoding label
    fold: int, optional
        Value of fold to analize in validation (default = 1)
    in_channels: int, optional
        Number of input channels (default = 1)
    num_classes: int, optional
        Number of output classes (default = 7; 1 or 2: binary classifier, see `is_binary`)
    max_epochs: int, optional
        Number of epochs to train for so long (default = MAX_EPOCHS)
    device: torch.device, optional
        The device object ("cuda" or "cpu") (default = DEVICE)
    
    Returns
    -------
    float
        Objective variable: best EMA of validation macro PR-AUC (binary: PR-AUC of the positive class)
    """
    
    set_seed()
    # Powers of 2 are sampled through their exponent, so that the sampler knows their order

    # Model hyperparameters
    depth = trial.suggest_int("depth", 2, 7)
    base_filters = 2 ** trial.suggest_int("log2_base_filters", 3, 6)  # 8 to 64
    max_filters = 2 ** trial.suggest_int("log2_max_filters", 8, 10)  # 256 to 1024
    alpha_leaky_relu = trial.suggest_float("alpha_leaky_relu", 0.001, 0.3, log=True)
    embedding_dim = 2 ** trial.suggest_int("log2_embedding_dim", 5, 10)  # 32 to 1024
    hidden_dim = 2 ** trial.suggest_int("log2_hidden_dim", 5, 10)  # 32 to 1024
    dropout_cnn = trial.suggest_float("dropout_cnn", 0.0, 0.1)
    dropout_fc = trial.suggest_float("dropout_fc", 0.0, 0.4)
    
    # Training hyperparameters
    batch_size = 2 ** trial.suggest_int("log2_batch_size", 4, 7)  # 16 to 128
    lr_max = trial.suggest_float("lr_max", 5e-5, 1e-3, log=True)
    # lr_min_ratio = trial.suggest_float("lr_min_ratio", 3e-3, 1e-1, log=True)
    # num_epochs = trial.suggest_int("num_epochs", 20, 100)
    weight_decay = trial.suggest_float("weight_decay", 5e-5, 5e-2, log=True)
    optimizer_name = "adamw"
    loss_name = "fl"
    gamma_focal = trial.suggest_float("gamma_focal", 0.0, 4.0)
        
    params = {
        "depth": depth,
        "base_filters": base_filters,
        "max_filters": max_filters,
        "alpha_leaky_relu": alpha_leaky_relu,
        "embedding_dim": embedding_dim,
        "hidden_dim": hidden_dim,
        "dropout_cnn": dropout_cnn,
        "dropout_fc": dropout_fc,
        "batch_size": batch_size,
        "lr_max": lr_max,
        # "lr_min_ratio": lr_min_ratio,
        # "num_epochs": num_epochs,
        "weight_decay": weight_decay,
        "optimizer_name": optimizer_name,
        "loss_name": loss_name,
        "gamma_focal": gamma_focal if loss_name == "fl" else None,
    }
    # trial.params has the exponents (log2_*): keep the actual values, as expected by `train_cv`
    trial.set_user_attr("params", params)
    
        
    # Build the model
    model = build(
        depth=depth,
        base_filters=base_filters,
        alpha_leaky_relu=alpha_leaky_relu,
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
        dropout_cnn=dropout_cnn,
        dropout_fc=dropout_fc,
        in_channels=in_channels,
        num_classes=num_classes,
        max_filters=max_filters,
    ).to(device)

    # Train the model
    log_dir = TENSORBOARD_OPTUNA_PATH / trial.study.study_name / f"trial_{trial.number}"
    with SummaryWriter(log_dir=log_dir) as writer:
        try:
            _, final_metrics = fit(
                model=model,
                df=df,
                origin=origin,
                fold=fold,
                df_config=df_config,
                params=params,
                num_classes=num_classes,
                class_to_idx=class_to_idx,
                writer=writer,
                max_epochs=max_epochs,
                device=device,
                trial=trial,
            )
        except optuna.TrialPruned:
            # Best smoothed score reached before pruning (stored by `fit`)
            log_hparams(writer, params, trial.user_attrs["best_score_ema"], "pruned")
            raise

        log_hparams(writer, params, final_metrics["best_score_ema"], "complete")

    return final_metrics["best_score_ema"]


def tune(
    df: pd.DataFrame,
    df_config: dict[str, str],
    origin: str,
    class_to_idx: dict[str, int],
    study_name: str,
    fold: int = 1,
    n_trials: int = N_TRIALS,
    in_channels: int = 1,
    num_classes: int = 7,
    max_epochs: int = MAX_EPOCHS,
    device: torch.device = DEVICE,
    save: bool = False,
) -> Study:
    """
    Creates and optimizes and Optuna's hyperparameter tuning study.

    Parameters
    ----------
    df: pd.DataFrame
        The DataFrame containing the data information
    df_config: dict[str, str]
        Dictionary with the name of the columns containing the image path names ("image_col"), the
        labels ("label_col") and the fold idx ("fold_col").
    origin: str
        Path with the input images
    class_to_idx: dict[str, int]
        Dictionary relating the original label to ordinal encoding label
    study_name: str
        Study names 
    fold: int, optional
        Value of fold to analize in validation (default = 1)
    n_trials: int, optional
        Number of trials in the study
    in_channels: int, optional
        Number of input channels (default = 1)
    num_classes: int, optional
        Number of output classes (default = 7; 1 or 2: binary classifier, see `is_binary`)
    max_epochs: int, optional
        Number of epochs to train for so long (default = MAX_EPOCHS)
    device: torch.device, optional
        The device object ("cuda" or "cpu") (default = DEVICE)
    save: bool, optional
        Whether to save the study or not (default = False)
    """
    if save:
        create_folder_structure(study_name)
    
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
    study = optuna.create_study(
        study_name=study_name,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=N_STARTUP_TRIALS),
        pruner=optuna.pruners.HyperbandPruner(
            min_resource=PRUNER_MIN_RESOURCE,
            max_resource=PRUNER_MAX_RESOURCE,
            reduction_factor=PRUNER_REDUCTION_FACTOR,
        ),
        storage=f"sqlite:///{RESULTS_OPTUNA_PATH / study_name / study_name}.db" if save else None,
        load_if_exists=True,
    )
    
    study.optimize(
        lambda trial: objective(
            trial=trial,
            df=df,
            df_config=df_config,
            origin=origin,
            class_to_idx=class_to_idx,
            fold=fold,
            in_channels=in_channels,
            num_classes=num_classes,
            max_epochs=max_epochs,
            device=device,
        ),
        n_trials=n_trials,
        show_progress_bar=True,
    )
    
    print("Best score (EMA of PR-AUC):", study.best_value)
    print("Best params:")
    for param, value in study.best_trial.user_attrs["params"].items():
        print(f"{param}: {value}")

    return study


def with_actual_values(study: Study) -> Study:
    """
    Returns an in-memory copy of the study (only for visualization) with the actual values of the
    hyperparameters sampled through their exponent: log2_{name} = k -> {name} = 2^k.
    They are set as categorical, so that the axes of the figures only show the possible values.

    Parameters
    ----------
    study: Study
        The Optuna study (it is not modified)

    Returns
    -------
    Study
        Copy of the study with the actual values
    """
    actual = optuna.create_study(study_name=study.study_name, direction=study.direction)
    for trial in study.get_trials(deepcopy=True):
        params, distributions = {}, {}
        for name, value in trial.params.items():
            dist = trial.distributions[name]
            if name.startswith("log2_"):
                name, value = name.removeprefix("log2_"), 2 ** value
                dist = optuna.distributions.CategoricalDistribution(
                    [2 ** k for k in range(dist.low, dist.high + 1)]
                )
            params[name], distributions[name] = value, dist
        trial.params, trial.distributions = params, distributions
        actual.add_trial(trial)

    return actual
