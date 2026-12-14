"""
train.py

Module with the utilities to perform a training of a model or a cross-validation analysis
"""


from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, balanced_accuracy_score, matthews_corrcoef, precision_recall_fscore_support
import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import optuna
from optuna.trial import Trial
from tqdm.auto import tqdm

from src.data.dataloaders import get_dataloaders
from src.models.cnn2d import build, is_binary
from src.utils.build_loss import build_loss_function
from src.utils.build_optimizer import build_optimizer
from src.utils.build_scheduler import build_scheduler
from src.utils.seed import set_seed

from .callbacks.early_stopping import EarlyStopping
from .callbacks.ema import EMA


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

WARMUP_EPOCHS = 5
MAX_EPOCHS = 120
IMG_SIZE = 224

# Monitored metric (ReduceLROnPlateau, EarlyStopping and Optuna): EMA of validation macro PR-AUC
# (binary: PR-AUC of the positive class)
MONITOR_METRIC = "pr_auc"
EMA_ALPHA = 0.25  # Smoothing factor of the EMA (bias-corrected, see callbacks/ema.py)
MIN_DELTA = 1e-3  # Minimum improvement of the monitored metric (ReduceLROnPlateau and EarlyStopping)

EARLYSTOPPING_PATIENCE = 15

REDUCELR_FACTOR = 0.25
REDUCELR_PATIENCE = 5
REDUCELR_COOLDOWN = 2

CLASSIFICATION_PATH = Path("classification")
RESULTS_PATH = CLASSIFICATION_PATH / "results"
RESULTS_CV_PATH = RESULTS_PATH / "cv"
TENSORBOARD_CV_PATH = RESULTS_PATH / "tensorboard" / "cv"
MODELS_PATH = CLASSIFICATION_PATH / "models"
MODELS_CV_PATH = MODELS_PATH / "cv"


def create_folder_structure(model_name: str) -> None:
    """
    Creates the following folders:
    - classification/results
    - classification/results/cv
    - classification/results/cv/{model_name}
    - classification/models
    - classification/models/cv
    - classification/models/cv/{model_name}

    Parameter
    ---------
    model_name: str
        Model name
    """
    RESULTS_PATH.mkdir(exist_ok=True)
    RESULTS_CV_PATH.mkdir(exist_ok=True)
    (RESULTS_CV_PATH / model_name).mkdir(exist_ok=True)
    
    MODELS_PATH.mkdir(exist_ok=True)
    MODELS_CV_PATH.mkdir(exist_ok=True)
    (MODELS_CV_PATH / model_name).mkdir(exist_ok=True)


def train_one_epoch(
        model: nn.Module, 
        loader: DataLoader, 
        criterion: nn.Module, 
        optimizer: Optimizer, 
        device: torch.device = DEVICE
    ) -> float:
    """
    Performs one training epoch. For each batch:
        1. Perform a forward pass -> logits
        2. Calculate the loss
        3. Perform backward pass -> gradients
        4. Perform a step of the optimizerr
        5. Compute the new loss
    
    Parameters
    ----------
    model: nn.Module
        The Deep Learning model to be trained
    loader: DataLoader
        The training DataLoader
    criterion: nn.Module
        The loss function
    optimizer: Optimizer
        The Optimizer algorithm
    device: torch.device, optional
        The device object ("cuda" or "cpu") (default = DEVICE)
    
    Returns
    -------
    float
        Reduced loss
    """
    model.train()
    total_loss = 0.0
    for images, labels in tqdm(loader, desc="[Train]", leave=False, unit="batch"):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        
        logits = model(images)
        loss = criterion(logits, labels)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * images.size(0)
    
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    num_classes: int,
    class_to_idx: dict[str, int],
    device: torch.device = DEVICE
) -> dict:
    """
    Evaluates a Deep Learning model. 
        1. For each batch:
            1. Perform a forward pass -> logits
            2. Calculate the loss
            3. Calculate the probabilities: logits -> probs (softmax; binary: sigmoid of the single
               logit p, expanded to (1 - p, p))
        2. Calculate the predictions: probs -> pred (argmax; binary: p >= 0.5)
        3. Calculate metrics (binary: per-class, F1 and accuracy metrics over both classes; PR-AUC
           of the positive class)

    Parameters
    ----------
    model: nn.Module
        The Deep Learning model to be evaluated
    loader: DataLoader
        The evaluation DataLoader
    criterion: nn.Module
        The loss function
    num_classes: int
        Number of output classes (1 or 2: binary classifier, see `is_binary`)
    class_to_idx: dict[str, int]
        Dictionary relating the original label to ordinal encoding label
    device: torch.device, optional
        The device object ("cuda" or "cpu") (default = DEVICE)

    Returns
    -------
    metrics: dict
        Dictionary with:
        - loss: float
            Evaluation loss
        - balanced_accuracy: float
            Evaluation balanced accuracy
        - f1_macro: float
            Evaluation macro F1
        - f1_weighted: float
            Evaluation weighted F1
        - mcc: float
            Evaluation Mathew's Correlation Coefficient
        - pr_auc: float
            Evaluation macro PR-AUC (binary: PR-AUC of the positive class)
        - f1_per_class: dict
            Evaluation F1 score for each class
        - pr_auc_per_class: dict
            Evaluation PR-AUC (one-vs-rest average precision) for each class
        - support_per_class: dict
            Support value for each class
    """
    model.eval()

    binary = is_binary(num_classes)
    n_labels = 2 if binary else num_classes  # Number of classes in the metrics

    total_loss = 0.0
    all_labels = []
    all_probs = []

    for images, labels in tqdm(loader, desc="[Eval]", leave=False, unit="batch"):
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        loss = criterion(logits, labels)
        if binary:
            p = torch.sigmoid(logits)                   # [B], probability of the positive class
            probs = torch.stack([1 - p, p], dim=1)      # [B, 2]
        else:
            probs = torch.softmax(logits, dim=1)        # [B, C]

        total_loss += loss.item() * images.size(0)
        all_labels.append(labels.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(all_labels)
    y_prob = np.concatenate(all_probs)
    if binary:
        y_pred = (y_prob[:, 1] >= 0.5).astype(int)
    else:
        y_pred = np.argmax(y_prob, axis=1)

    idx_to_class = {v: k for k, v in class_to_idx.items()}
    labels_order = [idx_to_class[i] for i in range(n_labels)]

    _, _, f1_per_class, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(n_labels)), zero_division=0
    )

    pr_auc_per_class = average_precision_score(np.eye(n_labels)[y_true], y_prob, average=None)

    # Macro PR-AUC; binary: PR-AUC of the positive class only (the Normal one is reported per class)
    pr_auc = pr_auc_per_class[1] if binary else pr_auc_per_class.mean()

    metrics = {
        "loss": total_loss / len(loader.dataset),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "pr_auc": pr_auc,
        "f1_per_class": dict(zip(labels_order, f1_per_class)),
        "pr_auc_per_class": dict(zip(labels_order, pr_auc_per_class)),
        "support_per_class": dict(zip(labels_order, support)),
    }

    return metrics


def format_per_class(
    metrics_dict: dict[str, float],
    support_dict: dict[str, int],
    show_prevalence: bool = False,
) -> str:
    """
    Helper function to write metrics by class.

    Parameters
    ----------
    metrics_dict: dict[str, float]
        Dictionary where the keys are the names of each class and the values are the metric values
    support_dict: dict[str, int]
        Dictionary where the keys are the names of each class and the values are the number of rows
        of that class
    show_prevalence: bool
        If True, report the class prevalence p = n / N (the PR-AUC of a random classifier) instead
        of the support n

    Returns
    -------
    str
        The formatted verbose to report the metric by class
    """
    total = sum(support_dict.values())
    return " | ".join(
        f"{cls}: {metrics_dict[cls]:.2f} (p={support_dict[cls] / total:.3f})"
        if show_prevalence
        else f"{cls}: {metrics_dict[cls]:.2f} (n={support_dict[cls]})"
        for cls in metrics_dict
    )


def log_epoch(
    writer: SummaryWriter,
    epoch: int,
    train_loss: float,
    train_metrics: dict,
    val_metrics: dict,
    val_score_ema: float,
    lr: float,
) -> None:
    """
    Writes the metrics of one epoch to TensorBoard. Tags are grouped by metric (section before
    "/") and split by set:
    - loss/{train, val}
    - balanced_accuracy/{train, val}
    - f1_macro/{train, val}
    - f1_weighted/{train, val}
    - mcc/{train, val}
    - pr_auc/{train, val, val_ema}
    - f1_per_class_{train, val}/{class}
    - pr_auc_per_class_{train, val}/{class}
    - lr

    Parameters
    ----------
    writer: SummaryWriter
        TensorBoard writer of the current run
    epoch: int
        Current epoch (TensorBoard step)
    train_loss: float
        Training loss of the epoch
    train_metrics: dict
        Training metrics (output of `evaluate`)
    val_metrics: dict
        Validation metrics (output of `evaluate`)
    val_score_ema: float
        Smoothed monitored score
    lr: float
        Learning rate used in the epoch
    """
    writer.add_scalar("loss/train", train_loss, epoch)
    writer.add_scalar("loss/val", val_metrics["loss"], epoch)

    for metric in ["balanced_accuracy", "f1_macro", "f1_weighted", "mcc", "pr_auc"]:
        writer.add_scalar(f"{metric}/train", train_metrics[metric], epoch)
        writer.add_scalar(f"{metric}/val", val_metrics[metric], epoch)
    writer.add_scalar("pr_auc/val_ema", val_score_ema, epoch)

    for cls in val_metrics["f1_per_class"]:
        writer.add_scalar(f"f1_per_class_train/{cls}", train_metrics["f1_per_class"][cls], epoch)
        writer.add_scalar(f"f1_per_class_val/{cls}", val_metrics["f1_per_class"][cls], epoch)
        writer.add_scalar(f"pr_auc_per_class_train/{cls}", train_metrics["pr_auc_per_class"][cls], epoch)
        writer.add_scalar(f"pr_auc_per_class_val/{cls}", val_metrics["pr_auc_per_class"][cls], epoch)

    writer.add_scalar("lr", lr, epoch)
    writer.flush()


def fit(
    model: nn.Module,
    df: pd.DataFrame,
    origin: str,
    fold: int,
    df_config: dict[str, str],
    params: dict,
    num_classes: int,
    class_to_idx: dict[str, int],
    writer: SummaryWriter,
    max_epochs: int = MAX_EPOCHS,
    trial: Trial | None = None,
    device: torch.device = DEVICE
) -> tuple[list[dict], dict]:
    """
    Trains a model.

    The learning rate scheduler (ReduceLROnPlateau), the early stopping and the Optuna pruning are
    all driven by the same monitored score: the Exponential Moving Average (EMA_ALPHA) of the
    validation macro PR-AUC (MONITOR_METRIC; binary: PR-AUC of the positive class). The best model
    state is the one with the highest smoothed score.

    The metrics of every epoch are written to TensorBoard through `writer` (see `log_epoch`). The
    writer is created and closed by the caller.

    Parameters
    ----------
    model: nn.Module
        The Deep Learning model to be evaluated
    df: pd.DataFrame
        The DataFrame containing the data information
    origin: str
        Path with the input images
    fold: int
        Value of fold to analize in validation
    df_config: dict[str, str]
        Dictionary with the name of the columns containing the image path names ("image_col"), the
        labels ("label_col") and the fold idx ("fold_col").
    params: dict
        Dictionary with the hyperparameters for model and training definition
    num_classes: int
        Number of output classes (1 or 2: binary classifier, see `is_binary`)
    class_to_idx: dict[str, int]
        Dictionary relating the original label to ordinal encoding label
    writer: SummaryWriter
        TensorBoard writer of the current run (one per trial / fold)
    max_epochs: int, optional
        Number of epochs to train for so long (default = MAX_EPOCHS)
    trial: Trial | None, optional
        Trial information for hyperparameter tuning (default = None)
    device: torch.device, optional
        The device object ("cuda" or "cpu") (default = DEVICE)

    Returns
    -------
    history: list[dict]
        Epoch log for each epoch, where each log has:
        - fold: int
        - train_loss: float
        - val_loss: float
        - train_accuracy: float
        - val_accuracy: float
        - train_f1_macro: float
        - val_f1_macro: float
        - train_f1_weighted: float
        - val_f1_weighted: float
        - train_mcc: float
        - val_mcc: float
        - train_pr_auc: float
        - val_pr_auc: float
        - val_score_ema: float
        - lr: float
        - train_f1_{class}: float
        - val_f1_{class}: float
        - train_pr_auc_{class}: float
        - val_pr_auc_{class}: float
        - val_support_{class}: int
    final_metrics: dict
        Final merics evaluation of validation set (best model state) + best epoch
        ("best_epoch") + best smoothed monitored score ("best_score_ema")
    """
    # Get dataloaders for the current fold
    dataloaders = get_dataloaders(
        df=df,
        origin=origin,
        fold_val=fold,
        class_to_idx=class_to_idx,
        image_col=df_config["image_col"],
        label_col=df_config["label_col"],
        fold_col=df_config["fold_col"],
        batch_size=params["batch_size"],
        img_size=IMG_SIZE,
    )
    train_loader = dataloaders["train_loader"]
    train_eval_loader = dataloaders["train_eval_loader"]  # Without Data Augmentation
    val_loader = dataloaders["val_loader"]
    class_weights = dataloaders["class_weights"].to(device)

    # Build the loss function
    criterion = build_loss_function(
        **params, class_weights=class_weights, binary=is_binary(num_classes)
    )
    
    # Build the optimizer
    optimizer = build_optimizer(model=model, **params)
    
    # Build the learning rate scheduler
    # scheduler_params = {
    #     "lr_max": params["lr_max"],
    #     "lr_min_ratio": params["lr_min_ratio"],
    #     "num_epochs": params["num_epochs"],
    #     "warmup_epochs": WARMUP_EPOCHS
    # }  # SCHEDULER PARAMS FOR LWU_CA
    scheduler_params = {
        "mode": "max",
        "factor": REDUCELR_FACTOR,
        "patience": REDUCELR_PATIENCE,
        "cooldown": REDUCELR_COOLDOWN,
        "threshold": MIN_DELTA,
    }  # SCHEDULER PARAMS FOR RLROP
    scheduler = build_scheduler(optimizer=optimizer, scheduler_name="rlrop", **scheduler_params)

    early_stopping = EarlyStopping(
        patience=EARLYSTOPPING_PATIENCE,
        mode="max",
        min_delta=MIN_DELTA,
    )

    # Smoothed monitored score
    ema = EMA(alpha=EMA_ALPHA)
    
    # Training loop
    history = []
    for epoch in (epoch_bar := tqdm(range(1, max_epochs + 1), desc="Training", unit="epoch")):
        
        # Train for one epoch
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )
        
        # Training metrics (training set without Data Augmentation)
        train_metrics = evaluate(
            model=model,
            loader=train_eval_loader,
            criterion=criterion,
            num_classes=num_classes,
            class_to_idx=class_to_idx,
            device=device,
        )
        
        # Validation metrics
        val_metrics = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            num_classes=num_classes,
            class_to_idx=class_to_idx,
            device=device,
        )
        
        val_score_ema = ema.step(val_metrics[MONITOR_METRIC])
        current_lr = optimizer.param_groups[0]["lr"]

        # TensorBoard (before pruning, so the last epoch of a pruned trial is also logged)
        log_epoch(
            writer=writer,
            epoch=epoch,
            train_loss=train_loss,
            train_metrics=train_metrics,
            val_metrics=val_metrics,
            val_score_ema=val_score_ema,
            lr=current_lr,
        )

        # Update learning rate, early stopping and pruning (all on val_score_ema)
        scheduler.step(val_score_ema)
        early_stopping.step(
            score=val_score_ema,
            model=model,
            epoch=epoch,
        )

        if trial is not None:
            trial.report(val_score_ema, step=epoch)
            if trial.should_prune():
                trial.set_user_attr("best_score_ema", early_stopping.best_score)
                raise optuna.TrialPruned()

        # Log metrics
        epoch_log = {
            "fold": fold,
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "train_accuracy": train_metrics["balanced_accuracy"],
            "val_accuracy": val_metrics["balanced_accuracy"],
            "train_f1_macro": train_metrics["f1_macro"],
            "val_f1_macro": val_metrics["f1_macro"],
            "train_f1_weighted": train_metrics["f1_weighted"],
            "val_f1_weighted": val_metrics["f1_weighted"],
            "train_mcc": train_metrics["mcc"],
            "val_mcc": val_metrics["mcc"],
            "train_pr_auc": train_metrics["pr_auc"],
            "val_pr_auc": val_metrics["pr_auc"],
            "val_score_ema": val_score_ema,
            "lr": current_lr,
        }
        for cls in val_metrics["f1_per_class"]:
            safe_cls = cls.replace(" ", "_").replace("+", "_")
            epoch_log[f"train_f1_{safe_cls}"] = train_metrics["f1_per_class"][cls]
            epoch_log[f"val_f1_{safe_cls}"] = val_metrics["f1_per_class"][cls]
            epoch_log[f"train_pr_auc_{safe_cls}"] = train_metrics["pr_auc_per_class"][cls]
            epoch_log[f"val_pr_auc_{safe_cls}"] = val_metrics["pr_auc_per_class"][cls]
            epoch_log[f"val_support_{safe_cls}"] = val_metrics["support_per_class"][cls]

        history.append(epoch_log)
        
        epoch_bar.set_postfix(
            val_score_ema=f"{val_score_ema:.4f}",
            best_score_ema=f"{early_stopping.best_score:.4f}",
            lr=f"{current_lr:.4g}",
            patience=f"{early_stopping.counter}/{early_stopping.patience}",
        )
        
        tqdm.write(
            f"Epoch {epoch}/{max_epochs}: lr: {current_lr:.4g}\n"
            f"[Train] Loss: {train_loss:.4f} | BAcc: {train_metrics['balanced_accuracy']:.4f} | "
            f"F1(macro): {train_metrics['f1_macro']:.4f} | F1(weighted): {train_metrics['f1_weighted']:.4f} | "
            f"MCC: {train_metrics['mcc']:.4f} | PR-AUC: {train_metrics['pr_auc']:.4f}\n"
            f"[Val]   Loss: {val_metrics['loss']:.4f} | BAcc: {val_metrics['balanced_accuracy']:.4f} | "
            f"F1(macro): {val_metrics['f1_macro']:.4f} | F1(weighted): {val_metrics['f1_weighted']:.4f} | "
            f"MCC: {val_metrics['mcc']:.4f} | PR-AUC: {val_metrics['pr_auc']:.4f} | "
            f"Score (EMA {MONITOR_METRIC}): {val_score_ema:.4f}\n"
            f"[Val per-class F1] {format_per_class(val_metrics['f1_per_class'], val_metrics['support_per_class'])}\n"
            f"[Val per-class PR-AUC] {format_per_class(val_metrics['pr_auc_per_class'], val_metrics['support_per_class'], show_prevalence=True)}\n"
        )
        
        if early_stopping.should_stop:
            tqdm.write("Early stopping.")
            break
    
    epoch_bar.close()
    
    # Load the best model state
    model.load_state_dict(early_stopping.best_state)
    
    # Final evaluation
    final_metrics = evaluate(
        model=model,
        loader=val_loader,
        criterion=criterion,
        num_classes=num_classes,
        class_to_idx=class_to_idx,
        device=device,
    )
    final_metrics["best_epoch"] = early_stopping.best_epoch
    final_metrics["best_score_ema"] = early_stopping.best_score

    return history, final_metrics
    

def flatten_metrics(metrics: dict) -> dict:
    """
    Flattens the per-class dictionaries of a metrics dictionary (output of `evaluate`, or
    `final_metrics` of `fit`) into scalar entries, with the same column names as the history:
    - f1_per_class -> f1_{class}
    - pr_auc_per_class -> pr_auc_{class}
    - support_per_class -> support_{class}

    Parameters
    ----------
    metrics: dict
        Metrics dictionary, with scalar values and per-class dictionaries

    Returns
    -------
    dict
        Metrics dictionary with scalar values only
    """
    per_class_prefixes = {
        "f1_per_class": "f1",
        "pr_auc_per_class": "pr_auc",
        "support_per_class": "support",
    }

    flat = {}
    for key, value in metrics.items():
        if key in per_class_prefixes:
            for cls, cls_value in value.items():
                safe_cls = cls.replace(" ", "_").replace("+", "_")
                flat[f"{per_class_prefixes[key]}_{safe_cls}"] = cls_value
        else:
            flat[key] = value

    return flat


def train_cv(
    df: pd.DataFrame,
    df_config: dict[str, str],
    origin: str,
    params: dict,
    class_to_idx: dict[str, int],
    model_name: str,
    n_folds: int = 5,
    max_epochs: int = MAX_EPOCHS,
    in_channels: int = 1,
    num_classes: int = 7,
    device: torch.device = DEVICE,
    save: bool = False,
):
    """
    Performs an n-fold Cross-Validation of the model.

    The training of each fold is logged to TensorBoard in
    classification/results/tensorboard/cv/{model_name}/fold_{fold}.

    Parameters
    ----------
    df: pd.DataFrame
        The DataFrame containing the data information
    df_config: dict[str, str]
        Dictionary with the name of the columns containing the image path names ("image_col"), the
        labels ("label_col") and the fold idx ("fold_col").
    origin: str
        Path with the input images
    params: dict
        Dictionary with the hyperparameters for model and training definition
    class_to_idx: dict[str, int]
        Dictionary relating the original label to ordinal encoding label
    model_name: str
        Model name
    n_folds: int, optional
        Number of folds of Cross-Validation (default = 5)
    max_epochs: int, optional
        Number of epochs to train for so long (default = MAX_EPOCHS)
    in_channels: int, optional
        Number of input channels (default = 1)
    num_classes: int, optional
        Number of output classes (default = 7; 1 or 2: binary classifier, see `is_binary`)
    device: torch.device, optional
        The device object ("cuda" or "cpu") (default = DEVICE)
    save: bool, optional
        Whether to save models and results or not (default = False)

    Returns
    -------
    results_df: pd.DataFrame
        Final validation metrics of each fold (best model state), one row per fold, with the
        per-class metrics flattened (see `flatten_metrics`). Saved as cv_results.csv
    history_df: pd.DataFrame
        Epoch logs of every fold (see `fit`), one row per (fold, epoch). Saved as cv_history.csv
    """

    set_seed()
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
    if save:
        create_folder_structure(model_name=model_name)
        
    fold_results = []
    fold_history = []
    # Cross-validation loop
    for fold in (cv_bar := tqdm(range(1, n_folds + 1), desc="CV", unit="fold")):

        tqdm.write("=" * 60)
        tqdm.write(f"FOLD {fold}")
        tqdm.write("=" * 60)
        
        # Build the model
        model = build(
            depth=params["depth"],
            base_filters=params["base_filters"],
            alpha_leaky_relu=params["alpha_leaky_relu"],
            embedding_dim=params["embedding_dim"],
            hidden_dim=params["hidden_dim"],
            dropout_cnn=params["dropout_cnn"],
            dropout_fc=params["dropout_fc"],
            in_channels=in_channels,
            num_classes=num_classes,
            max_filters=params["max_filters"],
        ).to(device)
        
        # Train the model
        with SummaryWriter(log_dir=TENSORBOARD_CV_PATH / model_name / f"fold_{fold}") as writer:
            history, final_metrics = fit(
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
                device=device
            )
        
        fold_results.append({"fold": fold, **flatten_metrics(final_metrics)})
        fold_history.extend(history)  # Each epoch log already has its "fold"

        cv_bar.set_postfix(
            best_score_ema=f"{final_metrics['best_score_ema']:.4f}",
            val_f1_macro=f"{final_metrics['f1_macro']:.4f}",
            best_epoch=final_metrics["best_epoch"],
        )

        # Save model
        if save:
            torch.save(
                model.state_dict(),
                f"{MODELS_CV_PATH}/{model_name}/{model_name}_fold_{fold}.pt"
            )
            
    # One row per fold (final metrics) / one row per (fold, epoch) (history)
    results_df = pd.DataFrame(fold_results)
    history_df = pd.DataFrame(fold_history)

    if save:
        results_df.to_csv(f"{RESULTS_CV_PATH}/{model_name}/cv_results.csv", index=False)
        history_df.to_csv(f"{RESULTS_CV_PATH}/{model_name}/cv_history.csv", index=False)

    summary_df = results_df.drop(columns="fold").agg(["mean", "std"]).T
    print("\nFINAL CV RESULTS")
    print(summary_df.to_string())
    print()

    return results_df, history_df
        