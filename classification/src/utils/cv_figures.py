"""
cv_figures.py

Figures of the Cross-Validation results and of the decision thresholds.

`predictions` is the DataFrame saved as cv_predictions.csv by train_classifier.py: validation
predictions of every fold, i.e. each fragment is predicted by the model that was not trained with it.
"""


import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve

from src.training.summary import TUNING_FOLD


# Categorical colors, in fixed order (colorblind-safe between neighbours)
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUES = [[0.0, "#ffffff"], [0.25, "#b6d5f8"], [0.5, "#6aabf1"], [0.75, "#2370cd"], [1.0, "#0e3d7e"]]
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"

METRICS = {
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1",
    "balanced_accuracy": "Balanced accuracy",
    "mcc": "MCC",
}


def _style(fig: go.Figure, title: str, width: int, height: int) -> go.Figure:
    """
    Applies the common style to a figure
    """
    fig.update_layout(
        title={"text": title, "x": 0.01, "xanchor": "left"},
        width=width, height=height,
        paper_bgcolor="white", plot_bgcolor="white",
        font={"color": TEXT, "size": 13},
        margin={"l": 70, "r": 30, "t": 90, "b": 60},
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=MUTED, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, linecolor=MUTED, zeroline=False)
    return fig


def plot_learning_curves(history_df: pd.DataFrame, results_df: pd.DataFrame) -> go.Figure:
    """
    Loss and PR-AUC (training, validation and monitored score) by epoch: one column per fold. The
    dashed line is the epoch of the saved model.

    Parameters
    ----------
    history_df: pd.DataFrame
        Epoch logs of every fold (cv_history.csv)
    results_df: pd.DataFrame
        Final metrics of each fold (cv_results.csv)

    Returns
    -------
    go.Figure
        The figure
    """
    folds = results_df["fold"].tolist()
    fig = make_subplots(
        rows=2, cols=len(folds), shared_xaxes=True, shared_yaxes=True,
        horizontal_spacing=0.015, vertical_spacing=0.06,
        subplot_titles=[f"Fold {fold}" for fold in folds],
    )
    series = [
        (1, "train_loss", "Training", COLORS[0]),
        (1, "val_loss", "Validation", COLORS[1]),
        (2, "train_pr_auc", "Training", COLORS[0]),
        (2, "val_pr_auc", "Validation", COLORS[1]),
        (2, "val_score_ema", "Validation (EMA, monitored)", COLORS[2]),
    ]
    named = set()
    for col, fold in enumerate(folds, start=1):
        history = history_df[history_df["fold"] == fold]
        for row, column, name, color in series:
            fig.add_trace(
                go.Scatter(
                    x=history["epoch"], y=history[column], mode="lines", name=name,
                    legendgroup=name, showlegend=name not in named,
                    line={"color": color, "width": 2},
                ),
                row=row, col=col,
            )
            named.add(name)
        best_epoch = results_df.loc[results_df["fold"] == fold, "best_epoch"].item()
        for row in (1, 2):
            fig.add_vline(x=best_epoch, line={"color": MUTED, "width": 1, "dash": "dash"}, row=row, col=col)
        fig.update_xaxes(title_text="Epoch", row=2, col=col)
    fig.update_yaxes(title_text="Loss", row=1, col=1)
    fig.update_yaxes(title_text="PR-AUC", row=2, col=1)

    _style(fig, "Learning curves (dashed line: epoch of the saved model)", 270 * len(folds) + 80, 620)
    fig.update_layout(legend={"orientation": "h", "x": 0.5, "xanchor": "center", "y": -0.12, "yanchor": "top"})
    fig.update_layout(margin={"b": 100})
    return fig


def _prob_columns(predictions: pd.DataFrame) -> dict[str, str]:
    """
    Returns {class: column with its probability} (binary: only the positive class)
    """
    return {
        column.removeprefix("prob_"): column
        for column in predictions.columns if column.startswith("prob_")
    }


def plot_pr_curves(predictions: pd.DataFrame, thresholds: dict[int, np.ndarray]) -> go.Figure:
    """
    Precision-Recall curve of each fold (binary: positive class; multiclass: one-vs-rest, one panel
    per class). The dotted line is the prevalence of the class (random classifier). In the binary
    task, the markers are the optimized thresholds.

    Parameters
    ----------
    predictions: pd.DataFrame
        Validation predictions of every fold
    thresholds: dict[int, np.ndarray]
        Optimized thresholds of each fold

    Returns
    -------
    go.Figure
        The figure
    """
    columns = _prob_columns(predictions)
    binary = len(columns) == 1
    fig = make_subplots(
        rows=1, cols=len(columns), shared_yaxes=True, horizontal_spacing=0.03,
        subplot_titles=None if binary else list(columns),
    )
    for col, (cls, column) in enumerate(columns.items(), start=1):
        for i, (fold, df) in enumerate(predictions.groupby("fold")):
            y_true, y_prob = (df["true"] == cls).to_numpy(), df[column].to_numpy()
            precision, recall, _ = precision_recall_curve(y_true, y_prob)
            name = f"Fold {fold}"
            if binary:
                name += f" (AP = {average_precision_score(y_true, y_prob):.3f})"
            color = COLORS[i % len(COLORS)]
            fig.add_trace(
                go.Scatter(
                    x=recall, y=precision, mode="lines", name=name, legendgroup=name,
                    showlegend=col == 1, line={"color": color, "width": 2},
                    hovertemplate="Recall: %{x:.3f}<br>Precision: %{y:.3f}",
                ),
                row=1, col=col,
            )
            if binary:
                y_pred = y_prob >= thresholds[fold][0]
                tp = (y_pred & y_true).sum()
                fig.add_trace(
                    go.Scatter(
                        x=[tp / y_true.sum()], y=[tp / max(y_pred.sum(), 1)], mode="markers",
                        name=name, legendgroup=name, showlegend=False,
                        marker={"color": color, "size": 11, "line": {"color": "white", "width": 2}},
                        hovertemplate=f"Threshold: {thresholds[fold][0]:.3f}<br>"
                                      "Recall: %{x:.3f}<br>Precision: %{y:.3f}",
                    ),
                    row=1, col=col,
                )
        fig.add_hline(
            y=(predictions["true"] == cls).mean(),
            line={"color": MUTED, "width": 1, "dash": "dot"}, row=1, col=col,
        )
        fig.update_xaxes(title_text="Recall", range=[0, 1.02], row=1, col=col)
    fig.update_yaxes(range=[0, 1.02])
    fig.update_yaxes(title_text="Precision", row=1, col=1)

    title = "Precision-Recall curves (validation)"
    if binary:
        title = f"Precision-Recall curves of {next(iter(columns))} (validation; markers: optimized thresholds)"
    return _style(fig, title, 760 if binary else 320 * len(columns) + 180, 520)


def plot_thresholds(predictions: pd.DataFrame, thresholds: dict[int, np.ndarray]) -> go.Figure:
    """
    Optimized thresholds. Binary: F1 of the positive class as a function of the threshold in each
    fold, with the optimized one marked (dashed line: default threshold). Multiclass: threshold of
    each class in each fold (dashed line: default thresholds, 1 / C).

    Parameters
    ----------
    predictions: pd.DataFrame
        Validation predictions of every fold
    thresholds: dict[int, np.ndarray]
        Optimized thresholds of each fold

    Returns
    -------
    go.Figure
        The figure
    """
    columns = _prob_columns(predictions)
    binary = len(columns) == 1
    fig = go.Figure()

    if not binary:
        for i, (fold, values) in enumerate(thresholds.items()):
            fig.add_trace(go.Scatter(
                x=list(columns), y=values, mode="markers", name=f"Fold {fold}",
                marker={"color": COLORS[i % len(COLORS)], "size": 11, "line": {"color": "white", "width": 2}},
            ))
        fig.add_hline(y=1 / len(columns), line={"color": MUTED, "width": 1, "dash": "dash"})
        fig.update_yaxes(title_text="Threshold", rangemode="tozero")
        fig.update_layout(scattermode="group", scattergap=0.6)
        return _style(fig, "Optimized thresholds (dashed line: default)", 760, 480)

    cls, column = next(iter(columns.items()))
    for i, (fold, df) in enumerate(predictions.groupby("fold")):
        y_true, y_prob = (df["true"] == cls).to_numpy(), df[column].to_numpy()
        precision, recall, scores = precision_recall_curve(y_true, y_prob)
        f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
        threshold = thresholds[fold][0]
        name, color = f"Fold {fold} (t = {threshold:.3f})", COLORS[i % len(COLORS)]
        fig.add_trace(go.Scatter(
            x=scores, y=f1[:-1], mode="lines", name=name, legendgroup=name,
            line={"color": color, "width": 2},
            hovertemplate="Threshold: %{x:.3f}<br>F1: %{y:.3f}",
        ))
        fig.add_trace(go.Scatter(
            x=[threshold], y=[f1[:-1].max()], mode="markers", name=name, legendgroup=name, showlegend=False,
            marker={"color": color, "size": 11, "line": {"color": "white", "width": 2}},
            hovertemplate="Optimized threshold: %{x:.3f}<br>F1: %{y:.3f}",
        ))
    fig.add_vline(x=0.5, line={"color": MUTED, "width": 1, "dash": "dash"})
    fig.update_xaxes(title_text="Threshold", range=[0, 1])
    fig.update_yaxes(title_text=f"F1 of {cls}", range=[0, 1])
    return _style(fig, "F1 vs. decision threshold (validation; dashed line: default)", 760, 480)


def plot_confusion_matrices(predictions: pd.DataFrame, classes: list[str]) -> go.Figure:
    """
    Confusion matrices of the validation predictions of all the folds together, with the default
    and the optimized thresholds. The color is the percentage of each true class (recall).

    Parameters
    ----------
    predictions: pd.DataFrame
        Validation predictions of every fold
    classes: list[str]
        Names of the classes, in order

    Returns
    -------
    go.Figure
        The figure
    """
    fig = make_subplots(
        rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.06,
        subplot_titles=["Default thresholds", "Optimized thresholds"],
    )
    for col, column in enumerate(["pred_default", "pred_optimized"], start=1):
        counts = confusion_matrix(predictions["true"], predictions[column], labels=classes)
        percent = 100 * counts / np.clip(counts.sum(axis=1, keepdims=True), 1, None)
        fig.add_trace(
            go.Heatmap(
                x=classes, y=classes, z=percent, zmin=0, zmax=100, colorscale=BLUES,
                text=[[f"{p:.1f}%<br>(n = {n})" for p, n in zip(*rows)] for rows in zip(percent, counts)],
                texttemplate="%{text}", xgap=2, ygap=2,
                colorbar={"title": "% of true<br>class"}, showscale=col == 2,
                hovertemplate="True: %{y}<br>Predicted: %{x}<br>%{text}<extra></extra>",
            ),
            row=1, col=col,
        )
        fig.update_xaxes(title_text="Predicted", row=1, col=col)
    _style(fig, "Confusion matrices (validation, all folds)", 260 + 220 * len(classes), 200 + 110 * len(classes))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False, autorange="reversed")
    fig.update_yaxes(title_text="True", row=1, col=1)
    return fig


def plot_metrics(thresholds_df: pd.DataFrame, binary: bool) -> go.Figure:
    """
    Metrics of each fold with the default and the optimized thresholds (small markers: folds; large
    markers: mean +- std; diamonds: corrected mean, without TUNING_FOLD)

    Parameters
    ----------
    thresholds_df: pd.DataFrame
        Thresholds and metrics of each fold (cv_thresholds.csv)
    binary: bool
        Whether the task is binary

    Returns
    -------
    go.Figure
        The figure
    """
    fig = go.Figure()
    for i, (suffix, name) in enumerate([("default", "Default"), ("optimized", "Optimized")]):
        x0 = np.arange(len(METRICS)) + (-0.24 if i == 0 else 0.24)
        values = thresholds_df[[f"{metric}_{suffix}" for metric in METRICS]].to_numpy()  # [folds, metrics]
        fig.add_trace(go.Scatter(
            x=np.tile(x0 - 0.05, len(values)), y=values.ravel(), mode="markers", showlegend=False,
            legendgroup=name, marker={"color": COLORS[i], "size": 8, "opacity": 0.45},
            customdata=np.repeat(thresholds_df["fold"], len(METRICS)),
            hovertemplate="Fold %{customdata}: %{y:.3f}<extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=x0 + 0.04, y=values.mean(axis=0), mode="markers+text", name=f"{name} thresholds",
            legendgroup=name, text=[f"{value:.2f}" for value in values.mean(axis=0)],
            textposition="middle right", textfont={"color": TEXT},
            error_y={"array": values.std(axis=0, ddof=1), "color": COLORS[i], "thickness": 2, "width": 4},
            marker={"color": COLORS[i], "size": 12, "line": {"color": "white", "width": 2}},
            hovertemplate="Mean: %{y:.3f}<extra></extra>",
        ))
        corrected = values[(thresholds_df["fold"] != TUNING_FOLD).to_numpy()]
        fig.add_trace(go.Scatter(
            x=x0 - 0.14, y=corrected.mean(axis=0), mode="markers", showlegend=False, legendgroup=name,
            marker={"color": COLORS[i], "size": 11, "symbol": "diamond", "line": {"color": "white", "width": 1}},
            hovertemplate="Corrected mean: %{y:.3f}<extra></extra>",
        ))
    # Legend of the corrected means
    fig.add_trace(go.Scatter(
        x=[None], y=[None], mode="markers", name=f"Corrected mean<br>(without fold {TUNING_FOLD})",
        marker={"color": MUTED, "size": 11, "symbol": "diamond"},
    ))
    fig.update_xaxes(tickvals=list(range(len(METRICS))), ticktext=list(METRICS.values()), showgrid=False)
    fig.update_yaxes(title_text="Value")
    note = "precision, recall and F1 of the positive class" if binary else "macro precision, recall and F1"
    return _style(fig, f"Validation metrics by fold, mean ± std ({note})", 920, 480)
