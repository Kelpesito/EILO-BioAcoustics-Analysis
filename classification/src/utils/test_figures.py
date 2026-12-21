"""
test_figures.py

Figures of the evaluation of the final model on the test set (same style as cv_figures.py).

`predictions` is the DataFrame saved as test_predictions.csv by evaluate_classifier.py.
"""


import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve

from src.utils.cv_figures import BLUES, COLORS, METRICS, MUTED, TEXT, _prob_columns, _style


def plot_pr_curves(predictions: pd.DataFrame) -> go.Figure:
    """
    Precision-Recall curve of the positive class (binary) or of each class, one-vs-rest
    (multiclass). The markers are the predictions with the decision thresholds of the model. In the
    binary task, the dotted line is the prevalence of the class (random classifier).

    Parameters
    ----------
    predictions: pd.DataFrame
        Test predictions

    Returns
    -------
    go.Figure
        The figure
    """
    columns = _prob_columns(predictions)
    binary = len(columns) == 1
    fig = go.Figure()
    for i, (cls, column) in enumerate(columns.items()):
        y_true, y_prob = (predictions["true"] == cls).to_numpy(), predictions[column].to_numpy()
        y_pred = (predictions["pred"] == cls).to_numpy()
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        tp = (y_pred & y_true).sum()
        name = f"{cls} (AP = {average_precision_score(y_true, y_prob):.3f})"
        fig.add_trace(go.Scatter(
            x=recall, y=precision, mode="lines", name=name, legendgroup=cls, showlegend=True,
            line={"color": COLORS[i % len(COLORS)], "width": 2},
            hovertemplate="Recall: %{x:.3f}<br>Precision: %{y:.3f}",
        ))
        fig.add_trace(go.Scatter(
            x=[tp / y_true.sum()], y=[tp / max(y_pred.sum(), 1)], mode="markers", name=name,
            legendgroup=cls, showlegend=False,
            marker={"color": COLORS[i % len(COLORS)], "size": 11, "line": {"color": "white", "width": 2}},
            hovertemplate="Model<br>Recall: %{x:.3f}<br>Precision: %{y:.3f}",
        ))
        if binary:
            fig.add_hline(y=y_true.mean(), line={"color": MUTED, "width": 1, "dash": "dot"})
    fig.update_xaxes(title_text="Recall", range=[0, 1.02])
    fig.update_yaxes(title_text="Precision", range=[0, 1.02])

    return _style(fig, "Precision-Recall curves (test; markers: thresholds of the model)", 820, 520)


def plot_confusion_matrix(predictions: pd.DataFrame, classes: list[str]) -> go.Figure:
    """
    Confusion matrix. The color is the percentage of each true class (recall).

    Parameters
    ----------
    predictions: pd.DataFrame
        Test predictions
    classes: list[str]
        Names of the classes, in order

    Returns
    -------
    go.Figure
        The figure
    """
    counts = confusion_matrix(predictions["true"], predictions["pred"], labels=classes)
    percent = 100 * counts / np.clip(counts.sum(axis=1, keepdims=True), 1, None)
    fig = go.Figure(go.Heatmap(
        x=classes, y=classes, z=percent, zmin=0, zmax=100, colorscale=BLUES,
        text=[[f"{p:.1f}%<br>(n = {n})" for p, n in zip(*rows)] for rows in zip(percent, counts)],
        texttemplate="%{text}", xgap=2, ygap=2, colorbar={"title": "% of true<br>class"},
        hovertemplate="True: %{y}<br>Predicted: %{x}<br>%{text}<extra></extra>",
    ))
    _style(fig, "Confusion matrix (test)", 300 + 120 * len(classes), 200 + 110 * len(classes))
    fig.update_xaxes(title_text="Predicted", showgrid=False)
    fig.update_yaxes(title_text="True", showgrid=False, autorange="reversed")
    fig.update_layout(margin={"l": 120})
    return fig


def plot_test_metrics(metrics_df: pd.DataFrame, binary: bool) -> go.Figure:
    """
    Global metrics and their confidence intervals.

    Parameters
    ----------
    metrics_df: pd.DataFrame
        Metrics (test_metrics.csv)
    binary: bool
        Whether the task is binary

    Returns
    -------
    go.Figure
        The figure
    """
    names = {"pr_auc": "PR-AUC", **METRICS}
    value = metrics_df["value"]
    x = np.arange(len(metrics_df))

    fig = go.Figure(go.Scatter(
        x=x, y=value, mode="markers+text", showlegend=False,
        text=[f"{v:.2f}" for v in value], textposition="middle right", textfont={"color": TEXT},
        error_y={
            "array": metrics_df["ci_high"] - value, "arrayminus": value - metrics_df["ci_low"],
            "color": COLORS[0], "thickness": 2, "width": 4,
        },
        marker={"color": COLORS[0], "size": 12, "line": {"color": "white", "width": 2}},
        customdata=metrics_df[["ci_low", "ci_high"]],
        hovertemplate="%{y:.3f} [%{customdata[0]:.3f}, %{customdata[1]:.3f}]<extra></extra>",
    ))
    fig.update_xaxes(
        tickvals=x, ticktext=[names[metric] for metric in metrics_df["metric"]],
        range=[-0.5, len(x) - 0.4], showgrid=False,
    )
    # MCC can be negative
    fig.update_yaxes(title_text="Value", range=[min(0, metrics_df["ci_low"].min() - 0.05), 1.02])
    average = "of the positive class" if binary else "macro"
    title = f"Test metrics, 95% CI by patients<br><sup>PR-AUC, precision, recall and F1: {average}</sup>"
    return _style(fig, title, 820, 480)
