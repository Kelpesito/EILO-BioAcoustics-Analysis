"""
comparison_figures.py

Figures of the statistical comparison of two models (compare_models.py), with the same style as
cv_figures.py. Δ = metric of model B - metric of model A.

The DataFrames are the .csv files saved by compare_models.py, except `predictions` (the
test_predictions.csv of each model, saved by evaluate_classifier.py).
"""


import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
from sklearn.metrics import average_precision_score, precision_recall_curve

from src.training.summary import TUNING_FOLD
from src.utils.cv_figures import COLORS, METRICS, MUTED, TEXT, _prob_columns, _style


NAMES = {"pr_auc": "PR-AUC", "roc_auc": "ROC-AUC", **METRICS}
RANKING_METRICS = ["pr_auc", "roc_auc"]  # Metrics that do not depend on the decision thresholds
FOLD_METRICS = ["pr_auc", "roc_auc", "f1_optimized", "mcc_optimized"]
SUMMARY_METRICS = ["pr_auc", "roc_auc", "precision", "recall", "f1", "balanced_accuracy", "mcc"]
SIGNIFICANCE = [(0.001, "***"), (0.01, "**"), (0.05, "*")]  # (level, stars), from the strictest
SUBSETS = {"all": "Validation (5 folds)", "corrected": f"Validation (without fold {TUNING_FOLD})"}


def metric_label(metric: str) -> str:
    """
    Readable name of a metric of compare_models.py (e.g., "f1_optimized" -> "F1 (optimized t)")
    """
    base, kind = metric, ""
    for suffix in ["_default", "_optimized"]:
        if metric.endswith(suffix):
            base, kind = metric.removesuffix(suffix), f" ({suffix[1:]} t)"
    if base.startswith("recall_"):
        return f"Recall {base.removeprefix('recall_')}{kind}"
    return f"{NAMES.get(base, base)}{kind}"


def validation_name(metric: str) -> str:
    """
    Name in the cross-validation of a test metric: with the optimized thresholds of the folds,
    the ones used by the ensemble
    """
    return metric if metric in RANKING_METRICS else f"{metric}_optimized"


def plot_fold_metrics(cv_folds: pd.DataFrame, model_names: list[str], metrics: list[str] = FOLD_METRICS) -> go.Figure:
    """
    Metric of each fold with both models (one line per fold). Dotted: tuning fold.

    Parameters
    ----------
    cv_folds: pd.DataFrame
        Metrics of each fold and model (cv_folds.csv)
    model_names: list[str]
        Names of the models A and B
    metrics: list[str], optional
        Metrics to show, one panel each (default = FOLD_METRICS)

    Returns
    -------
    go.Figure
        The figure
    """
    fig = make_subplots(rows=1, cols=len(metrics), horizontal_spacing=0.06, subplot_titles=[metric_label(m) for m in metrics])
    folds = sorted(cv_folds["fold"].unique())
    for col, metric in enumerate(metrics, start=1):
        data = cv_folds[cv_folds["metric"] == metric].set_index("fold")
        for i, fold in enumerate(folds):
            name = f"Fold {fold}" + (" (tuning)" if fold == TUNING_FOLD else "")
            fig.add_trace(go.Scatter(
                x=[0, 1], y=data.loc[fold, ["value_a", "value_b"]].to_numpy(dtype=float), mode="lines+markers",
                name=name, legendgroup=name, showlegend=col == 1,
                line={"color": COLORS[i % len(COLORS)], "width": 2, "dash": "dot" if fold == TUNING_FOLD else "solid"},
                marker={"size": 9, "line": {"color": "white", "width": 2}},
                customdata=np.array(model_names),
                hovertemplate=f"{name}<br>%{{customdata}}: %{{y:.3f}}<extra></extra>",
            ), row=1, col=col)
        fig.update_xaxes(tickvals=[0, 1], ticktext=["A", "B"], range=[-0.25, 1.25], showgrid=False, row=1, col=col)
    title = f"Validation metric of each fold<br><sup>A: {model_names[0]} · B: {model_names[1]}</sup>"
    return _style(fig, title, 260 * len(metrics) + 160, 460)


def plot_posteriors(cv_tests: pd.DataFrame, rope: float, metrics: list[str] = FOLD_METRICS) -> go.Figure:
    """
    Posterior distribution of Δ of the Bayesian correlated t-test (Student's t), with the 5 folds and
    without the tuning fold. Shaded: region of practical equivalence (ROPE).

    Parameters
    ----------
    cv_tests: pd.DataFrame
        Fold-level tests (cv_tests.csv)
    rope: float
        Half-width of the ROPE
    metrics: list[str], optional
        Metrics to show, one panel each (default = FOLD_METRICS)

    Returns
    -------
    go.Figure
        The figure
    """
    fig = make_subplots(rows=1, cols=len(metrics), horizontal_spacing=0.05, subplot_titles=[metric_label(m) for m in metrics])
    for col, metric in enumerate(metrics, start=1):
        rows = cv_tests[(cv_tests["metric"] == metric) & (cv_tests["scale"] > 0)].set_index("folds")
        if rows.empty:
            continue
        low = min((rows["mean_diff"] - 4 * rows["scale"]).min(), -2 * rope)
        high = max((rows["mean_diff"] + 4 * rows["scale"]).max(), 2 * rope)
        x = np.linspace(low, high, 400)
        for i, (subset, name) in enumerate(SUBSETS.items()):
            if subset not in rows.index:
                continue
            row = rows.loc[subset]
            density = stats.t.pdf(x, df=row["n_folds"] - 1, loc=row["mean_diff"], scale=row["scale"])
            fig.add_trace(go.Scatter(
                x=x, y=density, mode="lines", name=name, legendgroup=subset, showlegend=col == 1,
                line={"color": COLORS[i], "width": 2},
                hovertemplate=(
                    f"{name}<br>Δ = %{{x:.3f}}<br>P(A better) = {row['prob_a_better']:.2f}<br>"
                    f"P(equivalent) = {row['prob_equivalent']:.2f}<br>P(B better) = {row['prob_b_better']:.2f}<extra></extra>"
                ),
            ), row=1, col=col)
        # After the traces: the shapes are not drawn in empty subplots
        fig.add_vrect(x0=-rope, x1=rope, fillcolor=MUTED, opacity=0.15, line_width=0, layer="below", row=1, col=col)
        fig.add_vline(x=0, line={"color": MUTED, "width": 1, "dash": "dot"}, row=1, col=col)
        fig.update_xaxes(title_text="Δ = B − A", row=1, col=col)
        fig.update_yaxes(showticklabels=False, row=1, col=col)
    title = f"Posterior of Δ (Bayesian correlated t-test)<br><sup>Shaded: ROPE ±{rope:g}</sup>"
    return _style(fig, title, 260 * len(metrics) + 160, 440)


def significance_label(p: float) -> str:
    """
    Stars of a p-value: *** (p < 0.001), ** (p < 0.01), * (p < 0.05) or n.s. (not significant)
    """
    if np.isnan(p):
        return ""
    for level, stars in SIGNIFICANCE:
        if p < level:
            return stars
    return "n.s."


def _test_series(validation_tests: pd.DataFrame, test_tests: pd.DataFrame) -> list[tuple]:
    """
    (name, tests indexed by metric, name of a test metric in the tests) of each set: cross-validation
    with all the folds and without the tuning fold (see `validation_name`), and test set
    """
    return [
        (name, validation_tests[validation_tests["folds"] == subset].set_index("metric"), validation_name)
        for subset, name in SUBSETS.items()
    ] + [("Test", test_tests.set_index("metric"), lambda metric: metric)]


def plot_significance(
        validation_tests: pd.DataFrame,
        test_tests: pd.DataFrame,
        model_names: list[str],
        metrics: list[str] = SUMMARY_METRICS,
        p_column: str = "p_permutation",
    ) -> go.Figure:
    """
    Metrics of both models with their 95 % confidence intervals (bootstrap of the patients), and the
    significance of Δ over each pair of bars. One panel per set: cross-validation (optimized
    thresholds of the folds, see `validation_name`) with all the folds and without the tuning fold,
    and test set.

    Parameters
    ----------
    validation_tests, test_tests: pd.DataFrame
        Fragment-level tests (validation_tests.csv and test_tests.csv)
    model_names: list[str]
        Names of the models A and B
    metrics: list[str], optional
        Metrics of the test set to show (default = SUMMARY_METRICS)
    p_column: str, optional
        p-value of the significance: "p_permutation", "p_holm" or "p_bootstrap" (default =
        "p_permutation")

    Returns
    -------
    go.Figure
        The figure
    """
    series = _test_series(validation_tests, test_tests)
    fig = make_subplots(
        rows=len(series), cols=1, shared_xaxes=True, vertical_spacing=0.07,
        subplot_titles=[name for name, _, _ in series],
    )
    x = np.arange(len(metrics), dtype=float)
    for row, (name, tests, rename) in enumerate(series, start=1):
        rows = tests.loc[[rename(metric) for metric in metrics]]
        for i, model in enumerate("ab"):
            value = rows[f"value_{model}"]
            fig.add_trace(go.Bar(
                x=x + (i - 0.5) * 0.4, y=value, width=0.38, name=model_names[i], legendgroup=model,
                showlegend=row == 1,
                marker={"color": COLORS[i], "cornerradius": 4, "line": {"width": 0}},
                error_y={
                    "type": "data", "array": rows[f"ci_high_{model}"] - value,
                    "arrayminus": value - rows[f"ci_low_{model}"], "color": TEXT, "thickness": 1.5, "width": 4,
                },
                customdata=rows[[f"ci_low_{model}", f"ci_high_{model}"]],
                hovertemplate=f"{model_names[i]}<br>%{{y:.3f}} [%{{customdata[0]:.3f}}, %{{customdata[1]:.3f}}]<extra></extra>",
            ), row=row, col=1)

        # Bracket over each pair of bars, with the significance of Δ
        base = np.fmax(rows["ci_high_a"], rows["ci_high_b"]).to_numpy() + 0.03
        bracket_x, bracket_y = [], []
        for j in range(len(metrics)):
            bracket_x += [x[j] - 0.2, x[j] - 0.2, x[j] + 0.2, x[j] + 0.2, None]
            bracket_y += [base[j], base[j] + 0.025, base[j] + 0.025, base[j], None]
        fig.add_trace(go.Scatter(
            x=bracket_x, y=bracket_y, mode="lines", line={"color": MUTED, "width": 1},
            hoverinfo="skip", showlegend=False,
        ), row=row, col=1)
        p_values = rows[p_column].to_numpy()
        fig.add_trace(go.Scatter(
            x=x, y=base + 0.03, mode="text", showlegend=False,
            text=[f"{significance_label(p)}<br><span style='font-size:10px'>p = {p:.3f}</span>" for p in p_values],
            textposition="top center", textfont={"color": TEXT, "size": 13},
            customdata=np.column_stack([rows["diff"], rows["ci_low"], rows["ci_high"], p_values]),
            hovertemplate="Δ = %{customdata[0]:.3f} [%{customdata[1]:.3f}, %{customdata[2]:.3f}]<br>p = %{customdata[3]:.4f}<extra></extra>",
        ), row=row, col=1)
        low = min(0, rows[["ci_low_a", "ci_low_b"]].min().min() - 0.05)
        fig.update_yaxes(range=[low, max(1, base.max()) + 0.2], tickvals=np.arange(0, 1.01, 0.2), title_text="Value", row=row, col=1)

    fig.update_xaxes(tickvals=x, ticktext=[NAMES[metric] for metric in metrics], showgrid=False)
    test_name = {"p_permutation": "permutation test", "p_holm": "permutation test, Holm correction", "p_bootstrap": "bootstrap"}
    title = (
        "Metrics of both models, 95% CI by patients<br>"
        f"<sup>A: {model_names[0]} · B: {model_names[1]} · validation: optimized thresholds of the folds<br>"
        f"Significance of Δ ({test_name.get(p_column, p_column)}): * p < 0.05, ** p < 0.01, *** p < 0.001, n.s.: not significant</sup>"
    )
    fig = _style(fig, title, 1000, 300 * len(series) + 200)
    fig.update_layout(bargap=0, margin={"t": 140}, legend={"orientation": "h", "x": 1, "xanchor": "right", "y": 1.0, "yanchor": "bottom"})
    return fig


def plot_differences(
        validation_tests: pd.DataFrame,
        test_tests: pd.DataFrame,
        model_names: list[str],
        metrics: list[str] = SUMMARY_METRICS,
    ) -> go.Figure:
    """
    Δ and its 95 % confidence interval (bootstrap of the patients) of each metric, in the
    cross-validation (optimized thresholds, see `validation_name`) and in the test set.

    Parameters
    ----------
    validation_tests, test_tests: pd.DataFrame
        Fragment-level tests (validation_tests.csv and test_tests.csv)
    model_names: list[str]
        Names of the models A and B
    metrics: list[str], optional
        Metrics of the test set to show (default = SUMMARY_METRICS)

    Returns
    -------
    go.Figure
        The figure
    """
    series = _test_series(validation_tests, test_tests)

    fig = go.Figure()
    y0 = -np.arange(len(metrics), dtype=float)
    for i, ((name, tests, rename), offset) in enumerate(zip(series, [0.25, 0, -0.25])):
        rows = tests.loc[[rename(metric) for metric in metrics]]
        fig.add_trace(go.Scatter(
            x=rows["diff"], y=y0 + offset, mode="markers", name=name,
            error_x={
                "array": rows["ci_high"] - rows["diff"], "arrayminus": rows["diff"] - rows["ci_low"],
                "color": COLORS[i], "thickness": 2, "width": 4,
            },
            marker={"color": COLORS[i], "size": 10, "line": {"color": "white", "width": 2}},
            customdata=rows[["ci_low", "ci_high", "p_permutation"]],
            hovertemplate=(
                f"{name}<br>Δ = %{{x:.3f}} [%{{customdata[0]:.3f}}, %{{customdata[1]:.3f}}]"
                "<br>p (permutation) = %{customdata[2]:.3f}<extra></extra>"
            ),
        ))
    fig.add_vline(x=0, line={"color": MUTED, "width": 1, "dash": "dot"})
    fig.update_yaxes(tickvals=y0, ticktext=[NAMES[metric] for metric in metrics], showgrid=False, range=[y0[-1] - 0.6, 0.6])
    fig.update_xaxes(title_text="Δ = B − A")
    title = (
        "Difference of the metrics, 95% CI by patients<br>"
        f"<sup>A: {model_names[0]} · B: {model_names[1]} · validation: optimized thresholds of the folds</sup>"
    )
    return _style(fig, title, 900, 70 * len(metrics) + 220)


def plot_bootstrap(
        validation_bootstrap: pd.DataFrame,
        test_bootstrap: pd.DataFrame,
        model_names: list[str],
        metric: str = "pr_auc",
    ) -> go.Figure:
    """
    Distribution of Δ of a metric in the bootstrap resamples of the patients, in the
    cross-validation (see `validation_name`) and in the test set.

    Parameters
    ----------
    validation_bootstrap, test_bootstrap: pd.DataFrame
        Bootstrap resamples of Δ (validation_bootstrap.csv and test_bootstrap.csv)
    model_names: list[str]
        Names of the models A and B
    metric: str, optional
        Metric of the test set (default = "pr_auc")

    Returns
    -------
    go.Figure
        The figure
    """
    series = [
        (name, validation_bootstrap.loc[validation_bootstrap["folds"] == subset, validation_name(metric)])
        for subset, name in SUBSETS.items()
    ] + [("Test", test_bootstrap[metric])]

    fig = go.Figure()
    for i, (name, values) in enumerate(series):
        fig.add_trace(go.Histogram(
            x=values, name=name, histnorm="probability density", nbinsx=60, opacity=0.55,
            marker={"color": COLORS[i], "line": {"color": "white", "width": 0.5}},
            hovertemplate=f"{name}<br>Δ = %{{x}}<br>Density: %{{y:.2f}}<extra></extra>",
        ))
    fig.add_vline(x=0, line={"color": MUTED, "width": 1, "dash": "dot"})
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title_text=f"Δ {NAMES[metric]} = B − A")
    fig.update_yaxes(title_text="Density")
    title = f"Bootstrap of the patients: Δ {NAMES[metric]}<br><sup>A: {model_names[0]} · B: {model_names[1]}</sup>"
    return _style(fig, title, 820, 480)


def plot_pr_curves(predictions: dict[str, pd.DataFrame]) -> go.Figure:
    """
    Precision-Recall curves of both models in the test set (binary task). The markers are the
    predictions with the thresholds of the ensembles, and the dotted line is the prevalence of the
    positive class.

    Parameters
    ----------
    predictions: dict[str, pd.DataFrame]
        Test predictions of each model (name: test_predictions.csv)

    Returns
    -------
    go.Figure
        The figure
    """
    fig = go.Figure()
    for i, (model_name, df) in enumerate(predictions.items()):
        (cls, column), = _prob_columns(df).items()
        y_true, y_pred = (df["true"] == cls).to_numpy(), (df["pred"] == cls).to_numpy()
        precision, recall, _ = precision_recall_curve(y_true, df[column])
        tp = (y_true & y_pred).sum()
        name = f"{model_name} (AP = {average_precision_score(y_true, df[column]):.3f})"
        fig.add_trace(go.Scatter(
            x=recall, y=precision, mode="lines", name=name, legendgroup=model_name,
            line={"color": COLORS[i], "width": 2},
            hovertemplate="Recall: %{x:.3f}<br>Precision: %{y:.3f}",
        ))
        fig.add_trace(go.Scatter(
            x=[tp / y_true.sum()], y=[tp / max(y_pred.sum(), 1)], mode="markers", name=name,
            legendgroup=model_name, showlegend=False,
            marker={"color": COLORS[i], "size": 11, "line": {"color": "white", "width": 2}},
            hovertemplate="Model<br>Recall: %{x:.3f}<br>Precision: %{y:.3f}",
        ))
    fig.add_hline(y=y_true.mean(), line={"color": MUTED, "width": 1, "dash": "dot"})
    fig.update_xaxes(title_text="Recall", range=[0, 1.02])
    fig.update_yaxes(title_text="Precision", range=[0, 1.02])
    fig.update_layout(legend={"font": {"color": TEXT}})
    return _style(fig, f"Precision-Recall curves of the positive class ({cls}, test; markers: thresholds)", 820, 520)
