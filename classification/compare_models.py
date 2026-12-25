"""
compare_models.py

Statistical comparison of two models of the binary task (e.g., STFT_binary and
STFT_no_denoise_binary: the same pipeline with and without the transient removal). Both models are
trained and evaluated with the same splits and seeds, so the comparison is paired: the two models
predict the same fragments.

Difference: Δ = metric of model B - metric of model A (A and B: first and second type of -t). The
fragments of the same patient are not independent, so the resamples and the permutations are of
patients (with all their fragments). Two-sided tests.

    1. Cross-validation, fold level: metrics of each fold (validation predictions of its model), with
       the 5 folds and corrected (without the tuning fold, see src/training/summary.py):
        - Paired t-test
        - Corrected resampled t-test (Nadeau & Bengio, 2003): the training sets of the folds
          overlap, so the paired t-test underestimates the variance of Δ
        - Wilcoxon signed-rank test (exact). With 5 folds its p-value is at least 0.0625 (4 folds:
          0.125), so it can never be significant
        - Bayesian correlated t-test (Benavoli et al., 2017): posterior probabilities of Δ < -ROPE
          (A better), |Δ| <= ROPE (equivalent) and Δ > ROPE (B better)
    2. Cross-validation, fragment level (validation predictions of every fold). Metric of each model
       = mean of the metrics of the folds:
        - Paired bootstrap of the patients (within each fold): confidence intervals of Δ and of the
          metric of each model, and p-value
        - Permutation test: the predictions of the two models are swapped in a random half of the
          patients. The scores are replaced by their ranks in each fold (same PR-AUC and ROC-AUC),
          so that both models have the same scale
        - McNemar test of the correct predictions: exact (fragments assumed independent) and
          clustered by patient (Durkalski et al., 2003)
    3. Test set (ensembles): the same tests as in step 2, and the DeLong test of the ROC-AUC
       (fragments assumed independent)
    4. Save the figures

Metrics: PR-AUC (primary metric) and ROC-AUC, and those of the decision thresholds: precision,
recall, F1, balanced accuracy, MCC and recall of each type of adventitious sound. In the
cross-validation, with the default (_default) and the optimized (_optimized) thresholds of each
fold; in the test set, with the thresholds of the ensemble. The p-values of steps 2 and 3 are also
corrected for multiple comparisons (Holm) over all the metrics.

{model} = {type}_binary, as in train_classifier.py. Only the binary task is supported. Existing
results of the same comparison are overwritten.

Requires:
    classification/splits/splits.csv
    classification/results/{model}/cv/cv_predictions.csv (train_classifier.py), of both models
    classification/results/{model}/test/test_predictions.csv (evaluate_classifier.py), of both models

Generates:
    classification/results/comparison/{model_a}_vs_{model_b}/
        cv_folds.csv: metrics of each fold and model, and Δ
        cv_tests.csv: tests of step 1
        validation_tests.csv, test_tests.csv: metrics, Δ, confidence intervals and p-values (steps 2
            and 3)
        validation_bootstrap.csv, test_bootstrap.csv: bootstrap resamples of Δ
        validation_mcnemar.csv, test_mcnemar.csv: McNemar tests
        figures/{figure}.{png, svg, html}: fold_metrics, posteriors, significance, differences,
            bootstrap and pr_curves

Execution:
    python classification/compare_models.py -t <type_a> <type_b> [--only-figures]
        - type_a, type_b: RTFs used as input of the models (model A: reference):
            - STFT
            - STFT_no_denoise
            - STFT_dB
        --only-figures: Only save the figures (step 4), from the .csv files already saved
"""


import argparse
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from hyperparameter_tuning import RTFS, SPLITS_PATH, TASKS, save_figure
from src.data.class_to_idx import FILTERED_IDX
from src.training.summary import TUNING_FOLD
from src.utils import comparison_figures
from src.utils.paths import get_comparison_path, get_cv_path, get_test_path


TASK = "binary"
PATIENT_COL = "name"
FOLD_SUBSETS = ["all", "corrected"]  # corrected: without TUNING_FOLD

N_BOOTSTRAP = 2000
N_PERMUTATIONS = 2000
SEED = 42
CONFIDENCE = 0.95
ROPE = 0.01  # Region of practical equivalence of the Bayesian test (|Δ| <= ROPE)


# ----------------------------------------------------------------------------------------------- #
# Metrics (weighted: the bootstrap gives each fragment the number of times its patient is drawn)  #
# ----------------------------------------------------------------------------------------------- #

def ranking_metrics(y_true: np.ndarray, score: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    """
    PR-AUC (average precision, as sklearn's average_precision_score) and ROC-AUC (as
    roc_auc_score) of the positive class. With integer weights, they are the metrics of the
    fragments repeated that number of times.

    Parameters
    ----------
    y_true: np.ndarray
        True classes (0 or 1), of shape (N,)
    score: np.ndarray
        Score of the positive class, of shape (N,). Only its order matters
    weights: np.ndarray
        Weight of each fragment, of shape (N,)

    Returns
    -------
    dict[str, float]
        pr_auc and roc_auc
    """
    order = np.argsort(-score, kind="mergesort")
    score, y_true, weights = score[order], y_true[order], weights[order]
    last = np.r_[score[1:] != score[:-1], True]  # Last fragment of each distinct score (threshold)
    tp = np.cumsum(weights * y_true)[last]
    fp = np.cumsum(weights * (1 - y_true))[last]

    recall = tp / tp[-1]
    fpr = fp / fp[-1]
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=tp + fp > 0)

    return {
        "pr_auc": float(np.sum(np.diff(recall, prepend=0) * precision)),
        "roc_auc": float(np.sum(np.diff(fpr, prepend=0) * (recall + np.r_[0, recall[:-1]]) / 2)),
    }


def threshold_metrics(y_true: np.ndarray, y_pred: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    """
    Metrics of the predictions, as src/training/thresholds.compute_metrics (0 when undefined).

    Parameters
    ----------
    y_true, y_pred: np.ndarray
        True and predicted classes (0 or 1), of shape (N,)
    weights: np.ndarray
        Weight of each fragment, of shape (N,)

    Returns
    -------
    dict[str, float]
        precision, recall and f1 of the positive class, balanced_accuracy and mcc
    """
    tp = np.sum(weights * y_true * y_pred)
    fp = np.sum(weights * (1 - y_true) * y_pred)
    fn = np.sum(weights * y_true * (1 - y_pred))
    tn = np.sum(weights * (1 - y_true) * (1 - y_pred))

    recall = tp / (tp + fn)
    denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "precision": float(tp / (tp + fp)) if tp + fp > 0 else 0.0,
        "recall": float(recall),
        "f1": float(2 * tp / (2 * tp + fp + fn)) if tp > 0 else 0.0,
        "balanced_accuracy": float((recall + tn / (tn + fp)) / 2),
        "mcc": float((tp * tn - fp * fn) / denominator) if denominator > 0 else 0.0,
    }


def compute_metrics(
        group: dict,
        score: np.ndarray,
        preds: dict[str, np.ndarray],
        weights: np.ndarray,
    ) -> dict[str, float]:
    """
    All the metrics of one model in a group of fragments (a fold or the test set).

    Parameters
    ----------
    group: dict
        Group of fragments (see `build_group`)
    score: np.ndarray
        Score of each fragment, of shape (N,)
    preds: dict[str, np.ndarray]
        Predictions (0 or 1) of each kind of thresholds, of shape (N,). Kind "": no suffix
    weights: np.ndarray
        Weight of each fragment, of shape (N,)

    Returns
    -------
    dict[str, float]
        pr_auc, roc_auc, and the metrics of `threshold_metrics` and recall_{type} of each kind of
        thresholds (NaN if the type has no fragments)
    """
    y_true = group["y"]
    metrics = ranking_metrics(y_true, score, weights)
    for kind, y_pred in preds.items():
        suffix = f"_{kind}" if kind else ""
        metrics.update({f"{name}{suffix}": value for name, value in threshold_metrics(y_true, y_pred, weights).items()})
        for sound_type, mask in group["types"].items():
            support = np.sum(weights * mask)
            metrics[f"recall_{sound_type}{suffix}"] = float(np.sum(weights * mask * y_pred) / support) if support > 0 else np.nan
    return metrics


def evaluate_groups(groups: list[dict], weights: list[np.ndarray] | None = None, swaps: list[np.ndarray] | None = None) -> np.ndarray:
    """
    Metrics of both models in each group.

    Parameters
    ----------
    groups: list[dict]
        Groups of fragments (see `build_group`)
    weights: list[np.ndarray] | None, optional
        Weights of the fragments of each group (default = None: 1)
    swaps: list[np.ndarray] | None, optional
        Fragments of each group whose predictions are swapped between the models (default = None:
        none)

    Returns
    -------
    np.ndarray
        Metrics, of shape (2, G, M): model (A, B), group and metric (in the order of
        groups[0]["metrics"])
    """
    values = np.empty((2, len(groups), len(groups[0]["metrics"])))
    for g, group in enumerate(groups):
        w = np.ones(len(group["y"])) if weights is None else weights[g]
        scores, preds = group["scores"], group["preds"]
        if swaps is not None:
            scores = np.where(swaps[g], scores[::-1], scores)
            preds = {kind: np.where(swaps[g], pred[::-1], pred) for kind, pred in preds.items()}
        for m in range(2):
            metrics = compute_metrics(group, scores[m], {kind: pred[m] for kind, pred in preds.items()}, w)
            values[m, g] = [metrics[name] for name in group["metrics"]]
    return values


# ----------------------------------------------------------------------------------------------- #
# Data                                                                                            #
# ----------------------------------------------------------------------------------------------- #

def build_group(df: pd.DataFrame, kinds: list[str]) -> dict:
    """
    Group of fragments (a fold or the test set) with the predictions of both models.

    Parameters
    ----------
    df: pd.DataFrame
        One row per fragment, with the columns y, label, PATIENT_COL, score_{a, b} and
        pred{_kind}_{a, b} (see `load_predictions`)
    kinds: list[str]
        Kinds of thresholds ("": the predictions have no suffix)

    Returns
    -------
    dict
        y (N,), types (mask of each type of adventitious sound), patients (index of the patient of
        each fragment, from 0), n_patients, scores (2, N: ranks of the scores of each model in the
        group), preds ({kind: (2, N)}), patient_ids (N,) and metrics (names)
    """
    patients, uniques = pd.factorize(df[PATIENT_COL])
    types = sorted(FILTERED_IDX, key=FILTERED_IDX.get)[1:]  # Types of adventitious sound
    group = {
        "y": df["y"].to_numpy(dtype=float),
        "types": {label: (df["label"] == label).to_numpy(dtype=float) for label in types},
        "patients": patients,
        "n_patients": len(uniques),
        # The ranks keep the order (same PR-AUC and ROC-AUC) and give both models the same scale
        "scores": np.stack([stats.rankdata(df[f"score_{m}"]) / len(df) for m in "ab"]),
        "preds": {
            kind: np.stack([df[f"pred{'_' + kind if kind else ''}_{m}"].to_numpy(dtype=float) for m in "ab"])
            for kind in kinds
        },
        "patient_ids": df[PATIENT_COL].to_numpy(),
    }
    group["metrics"] = list(compute_metrics(group, group["scores"][0], {k: p[0] for k, p in group["preds"].items()}, np.ones(len(df))))
    return group


def load_predictions(model_names: list[str], stage: str) -> pd.DataFrame:
    """
    Predictions of both models, matched by fragment.

    Parameters
    ----------
    model_names: list[str]
        Names of the models A and B
    stage: str
        "cv" (cv_predictions.csv) or "test" (test_predictions.csv)

    Returns
    -------
    pd.DataFrame
        One row per fragment: id, PATIENT_COL, label (type of sound), fold (cv), y (1: positive
        class), score_{a, b} (score of the positive class) and pred{_kind}_{a, b} (1: positive)
    """
    classes = sorted(TASKS[TASK]["class_to_idx"], key=TASKS[TASK]["class_to_idx"].get)
    positive = classes[1]
    splits = pd.read_csv(SPLITS_PATH)[["id", PATIENT_COL, "label"]]

    merged = None
    for m, name in zip("ab", model_names):
        if stage == "cv":
            path = get_cv_path(name) / "cv_predictions.csv"
        else:
            path = get_test_path(name) / "test_predictions.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Predictions not found: {path} (run it from the project root)")
        df = pd.read_csv(path, float_precision="round_trip")
        df = df.drop(columns=[col for col in ["label"] if col in df])
        pred_cols = [col for col in df if col.startswith("pred")]
        df[pred_cols] = (df[pred_cols] == positive).astype(int)
        df = df.rename(columns={f"prob_{positive}": "score"})
        df = df.rename(columns={col: f"{col}_{m}" for col in ["score", *pred_cols]})

        if merged is None:
            merged = df
        else:
            keys = ["id", "true"] + (["fold"] if stage == "cv" else [])
            n_a, n_b = len(merged), len(df)
            merged = merged.merge(df, on=keys, how="inner", validate="one_to_one")
            if not len(merged) == n_a == n_b:
                raise ValueError(f"The {stage} predictions of the models are not of the same fragments")

    merged["y"] = (merged.pop("true") == positive).astype(int)
    return splits.merge(merged, on="id", how="inner", validate="one_to_one")


# ----------------------------------------------------------------------------------------------- #
# Tests                                                                                           #
# ----------------------------------------------------------------------------------------------- #

def holm(p_values: np.ndarray) -> np.ndarray:
    """
    Holm correction of p-values for multiple comparisons (NaN are ignored)
    """
    p_values = np.asarray(p_values, dtype=float)
    adjusted = np.full_like(p_values, np.nan)
    valid = np.flatnonzero(~np.isnan(p_values))
    order = valid[np.argsort(p_values[valid])]
    n = len(order)
    adjusted[order] = np.minimum(np.maximum.accumulate((n - np.arange(n)) * p_values[order]), 1)
    return adjusted


def fold_tests(values_a: np.ndarray, values_b: np.ndarray, ratio: float) -> dict[str, float]:
    """
    Tests of the paired metrics of the folds (step 1 of the description of the script).

    Parameters
    ----------
    values_a, values_b: np.ndarray
        Metric of each fold, of models A and B, of shape (k,)
    ratio: float
        Mean ratio n_val / n_train of the folds (correction of Nadeau & Bengio)

    Returns
    -------
    dict[str, float]
        mean_a, mean_b, mean_diff, std_diff, p_ttest, p_corrected_ttest, p_wilcoxon, scale
        (posterior scale of Δ, Student's t with k - 1 degrees of freedom centred at mean_diff),
        prob_a_better, prob_equivalent and prob_b_better
    """
    diff = values_b - values_a
    k = len(diff)
    mean, std = diff.mean(), diff.std(ddof=1)
    scale = np.sqrt((1 / k + ratio) * std ** 2)
    results = {
        "mean_a": values_a.mean(), "mean_b": values_b.mean(), "mean_diff": mean, "std_diff": std,
        "p_ttest": np.nan, "p_corrected_ttest": np.nan, "p_wilcoxon": np.nan, "scale": scale,
        "prob_a_better": np.nan, "prob_equivalent": np.nan, "prob_b_better": np.nan,
    }
    if np.isnan(diff).any() or not scale > 0:
        return results

    posterior = stats.t(df=k - 1, loc=mean, scale=scale)
    results.update({
        "p_ttest": stats.ttest_rel(values_b, values_a).pvalue,
        "p_corrected_ttest": 2 * stats.t.sf(abs(mean) / scale, df=k - 1),
        "p_wilcoxon": stats.wilcoxon(diff, method="exact").pvalue,
        "prob_a_better": posterior.cdf(-ROPE),
        "prob_equivalent": posterior.cdf(ROPE) - posterior.cdf(-ROPE),
        "prob_b_better": posterior.sf(ROPE),
    })
    return results


def resample_metrics(groups: list[dict], method: str, n: int) -> np.ndarray:
    """
    Metrics of both models in each group, in paired resamples of the patients.

    Parameters
    ----------
    groups: list[dict]
        Groups of fragments (see `build_group`)
    method: str
        - "bootstrap": the patients of each group are drawn with replacement, the same ones for
          both models. The resamples without fragments of some class are drawn again
        - "permutation": the predictions of the models are swapped in a random half of the patients
    n: int
        Number of resamples

    Returns
    -------
    np.ndarray
        Metrics, of shape (n, 2, G, M): resample, model (A, B), group and metric
    """
    rng = np.random.default_rng(SEED)
    values = np.empty((n, 2, len(groups), len(groups[0]["metrics"])))
    for i in range(n):
        weights, swaps = None, None
        if method == "bootstrap":
            weights = []
            for group in groups:
                while True:
                    counts = np.bincount(rng.integers(group["n_patients"], size=group["n_patients"]), minlength=group["n_patients"])
                    w = counts[group["patients"]].astype(float)
                    if 0 < np.sum(w * group["y"]) < np.sum(w):
                        break
                weights.append(w)
        else:
            swaps = [(rng.random(group["n_patients"]) < 0.5)[group["patients"]] for group in groups]
        values[i] = evaluate_groups(groups, weights=weights, swaps=swaps)
    return values


def _nanmean(values: np.ndarray, axis: int) -> np.ndarray:
    """
    Mean without NaN (NaN if all of them are NaN, without warning)
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(values, axis=axis)


def fragment_tests(
        metrics: list[str],
        values: np.ndarray,
        bootstrap: np.ndarray,
        permutation: np.ndarray,
    ) -> pd.DataFrame:
    """
    Δ, bootstrap confidence interval and p-values of each metric (steps 2 and 3).

    Parameters
    ----------
    metrics: list[str]
        Names of the metrics
    values: np.ndarray
        Metrics of the models (mean of the groups), of shape (2, M)
    bootstrap: np.ndarray
        Metrics of the models in the bootstrap resamples (mean of the groups), of shape (n, 2, M)
    permutation: np.ndarray
        Δ in the permutation resamples (mean of the groups), of shape (n, M)

    Returns
    -------
    pd.DataFrame
        One row per metric: value_a, value_b, diff, ci_low, ci_high (confidence interval of Δ),
        p_bootstrap (two-sided: twice the fraction of resamples on the less frequent side of 0,
        counting the observed Δ, so that it is never 0), p_permutation (fraction of permutations
        with |Δ| at least the observed one, counting the observed), p_holm (Holm correction of
        p_permutation) and ci_low_{a, b}, ci_high_{a, b} (confidence interval of each model)
    """
    diff = values[1] - values[0]
    tail = (1 - CONFIDENCE) / 2
    models = bootstrap
    bootstrap = models[:, 1] - models[:, 0]
    valid = ~np.isnan(bootstrap)
    n_valid = valid.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        below = (1 + ((bootstrap <= 0) & valid).sum(axis=0)) / (1 + n_valid)
        above = (1 + ((bootstrap >= 0) & valid).sum(axis=0)) / (1 + n_valid)
        extreme = (np.abs(permutation) >= np.abs(diff) - 1e-12).sum(axis=0)
        p_permutation = (1 + extreme) / (1 + (~np.isnan(permutation)).sum(axis=0))
    p_permutation[np.isnan(diff)] = np.nan

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        ci = np.nanquantile(bootstrap, [tail, 1 - tail], axis=0)
        ci_models = np.nanquantile(models, [tail, 1 - tail], axis=0)  # (2, 2, M): bound, model, metric
    tests = pd.DataFrame({
        "metric": metrics,
        "value_a": values[0],
        "value_b": values[1],
        "diff": diff,
        "ci_low": ci[0],
        "ci_high": ci[1],
        "p_bootstrap": np.minimum(2 * np.minimum(below, above), 1),
        "p_permutation": p_permutation,
    })
    tests["p_holm"] = holm(tests["p_permutation"])
    for m, model in enumerate("ab"):
        tests[f"ci_low_{model}"] = ci_models[0, m]
        tests[f"ci_high_{model}"] = ci_models[1, m]
    return tests


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, patients: np.ndarray) -> dict[str, float]:
    """
    McNemar test of the correct predictions of the two models: exact (binomial, fragments assumed
    independent) and clustered by patient (Durkalski et al., 2003).

    Parameters
    ----------
    y_true, pred_a, pred_b: np.ndarray
        True classes and predictions of models A and B, of shape (N,)
    patients: np.ndarray
        Patient of each fragment, of shape (N,)

    Returns
    -------
    dict[str, float]
        n, both_correct, only_a (correct only with model A), only_b, both_wrong, p_exact and
        p_clustered
    """
    correct_a, correct_b = pred_a == y_true, pred_b == y_true
    only_a, only_b = correct_a & ~correct_b, correct_b & ~correct_a
    n_a, n_b = int(only_a.sum()), int(only_b.sum())

    # Clustered: discordant pairs of each patient
    codes = pd.factorize(patients)[0]
    per_patient = np.bincount(codes, weights=only_a.astype(float) - only_b)
    denominator = np.sum(per_patient ** 2)

    return {
        "n": len(y_true),
        "both_correct": int((correct_a & correct_b).sum()),
        "only_a": n_a,
        "only_b": n_b,
        "both_wrong": int((~correct_a & ~correct_b).sum()),
        "p_exact": stats.binomtest(n_a, n_a + n_b).pvalue if n_a + n_b > 0 else 1.0,
        "p_clustered": stats.chi2.sf(per_patient.sum() ** 2 / denominator, df=1) if denominator > 0 else 1.0,
    }


def delong_test(y_true: np.ndarray, score_a: np.ndarray, score_b: np.ndarray) -> dict[str, float]:
    """
    DeLong test of the difference of the ROC-AUC of two correlated scores (fast version of Sun &
    Xu, 2014). The fragments are assumed independent.

    Parameters
    ----------
    y_true: np.ndarray
        True classes (0 or 1), of shape (N,)
    score_a, score_b: np.ndarray
        Scores of models A and B, of shape (N,)

    Returns
    -------
    dict[str, float]
        auc_a, auc_b, se (standard error of Δ), z and p
    """
    positive, negative = y_true == 1, y_true == 0
    m, n = positive.sum(), negative.sum()
    scores = np.stack([score_a, score_b])
    aucs, v_pos, v_neg = [], [], []
    for score in scores:
        x, y = score[positive], score[negative]
        rank_x, rank_y = stats.rankdata(x), stats.rankdata(y)
        rank_z = stats.rankdata(np.r_[x, y])
        aucs.append((rank_z[:m].sum() - m * (m + 1) / 2) / (m * n))
        v_pos.append((rank_z[:m] - rank_x) / n)
        v_neg.append(1 - (rank_z[m:] - rank_y) / m)
    covariance = np.cov(v_pos) / m + np.cov(v_neg) / n
    se = np.sqrt(covariance[0, 0] + covariance[1, 1] - 2 * covariance[0, 1])
    z = (aucs[1] - aucs[0]) / se
    return {"auc_a": aucs[0], "auc_b": aucs[1], "se": se, "z": z, "p": 2 * stats.norm.sf(abs(z))}


# ----------------------------------------------------------------------------------------------- #
# Steps                                                                                           #
# ----------------------------------------------------------------------------------------------- #

def compare_cv(model_names: list[str]) -> dict[str, pd.DataFrame]:
    """
    Steps 1 and 2 of the description of the script.

    Parameters
    ----------
    model_names: list[str]
        Names of the models A and B

    Returns
    -------
    dict[str, pd.DataFrame]
        cv_folds, cv_tests, validation_tests, validation_bootstrap and validation_mcnemar
    """
    df = load_predictions(model_names, "cv")
    kinds = ["default", "optimized"]
    folds = sorted(df["fold"].unique())
    groups = [build_group(df[df["fold"] == fold], kinds) for fold in folds]
    metrics = groups[0]["metrics"]
    subsets = {"all": np.ones(len(folds), dtype=bool), "corrected": np.array(folds) != TUNING_FOLD}
    print(f"Validation: {len(df)} fragments of {df[PATIENT_COL].nunique()} patients, folds {folds}")

    # Step 1: fold level
    values = evaluate_groups(groups)  # (2, G, M)
    cv_folds = pd.concat([
        pd.DataFrame({"fold": folds, "metric": metric, "value_a": values[0, :, j], "value_b": values[1, :, j]})
        for j, metric in enumerate(metrics)
    ], ignore_index=True)
    cv_folds["diff"] = cv_folds["value_b"] - cv_folds["value_a"]

    n_cv = len(df)
    ratios = np.array([len(group["y"]) / (n_cv - len(group["y"])) for group in groups])
    cv_tests = pd.DataFrame([
        {"folds": subset, "metric": metric, "n_folds": int(mask.sum()),
         **fold_tests(values[0, mask, j], values[1, mask, j], ratios[mask].mean())}
        for subset, mask in subsets.items() for j, metric in enumerate(metrics)
    ])

    # Step 2: fragment level
    print(f"Bootstrap ({N_BOOTSTRAP} resamples) and permutation test ({N_PERMUTATIONS} permutations)...", flush=True)
    bootstrap = resample_metrics(groups, "bootstrap", N_BOOTSTRAP)  # (n, 2, G, M)
    permutation = resample_metrics(groups, "permutation", N_PERMUTATIONS)
    permutation = permutation[:, 1] - permutation[:, 0]  # Δ, (n, G, M)

    tests, samples, mcnemar = [], [], []
    for subset, mask in subsets.items():
        boot = _nanmean(bootstrap[:, :, mask], axis=2)  # (n, 2, M)
        tests.append(fragment_tests(
            metrics, _nanmean(values[:, mask], axis=1), boot, _nanmean(permutation[:, mask], axis=1)
        ).assign(folds=subset))
        samples.append(pd.DataFrame(boot[:, 1] - boot[:, 0], columns=metrics).assign(folds=subset, resample=np.arange(N_BOOTSTRAP)))

        subset_df = df[df["fold"].isin(np.array(folds)[mask])]
        for kind in kinds:
            mcnemar.append({"folds": subset, "thresholds": kind, **mcnemar_test(
                subset_df["y"].to_numpy(), subset_df[f"pred_{kind}_a"].to_numpy(),
                subset_df[f"pred_{kind}_b"].to_numpy(), subset_df[PATIENT_COL].to_numpy(),
            )})

    tests = pd.concat(tests, ignore_index=True)
    samples = pd.concat(samples, ignore_index=True)
    return {
        "cv_folds": cv_folds,
        "cv_tests": cv_tests,
        "validation_tests": tests[["folds", *tests.columns.drop("folds")]],
        "validation_bootstrap": samples[["folds", "resample", *metrics]],
        "validation_mcnemar": pd.DataFrame(mcnemar),
    }


def compare_test(model_names: list[str]) -> dict[str, pd.DataFrame]:
    """
    Step 3 of the description of the script.

    Parameters
    ----------
    model_names: list[str]
        Names of the models A and B

    Returns
    -------
    dict[str, pd.DataFrame]
        test_tests, test_bootstrap and test_mcnemar
    """
    df = load_predictions(model_names, "test")
    group = build_group(df, [""])
    metrics = group["metrics"]
    print(f"Test: {len(df)} fragments of {df[PATIENT_COL].nunique()} patients")

    print(f"Bootstrap ({N_BOOTSTRAP} resamples) and permutation test ({N_PERMUTATIONS} permutations)...", flush=True)
    bootstrap = resample_metrics([group], "bootstrap", N_BOOTSTRAP)[:, :, 0]  # (n, 2, M)
    permutation = resample_metrics([group], "permutation", N_PERMUTATIONS)[:, :, 0]
    permutation = permutation[:, 1] - permutation[:, 0]  # Δ, (n, M)
    tests = fragment_tests(metrics, evaluate_groups([group])[:, 0], bootstrap, permutation)

    delong = delong_test(df["y"].to_numpy(), df["score_a"].to_numpy(), df["score_b"].to_numpy())
    tests["p_delong"] = np.where(tests["metric"] == "roc_auc", delong["p"], np.nan)

    mcnemar = mcnemar_test(df["y"].to_numpy(), df["pred_a"].to_numpy(), df["pred_b"].to_numpy(), df[PATIENT_COL].to_numpy())
    return {
        "test_tests": tests,
        "test_bootstrap": pd.DataFrame(bootstrap[:, 1] - bootstrap[:, 0], columns=metrics).assign(resample=np.arange(N_BOOTSTRAP)),
        "test_mcnemar": pd.DataFrame([{"thresholds": "ensemble", **mcnemar}]),
    }


def get_model_names(rtf_types: list[str]) -> list[str]:
    """
    Names of the models of the RTFs, in the binary task
    """
    return [f"{rtf_type}{TASKS[TASK]['suffix']}" for rtf_type in rtf_types]


def save_comparison_figures(rtf_types: list[str]) -> None:
    """
    Saves the figures of the comparison (see src/utils/comparison_figures.py). Only the stored
    results (.csv files) are needed.

    Parameters
    ----------
    rtf_types: list[str]
        The types of RTF of models A and B
    """
    model_names = get_model_names(rtf_types)
    results_path = get_comparison_path(*model_names)
    names = ["cv_folds", "cv_tests", "validation_tests", "validation_bootstrap", "test_tests", "test_bootstrap"]
    missing = [f"{name}.csv" for name in names if not (results_path / f"{name}.csv").is_file()]
    if missing:
        raise FileNotFoundError(f"Missing in {results_path}: {', '.join(missing)} (run it from the project root)")
    results = {name: pd.read_csv(results_path / f"{name}.csv", float_precision="round_trip") for name in names}
    predictions = {
        name: pd.read_csv(get_test_path(name) / "test_predictions.csv", float_precision="round_trip")
        for name in model_names
    }

    figures = {
        "fold_metrics": comparison_figures.plot_fold_metrics(results["cv_folds"], model_names),
        "posteriors": comparison_figures.plot_posteriors(results["cv_tests"], ROPE),
        "significance": comparison_figures.plot_significance(results["validation_tests"], results["test_tests"], model_names),
        "differences": comparison_figures.plot_differences(results["validation_tests"], results["test_tests"], model_names),
        "bootstrap": comparison_figures.plot_bootstrap(results["validation_bootstrap"], results["test_bootstrap"], model_names),
        "pr_curves": comparison_figures.plot_pr_curves(predictions),
    }
    for name, fig in figures.items():
        save_figure(fig, results_path / "figures", name, scale=3)
    print(f"Figures folder: {results_path / 'figures'}")


def compare_models(rtf_types: list[str]) -> None:
    """
    Compares the models of the given RTFs (see the steps in the description of the script).

    Parameters
    ----------
    rtf_types: list[str]
        The types of RTF of models A (reference) and B
    """
    model_names = get_model_names(rtf_types)
    print(f"Model A: {model_names[0]}\nModel B: {model_names[1]}\nDifference = B - A\n")

    results = {**compare_cv(model_names), **compare_test(model_names)}

    results_path = get_comparison_path(*model_names)
    results_path.mkdir(parents=True, exist_ok=True)
    for name, df in results.items():
        df.to_csv(results_path / f"{name}.csv", index=False)

    main_metrics = ["pr_auc", "roc_auc", "f1_optimized", "mcc_optimized"]
    columns = ["folds", "metric", "mean_diff", "p_ttest", "p_corrected_ttest", "p_wilcoxon", "prob_a_better", "prob_equivalent", "prob_b_better"]
    print("\nCROSS-VALIDATION, FOLD LEVEL")
    print(results["cv_tests"].loc[results["cv_tests"]["metric"].isin(main_metrics), columns].to_string(index=False, float_format="{:.4f}".format))
    print("\nCROSS-VALIDATION, FRAGMENT LEVEL")
    tests = results["validation_tests"]
    print(tests[tests["metric"].isin(main_metrics)].to_string(index=False, float_format="{:.4f}".format))
    print(results["validation_mcnemar"].to_string(index=False, float_format="{:.4f}".format))
    print("\nTEST")
    tests = results["test_tests"]
    print(tests[tests["metric"].isin([name.removesuffix("_optimized") for name in main_metrics])].to_string(index=False, float_format="{:.4f}".format))
    print(results["test_mcnemar"].to_string(index=False, float_format="{:.4f}".format))

    print("\nSaving figures...", flush=True)
    save_comparison_figures(rtf_types)
    print(f"\nResults folder: {results_path}")


def main():
    print()
    parser = argparse.ArgumentParser(description="Statistical comparison of two models (binary task)")
    parser.add_argument("-t", "--types", required=True, nargs=2, choices=RTFS, metavar=("TYPE_A", "TYPE_B"), help=f"Types of RTF of models A (reference) and B: {', '.join(RTFS)}")
    parser.add_argument("--only-figures", action="store_true", help="Only save the figures, from the results already saved")
    args = parser.parse_args()
    if args.types[0] == args.types[1]:
        parser.error("The two types must be different")

    if args.only_figures:
        save_comparison_figures(args.types)
    else:
        compare_models(args.types)


if __name__ == "__main__":
    main()
