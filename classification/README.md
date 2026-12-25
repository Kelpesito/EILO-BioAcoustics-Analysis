# 🧠 Classification — Respiratory Sound Classification

This folder contains the **classification pipeline** for the **EILO-BioAcoustics-Analysis** project. It takes the fragment-level audio and time–frequency representations prepared by the [📊 Dataset pipeline](../dataset/README.md) and trains models to classify pediatric respiratory sounds.

The pipeline is currently **a work in progress**. The train/val/test split, the hyperparameter tuning, the training (cross-validation and ensemble) and the evaluation of the baseline 2D-CNN, and the statistical comparison of two models, are in place; the ablation study and the hierarchical-classification experiments are planned but not yet implemented (see [📋 Status](#-status) for a per-stage checklist).

---

## Table of Contents

- [📂 Repository layout](#-repository-layout)
- [⚙️ Quickstart](#️-quickstart)
- [🔁 Pipeline overview](#-pipeline-overview)
- [1️⃣ Build patient-level data splits — get_splits.py](#1️⃣-build-patient-level-data-splits--get_splitspy)
- [2️⃣ Tune the hyperparameters — hyperparameter_tuning.py](#2️⃣-tune-the-hyperparameters--hyperparameter_tuningpy)
    - [🖼️ Save the figures of a stored study](#️-save-the-figures-of-a-stored-study--save_study_figurespy)
- [3️⃣ Train the classifier — train_classifier.py](#3️⃣-train-the-classifier--train_classifierpy)
- [4️⃣ Evaluate the final model — evaluate_classifier.py](#4️⃣-evaluate-the-final-model--evaluate_classifierpy)
- [5️⃣ Compare two models — compare_models.py](#5️⃣-compare-two-models--compare_modelspy)
- [🏋️ Training and hyperparameter tuning](#️-training-and-hyperparameter-tuning)
    - [🧱 CNN architecture](#-cnn-architecture--cnn2dpy)
    - [📈 Monitored score](#-monitored-score--ema-of-validation-macro-pr-auc)
    - [📉 Learning rate scheduler](#-learning-rate-scheduler--build_schedulerpy)
    - [🎛️ Hyperparameter search space](#️-hyperparameter-search-space--tunepy)
    - [🎚️ Decision thresholds](#️-decision-thresholds--thresholdspy)
    - [🤝 Final model](#-final-model--ensemblepy)
    - [📊 TensorBoard logs](#-tensorboard-logs)
- [🧪 Ablation study — Selection of model architecture](#-ablation-study--selection-of-model-architecture)
    - [🎨 Select 2D representations (stage 1)](#-select-2d-representations-stage-1)
    - [🎵 Select 1D representation (stage 2)](#-select-1d-representation-stage-2)
    - [🔗 Select input fusion (stage 3)](#-select-input-fusion-stage-3)
    - [🏗️ Modify the CNN (stage 4)](#️-modify-the-cnn-stage-4)
    - [🧩 Late fusion with attention (stage 5)](#-late-fusion-with-attention-stage-5)
    - [🧠 Classifier choice (stage 6)](#-classifier-choice-stage-6)
    - [🪜 Classification type (stage 7)](#-classification-type-stage-7)
- [📁 Final folder layout](#-final-folder-layout)
- [📓 Notebooks](#-notebooks)
- [📋 Status](#-status)

---

## 📂 Repository layout

When you clone the repository, the `classification/` folder ships with the split-generation script/notebook, the scripts of steps 2 to 5, the `training.ipynb`, `model_comparison.ipynb` and `explainability.ipynb` notebooks, and the full `src/` package (model, data, training, tuning and explainability code) — together with the final models already trained, the models of their folds, their Optuna studies, their cross-validation and test results (`.csv`) and their figures, but no TensorBoard logs. After running the steps below, see [📁 Final folder layout](#-final-folder-layout) for what ends up in this directory.

```
classification/
├── README.md                    ← this file
├── get_splits.py                ← step 1
├── data_splits.ipynb            ← interactive version of step 1
├── hyperparameter_tuning.py     ← step 2
├── save_study_figures.py        ← figures of a stored study of step 2 (without training)
├── train_classifier.py          ← step 3
├── evaluate_classifier.py       ← step 4
├── compare_models.py            ← step 5
├── training.ipynb               ← tables and figures of the results of steps 1 to 4
├── model_comparison.ipynb       ← tables and figures of the comparison of step 5
├── explainability.ipynb         ← explainability of a model (Grad-CAM and occlusion)
├── models/
│   └── <model>_ensemble.pt      ← final model (step 3), e.g. STFT_binary_ensemble.pt
├── results/
│   └── <model>/                 ← e.g. STFT_binary
│       ├── optuna/              ← Optuna study (<model>.db) + figures/ (step 2)
│       ├── cv/                  ← cross-validation results (.csv) + figures/ (step 3)
│       ├── models/cv/           ← model of each fold, <model>_fold_<k>.pt (step 3)
│       └── test/                ← test results (.csv) + figures/ (step 4)
└── src/                         ← model definitions, data pipeline, training & tuning logic
    ├── data/
    │   ├── class_to_idx.py      ← label ↔ index dictionaries (multiclass / hierarchical)
    │   ├── dataset.py           ← ImageDataset (reads .tiff per item) / CachedImageDataset (in-memory cache)
    │   ├── dataloaders.py       ← train/val DataLoaders + inverse-frequency class weights
    │   └── transforms.py        ← SpecAugment-style augmentations (circular shift, time/freq mask, noise)
    ├── models/
    │   ├── cnn2d.py             ← configurable 2D-CNN classifier (CNNClassifier_MultiClass / CNNClassifier_Binary)
    │   └── ensemble.py          ← ensemble of the models of the CV folds (CNNEnsemble)
    ├── training/
    │   ├── train.py             ← train/eval loop; single-fold fit() and 5-fold train_cv()
    │   ├── callbacks/
    │   │   ├── early_stopping.py ← early stopping on the monitored score
    │   │   ├── ema.py            ← exponential moving average of the monitored metric
    │   │   └── lwu_ca.py          ← linear warmup + cosine annealing LR schedule (alternative, not used by default)
    │   ├── losses.py            ← FocalLoss / BinaryFocalLoss
    │   ├── thresholds.py        ← optimization of the decision thresholds
    │   ├── calibration.py       ← temperature scaling of the models of the ensemble
    │   └── summary.py           ← mean and std of the metrics over the folds (all and corrected)
    ├── tuning/
    │   └── tune.py              ← Optuna hyperparameter search (model + training params)
    ├── explainability/
    │   ├── attribution.py       ← Grad-CAM and occlusion of the binary classifiers and ensembles
    │   └── data.py              ← models, images and time/frequency axes for the explainability
    └── utils/
        ├── build_loss.py        ← loss factory (cross-entropy / focal, multiclass / binary)
        ├── build_optimizer.py   ← optimizer factory (Adam / AdamW / SGD)
        ├── build_scheduler.py   ← LR scheduler factory (default: ReduceLROnPlateau; lwu_ca available as alternative)
        ├── checkpoint.py        ← save / load trained models (individual or ensemble)
        ├── cv_figures.py        ← figures of the cross-validation and the thresholds
        ├── test_figures.py      ← figures of the evaluation on the test set
        ├── comparison_figures.py ← figures of the comparison of two models
        ├── explainability_figures.py ← figures of the explainability
        ├── paths.py             ← paths of the results of each model
        └── seed.py              ← reproducibility seeding
```

The ablation-study scripts themselves (one per stage, see below) are still planned and not yet present.

---

## ⚙️ Quickstart

From the project root, after running the [📊 Dataset pipeline](../dataset/README.md) end-to-end:

```bash
# 1. Build patient-level train/val/test splits
python classification/get_splits.py

# 2. Tune the hyperparameters of the 2D-CNN (-s saves the Optuna study and its figures)
python classification/hyperparameter_tuning.py -t STFT -s

# 3. Train the 2D-CNN with the best hyperparameters (cross-validation, thresholds and ensemble)
python classification/train_classifier.py -t STFT

# 4. Evaluate the final model on the test set
python classification/evaluate_classifier.py -t STFT

# 5. Compare two models of the binary task (steps 2 to 4 run with -c binary for both types)
python classification/compare_models.py -t STFT STFT_no_denoise
python classification/compare_models.py -t STFT STFT_dB
```

The ablation stages below are not yet implemented. Each one will take the output of the previous one plus `fragments_metadata.csv` and is designed to be runnable independently for ablation purposes.

---

## 🔁 Pipeline overview

| Step | Script | Input | Output |
|:----:|:-------|:------|:-------|
| **1** | `get_splits.py` | `fragments_metadata_filtered.csv` | `splits/splits.csv` |
| **2** | `hyperparameter_tuning.py` | `splits/splits.csv`, `dataset/dataset/spectrogram/*.tiff` | `results/<model>/tensorboard/optuna/`, `results/<model>/optuna/` (with `-s`) |
| **3** | `train_classifier.py` | `splits/splits.csv`, `dataset/dataset/spectrogram/*.tiff`, `results/<model>/optuna/<model>.db` | `models/<model>_ensemble.pt`, `results/<model>/cv/`, `results/<model>/models/cv/`, `results/<model>/tensorboard/cv/` |
| **4** | `evaluate_classifier.py` | `splits/splits.csv`, `dataset/dataset/spectrogram/*.tiff`, `models/<model>_ensemble.pt` | `results/<model>/test/` |
| **5** | `compare_models.py` | `splits/splits.csv`, `results/<model>/cv/cv_predictions.csv` and `results/<model>/test/test_predictions.csv` of both models | `results/comparison/<model_a>_vs_<model_b>/` |
| **?** | *(planned)* | — | — |

Only the data-split, hyperparameter-tuning, training, evaluation and comparison steps are implemented. The remaining stages of the pipeline are still being defined — see [🧪 Ablation study](#-ablation-study--selection-of-model-architecture) for the current design sketch.

---

## 1️⃣ Build patient-level data splits — `get_splits.py`

Partitions the fragments into disjoint **train / validation / test** sets at the **patient level**, so that all fragments from a given patient land in the same split. This prevents patient leakage between splits and is the only safeguard against overly optimistic evaluation numbers.

The split is written as a single CSV that assigns every fragment to one of the three sets:

```
classification/
└── splits/
    └── splits.csv    # columns: fragment_id, name (patient), split ∈ {train, val, test}
```

The split uses `StratifiedGroupKFold` with 5 folds to preserve the original label proportions, yielding roughly a **64 / 16 / 20** train / val / test partition.

**Run:**
```bash
python classification/get_splits.py
```

**Notebook equivalent:** `data_splits.ipynb` performs the same operation interactively, with the additional ability to inspect split statistics and patient-distribution histograms before saving.

> The splits produced here are the canonical input for every downstream training step.

---

## 2️⃣ Tune the hyperparameters — `hyperparameter_tuning.py`

Searches the hyperparameters of the baseline 2D-CNN with [Optuna](https://optuna.org/), taking as input one of the time–frequency representations (RTFs) produced by the [📊 Dataset pipeline](../dataset/README.md). It is the command-line entry point of `tune()` (see [🏋️ Training and hyperparameter tuning](#️-training-and-hyperparameter-tuning) for the model, the monitored score, the [search space](#️-hyperparameter-search-space--tunepy) and the pruner):

1. Loads `splits/splits.csv`.
2. Creates an Optuna study named after the RTF and the task (`<study>`: e.g. `STFT` or `STFT_binary`) and runs `N_TRIALS` trials. Each trial trains a model on folds 2–5 and validates it on **fold 1**; the test set (fold `-1`) is never used. The objective is the best EMA of the validation macro PR-AUC (binary task: PR-AUC of `Adventitious`).
3. With `-s`, saves the study and its Optuna figures.

The classification task (`-c`) selects the labels and the model:

| Task | Labels (`splits.csv` column) | Model | `<study>` |
|:-----|:-----------------------------|:------|:----------|
| `multiclass` (default) | `FILTERED_IDX`: `Normal`, `Wheeze`, `Rhonchi`, `Stridor` (`label`) | `CNNClassifier_MultiClass`, 4 logits | `<type>` |
| `binary` | `BINARY_IDX`: `Normal`, `Adventitious` (`category`) | `CNNClassifier_Binary`, 1 logit | `<type>_binary` |

| Argument | Description |
|:---------|:------------|
| `-t`, `--type` | RTF used as input of the model (required), from step 6 of the [dataset pipeline](../dataset/README.md#6️⃣-compute-timefrequency-representations--get_rtfpy). Available: `STFT` (reads `dataset/dataset/spectrogram/`), `STFT_no_denoise` (`spectrogram_no_denoise/`: without the transient removal) and `STFT_dB` (`spectrogram_dB/`: log amplitude) |
| `-c`, `--classification` | Classification task: `multiclass` (default) or `binary` |
| `-s`, `--save` | Save the Optuna study (SQLite) and its figures. Without it, only the TensorBoard logs are written |

| Constant | Value | Role |
|:---------|:------|:-----|
| `N_TRIALS` | `150` | Number of trials of the study (same default in `tune()`). The first 15 are random (`N_STARTUP_TRIALS` in `tune.py`, 10%) and the rest are guided by the TPE sampler |
| `DF_CONFIG` | `id` / `label` / `fold` | Columns of `splits.csv` with the image name, the label and the fold (the label column is replaced by the one of the task) |
| `TASKS` | `multiclass` / `binary` | Label dictionary, label column and suffix of the study name of each task |
| `N_TOP_PARAMS` | `5` | Number of hyperparameters in the `parallel_coordinate` and `slice` figures (the most important ones) |
| `IMPORTANCE_SEED` | `42` | Seed of the hyperparameter importances (fANOVA, based on random forests) |

**Requires:** `classification/splits/splits.csv` (step 1) and `dataset/dataset/spectrogram/{id}.tiff` ([dataset step 6](../dataset/README.md#6️⃣-compute-timefrequency-representations--get_rtfpy)).

**Generates:**
```
classification/results/<study>/
├── tensorboard/optuna/trial_<n>/   # always: curves + hyperparameters of each trial
└── optuna/                         # only with -s
    ├── <study>.db                  # Optuna study (SQLite)
    └── figures/
        └── {optimization_history, param_importances, intermediate_values,
             parallel_coordinate, slice}.{png, svg, html}
```

The parallel-coordinate and slice plots only show the 5 most important hyperparameters, with the same importances as `param_importances` (fixed seed, so they do not change between executions).

The `.png`/`.svg` exports use `kaleido`, which requires Google Chrome (to install it: `plotly_get_chrome`); the `.html` files are the interactive versions and do not need it. If a file cannot be saved, a `WARNING` is printed and the remaining ones are still saved.

The weights of the models are not saved: the final model is trained in [step 3](#3️⃣-train-the-classifier--train_classifierpy).

**Run:**
```bash
python classification/hyperparameter_tuning.py -t STFT                 # TensorBoard logs only
python classification/hyperparameter_tuning.py -t STFT -s              # + study and figures
python classification/hyperparameter_tuning.py -t STFT -c binary -s    # binary task (Normal vs. Adventitious)
```

> With `-s`, if `<study>.db` already exists the study is **resumed**: the new trials are added to the stored ones. To start from scratch, delete `results/<study>/optuna/` and `results/<study>/tensorboard/optuna/`. The two tasks use different studies, so a binary run never resumes a multiclass study.

### 🖼️ Save the figures of a stored study — `save_study_figures.py`

Generates only the figures of a study already saved with `-s`, without training any trial (e.g. if Chrome was not installed when the tuning finished). It also prints the number of trials, the best score and the best hyperparameters. The study is only read, not modified.

**Requires:** `classification/results/<study>/optuna/<study>.db`.

**Generates:** `classification/results/<study>/optuna/figures/` (existing figures are overwritten).

**Run** (same `-t` and `-c` as in the tuning):
```bash
python classification/save_study_figures.py -t STFT             # multiclass study
python classification/save_study_figures.py -t STFT -c binary   # binary study
```

---

## 3️⃣ Train the classifier — `train_classifier.py`

Trains the 2D-CNN with the best hyperparameters of step 2 and builds the final model:

1. Loads the hyperparameters of the best trial of the Optuna study.
2. Runs the 5-fold cross-validation with `train_cv()`: one model per fold. The models and the metrics are saved at the end of each fold.
3. Optimizes the [decision thresholds](#️-decision-thresholds--thresholdspy) of each model on its validation fold, prints them and overwrites the model with them. It also fits the [temperature](#-final-model--ensemblepy) of each model.
4. Saves the final model: the [ensemble](#-final-model--ensemblepy) of the 5 models.
5. Summarizes the metrics (mean ± std): with the 5 folds and **corrected**, without fold 1, since the hyperparameters were selected with it.
6. Saves the figures.

| Argument | Description |
|:---------|:------------|
| `-t`, `--type` | RTF used as input of the model (required), as in step 2 |
| `-c`, `--classification` | Classification task: `multiclass` (default) or `binary` |
| `--skip-cv` | Do not train: repeat points 3 to 6 with the models of the folds already saved |
| `--only-figures` | Only point 6, from the `.csv` files of `results/<model>/cv/` (e.g. if Chrome was not installed when the training finished). Neither the models nor the images are needed, and nothing else is modified. Not compatible with `--skip-cv` |

**Requires:** `classification/splits/splits.csv` (step 1), `classification/results/<model>/optuna/<model>.db` (step 2 with `-s`) and `dataset/dataset/spectrogram/{id}.tiff`.

**Generates** (`<model>` is the name of the study, e.g. `STFT_binary`):
```
classification/results/<model>/
├── tensorboard/cv/fold_<k>/        # curves of each fold
├── cv/
│   ├── cv_history.csv              # metrics of each epoch of each fold
│   ├── cv_results.csv              # final metrics of each fold (default thresholds)
│   ├── cv_predictions.csv          # validation probabilities and predictions of each fragment
│   ├── cv_thresholds.csv           # optimized thresholds, temperature, and metrics before and after
│   ├── cv_summary.csv              # mean and std of the metrics: 5 folds and corrected (without fold 1)
│   └── figures/
│       └── {learning_curves, pr_curves, thresholds,
│            confusion_matrices, metrics}.{png, svg, html}
└── models/cv/<model>_fold_<k>.pt   # model of each fold, with its optimized thresholds

classification/models/
└── <model>_ensemble.pt             # final model
```

**Run:**
```bash
python classification/train_classifier.py -t STFT                       # multiclass
python classification/train_classifier.py -t STFT -c binary             # binary task
python classification/train_classifier.py -t STFT -c binary --skip-cv   # thresholds, ensemble and figures only
python classification/train_classifier.py -t STFT -c binary --only-figures   # figures only
```

**Load a saved model** (from a script in `classification/`; same function for the folds and the ensemble):
```python
from src.utils.checkpoint import load_model

model, checkpoint = load_model("classification/models/STFT_binary_ensemble.pt")
predictions = model.predict(images)  # with the thresholds stored in the model
```

> - Existing results of the same model are **overwritten** (except the TensorBoard logs, which are added to the old ones).
> - The metrics with the optimized thresholds are **optimistic**: the thresholds are fitted to the same fold where they are evaluated. Those of fold 1 are also optimistic because the hyperparameters were selected on it: see the corrected means.
> - The test set (fold `-1`) is not used, so the ensemble is not evaluated in this step (each train/val fragment was used to train 4 of its 5 models): see [step 4](#4️⃣-evaluate-the-final-model--evaluate_classifierpy).

---

## 4️⃣ Evaluate the final model — `evaluate_classifier.py`

Evaluates the [ensemble](#-final-model--ensemblepy) on the test set (fold `-1`), whose scores already include the decision thresholds of the models (threshold of the ensemble: 0.5 in the binary task). The 95 % confidence intervals are computed by bootstrap of the **patients** (2000 resamples), since the fragments of the same patient are not independent.

| Argument | Description |
|:---------|:------------|
| `-t`, `--type` | RTF used as input of the model (required), as in step 3 |
| `-c`, `--classification` | Classification task: `multiclass` (default) or `binary` |
| `--only-figures` | Only save the figures, from the `.csv` files of `results/<model>/test/`. Neither the model nor the images are needed |

**Requires:** `classification/splits/splits.csv` (step 1), `classification/models/<model>_ensemble.pt` (step 3) and `dataset/dataset/spectrogram/{id}.tiff`.

**Generates:**
```
classification/results/<model>/test/
├── test_metrics.csv         # PR-AUC, precision, recall, F1, balanced accuracy and MCC, with their CI
├── test_class_metrics.csv   # threshold, precision, recall, F1, PR-AUC and support of each class
├── test_predictions.csv     # scores (between 0 and 1) and prediction of each fragment
└── figures/
    └── {pr_curves, confusion_matrix, metrics}.{png, svg, html}
```

**Run:**
```bash
python classification/evaluate_classifier.py -t STFT                            # multiclass
python classification/evaluate_classifier.py -t STFT -c binary                  # binary task
python classification/evaluate_classifier.py -t STFT -c binary --only-figures   # figures only
```

> - The test set must **not** be used to choose anything (hyperparameters, thresholds, etc.). Otherwise, its metrics are optimistic.
> - Existing results of the same model are **overwritten**.

---

## 5️⃣ Compare two models — `compare_models.py`

Paired statistical comparison of two models of the binary task (e.g. `STFT_binary` and `STFT_no_denoise_binary`: the same pipeline with and without the transient removal; or `STFT_binary` and `STFT_dB_binary`: linear and log amplitude). Both are trained and evaluated with the same splits and seeds, so they predict the same fragments. **Δ = metric of model B − metric of model A**. The fragments of the same patient are not independent, so the resamples and the permutations are of **patients**. Only the stored predictions are read: neither the models nor the images are needed.

| Level | Data | Tests |
|:------|:-----|:------|
| Cross-validation, fold level | Metrics of each fold: 5 folds and corrected (without fold 1) | Paired t-test, corrected resampled t-test (Nadeau & Bengio), exact Wilcoxon signed-rank test (with 5 folds, p ≥ 0.0625) and Bayesian correlated t-test (ROPE ±0.01) |
| Cross-validation, fragment level | Validation predictions of every fold (metric = mean of the folds) | Paired bootstrap of the patients within each fold (95 % CI of Δ and of each model), permutation test (predictions of the two models swapped in a random half of the patients; Holm correction) and McNemar test (exact and clustered by patient) |
| Test | Predictions of the ensembles | Same as the fragment level, and DeLong test of the ROC-AUC |

Metrics: PR-AUC (primary), ROC-AUC, and precision, recall, F1, balanced accuracy, MCC and recall of each type of adventitious sound, with the default and the optimized thresholds of each fold (cross-validation) or with the thresholds of the ensemble (test). 2000 bootstrap resamples and 2000 permutations (seed 42).

| Argument | Description |
|:---------|:------------|
| `-t`, `--types` | RTFs of models A (reference) and B (required), e.g. `STFT STFT_no_denoise` |
| `--only-figures` | Only save the figures, from the `.csv` files of `results/comparison/<model_a>_vs_<model_b>/` |

**Requires:** `classification/splits/splits.csv` (step 1), and `results/<model>/cv/cv_predictions.csv` (step 3) and `results/<model>/test/test_predictions.csv` (step 4) of both models.

**Generates:**
```
classification/results/comparison/<model_a>_vs_<model_b>/
├── cv_folds.csv               # metrics of each fold and model, and Δ
├── cv_tests.csv               # fold-level tests
├── validation_tests.csv       # fragment level (cross-validation): metrics, Δ, CIs and p-values
├── validation_bootstrap.csv   # bootstrap resamples of Δ
├── validation_mcnemar.csv     # McNemar tests
├── test_tests.csv             # same as validation_*, on the test set (+ DeLong)
├── test_bootstrap.csv
├── test_mcnemar.csv
└── figures/
    └── {fold_metrics, posteriors, significance, differences, bootstrap, pr_curves}.{png, svg, html}
```

**Run:**
```bash
python classification/compare_models.py -t STFT STFT_no_denoise                  # full comparison (< 1 min)
python classification/compare_models.py -t STFT STFT_no_denoise --only-figures   # figures only
```

> - Only the binary task is supported.
> - The optimized thresholds of the cross-validation are fitted to the same fold: their metrics are optimistic for both models.
> - Existing results of the same comparison are **overwritten**.

---

## 🏋️ Training and hyperparameter tuning

The `src/` package implements the model, data pipeline, and training/tuning logic shared by every stage of the ablation study below — only the input representation, backbone, fusion strategy, or classifier head changes between stages; the training loop, metrics, and tuning procedure stay the same.

| Module | File | Role |
|:-------|:-----|:-----|
| `data` | `class_to_idx.py` | Label ↔ index dictionaries: `MULTICLASS_IDX` (7 classes), `FILTERED_IDX` (4 classes), and `BINARY_IDX` (`Normal` / `Adventitious`, for the hierarchical setup) |
| `data` | `dataset.py` | `ImageDataset` — reads a fragment's `.tiff` RTF and its encoded label. `CachedImageDataset` — loads every image into memory once with the deterministic transforms already applied; only the augmentations run per item |
| `data` | `dataloaders.py` | Builds train/val `DataLoader`'s for a given CV fold, plus a train-evaluation `DataLoader` (training set without augmentation, used for the per-epoch training metrics); normalization is now done **per image** inside `transforms.py` rather than from a precomputed training-fold mean/std. The [class imbalance](../dataset/README.md#-results-1) is handled in the loss through inverse-frequency class weights (unnormalized; `FocalLoss` divides by the sum of the weights in each batch) rather than by oversampling (`WeightedRandomSampler` is kept commented out). `cache=True` (default) uses `CachedImageDataset` |
| `data` | `transforms.py` | Deterministic transforms (`ToTensor` + `Resize` + per-image `Normalize`) and SpecAugment-style augmentation for the training set only: random **circular** temporal shift, time/frequency masking, Gaussian noise |
| `models` | `cnn2d.py` | `CNNClassifier_MultiClass` / `CNNClassifier_Binary` — configurable 2D-CNN baseline (stacked `Conv→BatchNorm→LeakyReLU→Dropout` blocks, global-average-pooled embedding, MLP head), with one logit per class or a single logit; serves as the "Baseline" architecture in [stage 4](#️-modify-the-cnn-stage-4) |
| `models` | `ensemble.py` | `CNNEnsemble` — [final model](#-final-model--ensemblepy): ensemble of the models of the CV folds |
| `training` | `train.py` | Shared train/eval loop — `fit()` (single fold) and `train_cv()` (5-fold CV); see below |
| `training` | `callbacks/early_stopping.py` | Early stopping on the [monitored score](#-monitored-score--ema-of-validation-macro-pr-auc) |
| `training` | `callbacks/ema.py` | `EMA` — exponential moving average used to smooth the monitored metric across epochs |
| `training` | `callbacks/lwu_ca.py` | Linear warmup + cosine annealing LR schedule (alternative scheduler, not used by default — see [scheduler section](#-learning-rate-scheduler--build_schedulerpy)) |
| `training` | `losses.py` | `FocalLoss` (multiclass) and `BinaryFocalLoss` (single logit), for the class-imbalanced label distribution. Both weight each sample by its class weight and divide by the sum of the weights; `BinaryFocalLoss` gives the same value as `FocalLoss` on the 2-class logits `(0, z)` |
| `training` | `thresholds.py` | Optimization of the [decision thresholds](#️-decision-thresholds--thresholdspy), and the metrics that depend on them |
| `training` | `calibration.py` | `fit_temperature()`: [temperature scaling](#-final-model--ensemblepy) of the models of the ensemble |
| `training` | `summary.py` | `summarize_folds()`: mean and std of the metrics, with all the folds and corrected (without `TUNING_FOLD = 1`) |
| `tuning` | `tune.py` | Optuna hyperparameter search (`tune()`); see below |
| `explainability` | `attribution.py` | Explainability of the binary classifiers and ensembles, from the score $s$ (distance to the decision threshold in the logit domain): `grad_cam()` (activation of the last convolution of a convolutional block, before its MaxPool; in an ensemble, sum of the maps of its models), `occlusion()` (drop of $s$ when a band of frequencies or of times is replaced by 0, the value of `FreqMask` / `TimeMask`) and `cam_profiles()` |
| `explainability` | `data.py` | `image_axes()` (time and frequency of the pixels; the STFT constants must match `dataset/src/calculate_rtf.py`), `get_model()`, `load_images()` and `apply_by_model()` (each fragment explained with the model not trained with it: ensemble for the test set, model of its fold for the validation) |
| `utils` | `build_loss.py` / `build_optimizer.py` / `build_scheduler.py` | Factories building the loss (CE / focal; binary versions with `binary=True`), optimizer (Adam / AdamW / SGD), and LR scheduler (`ReduceLROnPlateau` by default, or `lwu_ca`) from a plain hyperparameter dict |
| `utils` | `checkpoint.py` | `save_model()` / `load_model()`: each `.pt` contains the architecture (`config`), the labels (`class_to_idx`), the weights and the thresholds, so the model is rebuilt from the file alone |
| `utils` | `cv_figures.py` | Figures of `train_classifier.py` |
| `utils` | `test_figures.py` | Figures of `evaluate_classifier.py` |
| `utils` | `comparison_figures.py` | Figures of `compare_models.py` |
| `utils` | `explainability_figures.py` | Figures of `explainability.ipynb` |
| `utils` | `paths.py` | Paths of the results of each model (`classification/results/<model>/…`), shared by all the scripts |
| `utils` | `seed.py` | Fixes all random seeds for reproducibility |

The three entry points that tie these modules together:

| Function | Scope | What it does | Output |
|:---------|:------|:--------------|:-------|
| `fit()` | 1 CV fold | Trains one model with a `ReduceLROnPlateau` LR schedule and early stopping, both driven by the [monitored score](#-monitored-score--ema-of-validation-macro-pr-auc) (EMA of validation macro PR-AUC; early-stopping patience 15); logs loss, balanced accuracy, macro/weighted F1, MCC, macro PR-AUC and per-class F1/support every epoch, to the console and to [TensorBoard](#-tensorboard-logs) (through the `SummaryWriter` passed by the caller) | `(history, final_metrics)` |
| `train_cv()` | 5 CV folds | Repeats `fit()` over every fold defined in `splits.csv` | `(results_df, history_df)` (+ with `save=True`, saved at the end of each fold: models in `classification/results/<model_name>/models/cv/`, and `cv_results.csv` / `cv_history.csv` in `classification/results/<model_name>/cv/`). Run from the command line with [`train_classifier.py`](#3️⃣-train-the-classifier--train_classifierpy) |
| `tune()` | 1 fold (default) | Wraps `fit()` in an [Optuna](https://optuna.org/) study (`objective()`) that searches model hyperparameters (depth, initial and maximum filters, embedding/hidden size, dropout, LeakyReLU slope) and training hyperparameters (batch size, initial LR, weight decay, focal gamma; optimizer fixed to AdamW and loss to focal loss), using a TPE sampler (seed 42, first 15 trials random) and a Hyperband pruner (`min_resource=20`, `max_resource=30`, `reduction_factor=2`: a single bracket, which keeps approximately the best half of the trials at epochs 20, 40, 80 and 160, so no trial is pruned before epoch 20; `max_resource` only sets the number of brackets, not the maximum number of epochs), maximizing the best [monitored score](#-monitored-score--ema-of-validation-macro-pr-auc) reached during training (also reported to the pruner every epoch) | `Study` (+ SQLite storage under `classification/results/<study_name>/optuna/` when `save=True`). Run from the command line with [`hyperparameter_tuning.py`](#2️⃣-tune-the-hyperparameters--hyperparameter_tuningpy) |

### 🧱 CNN architecture — `cnn2d.py`

`CNNClassifier_MultiClass` and `CNNClassifier_Binary` share the same plain encoder → embedding → classifier stack (`CNNClassifierBase`), and only differ in the output layer. `depth` controls how many `ConvBlock`s are chained, and the filter count doubles at every block starting from `base_filters`, up to `max_filters` (1024 by default). Each block halves the input, so a 224 × 224 image allows at most 7 blocks (224 → 112 → 56 → 28 → 14 → 7 → 3 → 1):

```
Input  (in_channels × 224 × 224)
   │
   ▼
┌───────────────────────────────────────┐
│ ConvBlock × depth                     │   filters: base_filters, ×2, ×4, … (per block, up to max_filters)
│   Conv2D 3×3 → BatchNorm → LeakyReLU  │
│   → Dropout2d                         │   (repeated twice per block)
│   Conv2D 3×3 → BatchNorm → LeakyReLU  │
│   → Dropout2d                         │
│   → MaxPool2d(2)                      │
└───────────────────────────────────────┘
   │
   ▼
AdaptiveAvgPool2d(1) → Flatten
   │
   ▼
Linear → BatchNorm1d                       (embedding_dim)      ← feature embedding
   │
   ▼
LeakyReLU → Linear → BatchNorm1d → LeakyReLU → Dropout (hidden_dim)
   │
   ▼
Linear → logits                            (multiclass: num_classes, 7 by default, 4 with FILTERED_IDX;
                                            binary: a single logit, BINARY_IDX)
```

`forward_features()` exposes the embedding on its own (before the classifier head), which the later ablation stages (fusion, attention, alternative classifier heads) build on top of.

`build()` returns the binary classifier when `num_classes` is 1 or 2 (`is_binary()`, the same rule used by the loss and the metrics), and the multiclass one otherwise:

| | `CNNClassifier_MultiClass` | `CNNClassifier_Binary` |
|:--|:--|:--|
| `forward()` | Logits, `(batch, num_classes)` | Logit of the positive class (`Adventitious`), `(batch,)` |
| `predict_proba()` | Softmax, `(batch, num_classes)` | Sigmoid, `(batch,)` |
| `predict()` | `argmax` of `p / thresholds` (by default, `argmax` of `p`) | `p ≥ threshold` (by default, the one stored in the model: 0.5 if it has not been optimized) |
| Loss (`build_loss.py`) | `FocalLoss` / `CrossEntropyLoss` | `BinaryFocalLoss` (`ce` ≡ `gamma = 0`) |

`predict_proba()` and `predict()` run without gradients and do not change the mode of the model: call `model.eval()` first.

### 📈 Monitored score — EMA of validation macro PR-AUC

The learning-rate scheduler, early stopping, Optuna pruning and the Optuna objective all use **the same score**: an exponential moving average (`callbacks/ema.py`) of the validation **macro PR-AUC**, updated once per epoch:

```
m_0     = 0
m_t     = α · PR-AUC_t + (1 − α) · m_{t−1}
score_t = m_t / (1 − (1 − α)^t)                       (α = EMA_ALPHA = 0.25)
```

The division by `1 − (1 − α)^t` is a **bias correction**: it renormalizes the weights of the epochs seen so far to sum to 1, so `score_1 = PR-AUC_1`, as with the plain EMA initialized with the first value (`score_t = α · PR-AUC_t + (1 − α) · score_{t−1}`, still available with `EMA(..., bias_correction=False)`). Unlike the plain EMA, it does not keep the first epoch, usually the worst, with an excess weight `(1 − α)^{t−1}`: in the first epochs it follows the rising metric with less lag (effective smoothing factor `α / (1 − (1 − α)^t)`: 1, 0.57, 0.43, … → 0.25). Both converge after ~10 epochs (`0.75^10 ≈ 0.06`).

| Constant (`train.py`) | Value | Role |
|:----------------------|:------|:-----|
| `MONITOR_METRIC` | `"pr_auc"` | Key of the `evaluate()` metric being smoothed (macro average precision, one-vs-rest; binary: average precision of `Adventitious`) |
| `EMA_ALPHA` | `0.25` | Smoothing factor (lower = smoother, but lags more); the only definition, shared by both tasks |
| `MIN_DELTA` | `1e-3` | Minimum absolute improvement of the score, shared by `ReduceLROnPlateau` (`threshold`) and `EarlyStopping` (`min_delta`) |

Why this score:

- **Macro PR-AUC** weights the four classes equally (so the rare `Stridor`/`Rhonchi` count as much as `Normal`), focuses on the positive class of each one-vs-rest problem (so it is not inflated by the ~90% `Normal` majority, unlike ROC-AUC or MCC), and is **threshold-free**: it is computed from probabilities rather than from `argmax` predictions, so it changes smoothly instead of jumping whenever a single minority fragment flips class. Decision thresholds can be tuned afterwards, independently of model selection.
- **The EMA** damps the remaining epoch-to-epoch noise, which is large because each validation fold contains only 1–2 `Stridor` patients. Without smoothing, early stopping and Optuna would pick lucky spikes (an optimistically biased score), and the scheduler/pruner would react to noise. The price is a lag of about `(1 − α) / α = 3` epochs behind the raw metric: the scheduler reacts later to a plateau, and the best model state (the epoch of the highest smoothed score) can come a few epochs after the peak of the raw metric. Keeping the state of the raw peak instead would bring back the optimistic bias the EMA avoids.

**Binary classifier.** `evaluate()` expands the sigmoid output `p` to the class probabilities `(1 − p, p)` and predicts `Adventitious` when `p ≥ 0.5`. The F1, balanced-accuracy, MCC and per-class metrics are computed over both classes, `Normal` and `Adventitious`, as in the multiclass case. The PR-AUC that is monitored (`pr_auc`), however, is the one of **`Adventitious` only**, not the macro average. With ~90% `Normal` fragments, the PR-AUC of `Normal` stays close to 1 for any reasonable model, so averaging it in would only dilute the differences in the minority class. The PR-AUC of `Normal` is still logged as a per-class metric.

The best model state kept by early stopping is the one with the highest smoothed score, and `fit()` returns that value as `final_metrics["best_score_ema"]` (the Optuna objective). The raw per-epoch metrics (including `val_pr_auc` and `val_f1_macro`) are still logged, together with `val_score_ema`, in the training history.

### 📉 Learning rate scheduler — `build_scheduler.py`

`build_scheduler(scheduler_name, optimizer, **kwargs)` is a factory over two interchangeable LR schedules, dispatched by `scheduler_name`:

| `scheduler_name` | Implementation | Used by default? |
|:------------------|:----------------|:------------------|
| `"rlrop"` | `torch.optim.lr_scheduler.ReduceLROnPlateau` | ✅ yes — this is what `fit()` currently builds |
| `"lwu_ca"` | `callbacks/lwu_ca.py` — linear warmup + cosine annealing (`SequentialLR`) | 🟡 available, not wired into `fit()` |

**`fit()` uses `ReduceLROnPlateau`** (`"rlrop"`): the LR is held constant while the [monitored score](#-monitored-score--ema-of-validation-macro-pr-auc) keeps improving, and is cut whenever it plateaus, rather than following a fixed schedule.

| Parameter | Value | Behavior |
|:----------|:------|:---------|
| `mode` | `"max"` | Watches the monitored score (EMA of validation macro PR-AUC), higher is better |
| `factor` | `0.25` | LR is multiplied by this factor on each plateau |
| `patience` | `5` epochs | Epochs without improvement before cutting the LR |
| `threshold` | `1e-3` (`MIN_DELTA`, `threshold_mode="abs"`) | Minimum absolute increase of the monitored score to count as an improvement (same value as the early-stopping `min_delta`) |
| `cooldown` | `2` epochs | Epochs to wait after a cut before resuming plateau-tracking |

`scheduler.step(val_score_ema)` is called once per epoch, right after computing validation metrics.

> `"lwu_ca"` (the previous default) is kept in `callbacks/lwu_ca.py` as a selectable alternative: three phases driven by `lr_max`, `lr_min_ratio` (`lr_min = lr_min_ratio · lr_max`) and `warmup_epochs`:
> - `LinearLR` warmup (`lr_min` → `lr_max`) up to `warmup_epochs`,
> - `CosineAnnealingLR` decay (`lr_max` → `lr_min`) up to `num_epochs`,
> - then `ConstantLR` at `lr_min` for any remaining epochs.
>
> It is no longer used by `fit()`, so [`tune()`](#️-hyperparameter-search-space--tunepy) no longer samples `lr_min_ratio`/`num_epochs` either — using `"lwu_ca"` again would require reintroducing them to the search space.

### 🎛️ Hyperparameter search space — `tune.py`

`objective()` samples the following hyperparameters for every Optuna trial and returns the best **EMA of validation macro PR-AUC** reached during training (the value the study maximizes; see [monitored score](#-monitored-score--ema-of-validation-macro-pr-auc)):

The powers of 2 (`base_filters`, `max_filters`, `embedding_dim`, `hidden_dim` and `batch_size`) are sampled through their exponent (`2 ** trial.suggest_int("log2_<name>", …)`), so that the sampler takes their order into account. Therefore, `study.best_params` shows the exponents (`log2_<name>`). The figures of `hyperparameter_tuning.py` and `training.ipynb` show the actual values: `with_actual_values()` makes an in-memory copy of the study with the exponents converted to powers of 2. The actual values of the best trial, in the format expected by `train_cv()`, are in `study.best_trial.user_attrs["params"]`.

**Model hyperparameters**

| Hyperparameter | Search space | Notes |
|:----------------|:--------------|:------|
| `depth` | `[2, 7]` (int) | Number of `ConvBlock`s (7 is the maximum for a 224 × 224 input) |
| `base_filters` | `{8, 16, 32, 64}` | Filters in the first `ConvBlock`; doubles every block, up to `max_filters` |
| `max_filters` | `{256, 512, 1024}` | Maximum number of filters of a `ConvBlock`; no effect if `base_filters · 2^(depth − 1)` does not exceed it |
| `alpha_leaky_relu` | `[0.001, 0.3]` (log) | LeakyReLU negative slope |
| `embedding_dim` | `{32, 64, 128, 256, 512, 1024}` | Size of the pooled feature embedding |
| `hidden_dim` | `{32, 64, 128, 256, 512, 1024}` | Size of the classifier's hidden layer |
| `dropout_cnn` | `[0.0, 0.1]` | `Dropout2d` inside the `ConvBlock`s |
| `dropout_fc` | `[0.0, 0.4]` | Dropout inside the classifier head |

**Training hyperparameters**

| Hyperparameter | Search space | Notes |
|:----------------|:--------------|:------|
| `batch_size` | `{16, 32, 64, 128}` | Batch size of the training and evaluation dataloaders |
| `lr_max` | `[5e-5, 1e-3]` (log) | Initial learning rate passed to the optimizer |
| `weight_decay` | `[5e-5, 5e-2]` (log) | Decoupled weight decay (AdamW) |
| `optimizer_name` | `adamw` (fixed) | Not tuned; `build_optimizer.py` still supports `adam` / `sgd` |
| `loss_name` | `fl` (fixed) | Not tuned; always `FocalLoss` (`BinaryFocalLoss` for the binary task; `build_loss.py` still supports `ce`) |
| `gamma_focal` | `[0.0, 4.0]` | Always sampled, since the loss is fixed to focal (`gamma = 0` ≡ weighted cross-entropy) |

### 🎚️ Decision thresholds — `thresholds.py`

`optimize_thresholds()` selects the thresholds that maximize the F1 of a set of predictions. They are stored in the model (`thresholds` buffer, saved in its `state_dict`) and used by `predict()`:

| | Multiclass | Binary |
|:--|:--|:--|
| Decision rule | Class with the highest `p_c / t_c`, with `Σ t_c = 1` | `Adventitious` if `p ≥ t` |
| Default thresholds | `1 / C` (equivalent to `argmax`) | `0.5` |
| Objective | Macro F1 | F1 of `Adventitious` |
| Search | Coordinate ascent: the best threshold of one class with the rest fixed, until there is no improvement (local optimum, never worse than the default) | All the possible thresholds |

The training metrics (`evaluate()`) always use the default thresholds. The monitored score (PR-AUC) does not depend on them.

### 🤝 Final model — `ensemble.py`

`CNNEnsemble` combines the models of the 5 folds. The score of each model is its **distance to its own decision threshold in the logit domain**, divided by its temperature, and the score of the ensemble is the mean of the 5:

| | Multiclass | Binary |
|:--|:--|:--|
| Score of model `k` | `s_kc = (log p_kc − log t_kc) / T_k` | `s_k = (logit p_k − logit t_k) / T_k` |
| Decision rule | Class with the highest `mean_k(s_kc)` | `Adventitious` if `mean_k(s_k) ≥ 0` |

- **Thresholds**: each model is compared with its own threshold, so the ones of the ensemble are the default ones. `predict_proba()` returns the sigmoid (or softmax) of the scores: in the binary task, the threshold is always 0.5. They are not calibrated probabilities.
- **Temperature** `T_k` (temperature scaling, `calibration.py`): the overfitted models are overconfident, with larger logits, and would dominate the mean. `fit_temperature()` minimizes the cross-entropy of `softmax(z / T + b)` on the validation fold of each model. The bias `b` absorbs the shift caused by the class weights of the loss, and is discarded because it cancels out in the distance to the threshold. The temperature does not change the predictions of each individual model.

> The `.pt` files of ensembles saved before v3.1.7 (mean of the probabilities and of the thresholds) cannot be loaded. To convert them, run `train_classifier.py --skip-cv`.

It has the same interface as the individual models (`forward()`, `predict_proba()` and `predict()`).

### 📊 TensorBoard logs

Every training run is **always** logged to [TensorBoard](https://www.tensorflow.org/tensorboard) (independently of the `save` flag), one run (sub-folder) per Optuna trial or CV fold:

| Caller | Run folder |
|:-------|:-----------|
| `tune()` → `objective()` | `classification/results/<study_name>/tensorboard/optuna/trial_<number>/` |
| `train_cv()` | `classification/results/<model_name>/tensorboard/cv/fold_<k>/` |

The `SummaryWriter` is created (and closed) by the caller and passed to `fit()`, which writes the following scalars every epoch through `log_epoch()` (step = epoch):

| Tag | Content |
|:----|:--------|
| `loss/{train, val}` | Focal loss |
| `balanced_accuracy/…`, `f1_macro/…`, `f1_weighted/…`, `mcc/…` | Global metrics, `train` and `val` |
| `pr_auc/{train, val, val_ema}` | Macro PR-AUC (binary: PR-AUC of `Adventitious`); `val_ema` is the [monitored score](#-monitored-score--ema-of-validation-macro-pr-auc) seen by the scheduler, early stopping and pruner |
| `f1_per_class_{train, val}/<class>` | Per-class F1 |
| `pr_auc_per_class_{train, val}/<class>` | Per-class PR-AUC (one-vs-rest average precision) |
| `lr` | Learning rate |

At the end of each Optuna trial, `objective()` also writes its hyperparameters, its final state (`complete` / `pruned`) and its best smoothed score (`hparam/best_score_ema`) with `add_hparams`, in the same run as its curves. Pruned trials are included too: `fit()` stores the best smoothed score reached before pruning as the trial's user attribute `best_score_ema`.

**Open the dashboard** (from the project root, with the virtual environment activated):

```bash
tensorboard --logdir classification/results                                 # all the models
tensorboard --logdir classification/results/STFT_binary/tensorboard/optuna  # only the tuning of a model
```

and browse to http://localhost:6006. It refreshes while training runs. Useful tabs:

- **SCALARS** — curves of every run overlaid; filter runs with a regex (e.g. `trial_(3|17)`) and set the *Smoothing* slider to 0 to see `pr_auc/val_ema` exactly as computed (the slider is only a display smoothing).
- **HPARAMS** — one row per trial (table, parallel coordinates and scatter views) to relate hyperparameters to `best_score_ema`. The score is also written as the hparam column `best_score_ema`, because on Windows TensorBoard leaves the metric column empty. All hyperparameters are logged, but TensorBoard only shows the first 5 by default: tick the rest in the *Hyperparameters* list of the left panel.

> Paths are relative to the working directory: the scripts must be run from the project root, so that the logs end up under `classification/results/<study_name>/tensorboard/`. Re-using a `<study_name>`/`<model_name>` after deleting its study or results mixes old and new event files in the same run — delete the matching TensorBoard folder too (or use a new name).

---

## 🧪 Ablation study — Selection of model architecture

Once the data splits exist, the remaining seven steps form a single ablation study that walks through every design decision the model depends on — from input representation all the way to the formulation of the classification problem. Each stage takes the winning configuration of the previous one and sweeps a small set of alternatives, picking the best before moving on.

### 🎨 Select 2D representations (stage 1)

Evaluates which combination of **2D time–frequency representations** carries the most discriminative information for the seven respiratory-sound classes. Each option is trained on the same backbone and the same splits; only the input differs.

**Options:**

1. **STFT** (spectrogram)
2. **CWT** (scalogram)
3. **WSST** (synchrosqueezed scalogram)
4. **STFT + CWT**
5. **STFT + WSST**
6. **CWT + WSST**
7. **STFT + CWT + WSST**

The winning configuration is carried into stage 3.

> All three RTFs are produced by the [📊 Dataset pipeline](../dataset/README.md) (`STFT` is already implemented; `SCALOGRAM` and `WSST` are still planned there).

### 🎵 Select 1D representation (stage 2)

Evaluates which **1D signal representation** — applied directly to the time-domain waveform — works best as an alternative or complement to the 2D representations from stage 1.

**Options:**

1. **Raw signal** — 1D CNN
2. **IMF** (Intrinsic Mode Functions, EMD/EMD-like decomposition) — 1D CNN with one input channel per IMF
3. **IMF reconstruction** — 1D CNN with a single reconstructed channel
4. **IMF with late fusion** — 1D CNN on each IMF, fused at the decision stage
5. **RNN** (e.g. GRU) over the raw signal

The winning configuration is carried into stage 3.

### 🔗 Select input fusion (stage 3)

Determines whether the model benefits from combining the best 2D and 1D representations, or whether either modality alone is sufficient.

**Options:**

1. **2D only** — best configuration from stage 1
2. **1D only** — best configuration from stage 2
3. **2D + 1D** — both modalities fused at the input or feature level

The winning configuration is carried into stage 4.

### 🏗️ Modify the CNN (stage 4)

Replaces the baseline CNN backbone with more expressive architectures and measures how much each architectural change helps on the winning input from stage 3.

**Options:**

1. **Baseline** — the unmodified CNN used in stages 1–3
2. **Residual** — ResNet-style skip connections
3. **Dense** — DenseNet-style dense connectivity
4. **SE / CBAM** — channel- or spatial-attention modules (Attention Convolutional Neural Network)
5. **ViT** (pretrained) — Vision Transformer for each channel / input

The winning architecture is carried into stage 5.

### 🧩 Late fusion with attention (stage 5)

Tests whether adding an **attention-based late fusion** on top of the winning backbone from stage 4 improves over a plain aggregation of per-fragment / per-modality predictions.

**Options:**

1. **No attention** — the unmodified model from stage 4
2. **With attention** — learned attention weights over the fused representations

The winning strategy is carried into stage 6.

### 🧠 Classifier choice (stage 6)

Swaps the **classifier head** on top of the winning backbone + fusion from stages 4–5, to determine whether a richer head helps or whether a simple linear model suffices given a strong backbone.

**Options:**

1. **Multilayer perceptron (MLP)** — the default head used in stages 1–5
2. **Logistic Regression (LR)**
3. **Support Vector Machine (SVM)**
4. **LightGBM (LGB)** — gradient-boosted decision trees on the learned features

The winning classifier is carried into stage 7.

### 🪜 Classification type (stage 7)

Finally, compares two formulations of the classification problem itself.

**Options:**

1. **Multiclass** — direct prediction over the seven labels (`Normal`, `Rhonchi`, `Wheeze`, `Stridor`, `Coarse Crackle`, `Fine Crackle`, `Wheeze+Crackle`)
2. **Hierarchical** — first `Normal` vs. `Adventitious`, then the adventitious subtype within the predicted branch

The hierarchical formulation leverages the binary `category` field already present in `fragments_metadata.csv`.

---

## 📁 Final folder layout

After running the five steps, the relevant outputs are (compare with [📂 Repository layout](#-repository-layout) to see what ships with the repo vs. what the pipeline produces):

```
classification/
├── splits/                 ← step 1 (get_splits.py / data_splits.ipynb)
│   └── splits.csv                 # id, name (patient), label, category, fold ∈ {-1, 1…5}
├── models/                 ← step 3 (train_classifier.py)
│   └── <model>_ensemble.pt        # final model
└── results/
    ├── <model>/            # e.g. STFT, STFT_binary
    │   ├── optuna/                    ← step 2 (hyperparameter_tuning.py -s)
    │   │   ├── <model>.db             # Optuna study
    │   │   └── figures/               # Optuna figures (.png, .svg, .html)
    │   ├── cv/                        ← step 3 (train_classifier.py)
    │   │   ├── cv_history.csv         # per-fold, per-epoch metrics
    │   │   ├── cv_results.csv         # per-fold final validation metrics
    │   │   ├── cv_predictions.csv     # validation probabilities and predictions of each fragment
    │   │   ├── cv_thresholds.csv      # optimized thresholds, temperature, and metrics before and after
    │   │   ├── cv_summary.csv         # mean and std of the metrics: 5 folds and corrected (without fold 1)
    │   │   └── figures/               # cross-validation figures (.png, .svg, .html)
    │   ├── models/                    ← step 3 (train_classifier.py)
    │   │   └── cv/
    │   │       └── <model>_fold_{1..5}.pt   # model of each fold
    │   ├── test/                      ← step 4 (evaluate_classifier.py)
    │   │   ├── test_metrics.csv       # metrics and their confidence intervals
    │   │   ├── test_class_metrics.csv # metrics of each class
    │   │   ├── test_predictions.csv   # scores and prediction of each fragment
    │   │   └── figures/               # test figures (.png, .svg, .html)
    │   └── tensorboard/               # TensorBoard event files (always written)
    │       ├── optuna/
    │       │   └── trial_<n>/         ← step 2: one run per trial, curves + hyperparameters
    │       └── cv/
    │           └── fold_<k>/          ← step 3: one run per CV fold
    └── comparison/
        └── <model_a>_vs_<model_b>/    ← step 5 (compare_models.py), e.g. STFT_binary_vs_STFT_no_denoise_binary
            ├── cv_*.csv               # fold-level metrics and tests
            ├── validation_*.csv       # fragment-level tests of the cross-validation
            ├── test_*.csv             # tests of the test set
            └── figures/               # comparison figures (.png, .svg, .html)
```

`splits.csv` is fold `-1` for the held-out test set and `1`–`5` for the train/val cross-validation folds (see [step 1](#1️⃣-build-patient-level-data-splits--get_splitspy)). All the results of a model are in its own folder, `results/<model>/`, named after its Optuna study: the RTF type (e.g. `STFT`), with a `_binary` suffix for the binary task (e.g. `STFT_binary`). The paths are defined in `src/utils/paths.py`. Only the final models (`models/`), and the Optuna studies (`.db`), the `.csv` files of `cv/` and `test/`, and the figures of `results/<model>/` are versioned; the rest (including `results/comparison/`) is not.

---

## 📓 Notebooks

### [data_splits.ipynb](data_splits.ipynb) — Interactive data splitting

Interactive counterpart to [`get_splits.py`](#1️⃣-build-patient-level-data-splits--get_splitspy): builds the same patient-level, stratified train/val/test partition, with the added ability to inspect split statistics and patient-distribution histograms before saving `splits/splits.csv`.

### [training.ipynb](training.ipynb) — Results of the pipeline

Tables and figures of the results of one model, chosen with `RTF` and `TASK` (e.g. `STFT_binary`): data splits, hyperparameter tuning, cross-validation, evaluation on the test set, and error analysis by type of sound and by patient. It only reads the files of `results/<model>/` (it does not train or save anything) and uses the same figure functions as the scripts. Requires the results of steps 1 to 4.

### [model_comparison.ipynb](model_comparison.ipynb) — Comparison of two models

Tables and figures of [step 5](#5️⃣-compare-two-models--compare_modelspy) for two models, chosen with `TYPES` (e.g. `["STFT", "STFT_no_denoise"]`): fold-level tests and posteriors of the Bayesian test, bootstrap, permutation and McNemar tests of the cross-validation and of the test set, Precision-Recall curves, and a summary (metrics of both models with the significance of Δ, differences and bootstrap distribution of Δ PR-AUC). It explains the formula of each test. It only reads the files of `results/comparison/<model_a>_vs_<model_b>/` and the test predictions of both models. Requires the results of step 5.

### [explainability.ipynb](explainability.ipynb) — Explainability of a model

Which regions of the input spectrogram drive the decisions of a model of the binary task, chosen with `RTF`, on the test set (ensemble) or on the validation set (model of each fold), selected with `SET`. Two methods: **Grad-CAM** (where the last convolutional layer finds evidence of each class) and **occlusion** (drop of the score when a band of frequencies or of times is hidden). Sections:

1. Check that the local images are the ones of the model (the probabilities must match the stored ones).
2. Examples of each type of sound and outcome (TP, FN, TN, FP): Grad-CAM maps of evidence of `Adventitious` and of `Normal`, and occlusion by frequency and by time.
3. By type of sound: mean maps, frequency profiles of the spectrum and of the attention, time profiles, occlusion by frequency, and correct vs missed adventitious sounds.
4. Sanity check: maps of the trained model vs a model with random weights (Adebayo et al., 2018).
5. Transients: the models with and without the transient removal (`TYPES`) on the fragments where the removal takes away the most energy, with the attention on the transient pixels relative to their area.

It loads the models and the images, and computes the maps on the CPU (a few minutes); nothing is saved. Requires the results of steps 3 and 4 and the spectrograms used to train the models (`dataset/dataset/spectrogram*/`; otherwise, run `python dataset/get_rtf.py -t <type>` again).

---

## 📋 Status

This folder is a **work in progress**. The checklist below tracks the pipeline steps and the ablation stages.

**Pipeline steps:**

- [x] **Step 1 — Data splits** (`get_splits.py` + `data_splits.ipynb`)
- [x] **Step 2 — Hyperparameter tuning** (`hyperparameter_tuning.py`)
- [x] **Step 3 — Training** (`train_classifier.py`): cross-validation, decision thresholds and ensemble
- [x] **Step 4 — Evaluation on the test set** (`evaluate_classifier.py`)
- [x] **Step 5 — Statistical comparison of two models** (`compare_models.py` + `model_comparison.ipynb`)
- [ ] **Step 6 — Ablation study**

**Ablation study — per stage:**

- [ ] **Stage 1** — 2D representations (STFT, CWT, WSST, and all combinations)
- [ ] **Stage 2** — 1D representations (raw signal, IMF, IMF reconstruction, IMF late fusion, RNN)
- [ ] **Stage 3** — Input fusion (2D only / 1D only / 2D + 1D)
- [ ] **Stage 4** — CNN modifications (baseline, Residual, Dense, SE/CBAM, ViT)
- [ ] **Stage 5** — Late fusion with attention (no attention / with attention)
- [ ] **Stage 6** — Classifier choice (MLP, LR, SVM, LGB)
- [ ] **Stage 7** — Classification type (multiclass, hierarchical)
