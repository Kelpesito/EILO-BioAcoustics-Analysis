# EILO-BioAcoustics-Analysis

> A research-oriented Python project for respiratory sound analysis, focused on acoustic signal processing and time–frequency representations as a step toward non-invasive assessment of Exercise-Induced Laryngeal Obstruction (EILO).

---

## Table of Contents

- [🫁 Overview](#-overview)
- [⚙️ Installation](#️-installation)
- [📦 Dependencies](#-dependencies)
- [🗂️ Repository Structure](#️-repository-structure)
- [🧭 Directory Overview](#-directory-overview)
- [📝 Changelog](#-changelog)

---

## 🫁 Overview

**EILO-BioAcoustics-Analysis** is a research project developed within a PhD framework carried out under the project *"Exercise-induced laryngeal obstruction (EILO) in children and adolescents with exercise-induced dyspnea: from prevalence and characterization to improving diagnosis through AI-powered acoustic respiratory analysis"*, funded by **Fundació La Marató de TV3**.

EILO is a prevalent condition in children and adolescents, with a significant impact on their quality of life and sport performance. The diagnosis of EILO currently requires visualisation of the larynx during exercise, with the reference test being **continuous exercise laryngoscopy (CLE)** — an invasive procedure that demands trained personnel and sophisticated equipment. The overarching aim of the project is to develop and evaluate an **AI-based acoustic respiratory analysis tool** as a **non-invasive alternative for the screening of EILO**.

As project-specific respiratory sound recordings are not yet available for this project, the initial development and training of the models will be carried out using **[SPRSound](https://github.com/SJTU-YONGFU-RESEARCH-GRP/SPRSound)**, a publicly available database of annotated respiratory sounds from **pediatric patients**. The dataset contains a variety of **normal and adventitious respiratory sounds** and provides a suitable starting point for developing and evaluating the **signal-processing and machine-learning pipeline**. A second public database, **[ICBHI 2017](https://bhichallenge.med.auth.gr/ICBHI_2017_Challenge)**, is used as an auxiliary reference to characterize respiratory-cycle durations in a pediatric population, since it (unlike SPRSound) segments its recordings into full respiratory cycles.

The project will progressively explore different approaches for **respiratory sound representation, analysis, and classification**, providing the basis for **future work with project-specific recordings**.

---

## ⚙️ Installation

The project is developed in **Python 3.14** and uses [uv](https://docs.astral.sh/uv/) to manage the Python environment and project dependencies. The repository specifies the Python version in `.python-version` and uses `uv.lock` to ensure reproducible dependency versions.

### 1. Clone the repository

```bash
git clone https://github.com/Kelpesito/EILO-BioAcoustics-Analysis.git
cd EILO-BioAcoustics-Analysis
```

### 2. Synchronize the environment with `uv`

`uv` will automatically pick up the Python version from `.python-version`, create a local virtual environment in `.venv/`, and install the locked dependencies:

```bash
uv sync
```

Activate the virtual environment

```bash
.venv\Scripts\activate    # Windows (PowerShell / cmd)
# source .venv/bin/activate   # Linux / macOS
```

#### Alternative: Install with `pip`

If you prefer not to use `uv`, the dependencies are also exported to `requirements.txt` (generated with `uv export --format requirements-txt --no-hashes`). Create and activate a virtual environment with Python 3.14, then install them with `pip`:

```bash
python -m venv .venv
.venv\Scripts\activate    # Windows (PowerShell / cmd)
# source .venv/bin/activate   # Linux / macOS

pip install -r requirements.txt
pip install torch==2.13.0+cu126 torchvision==0.28.0+cu126 --extra-index-url https://download.pytorch.org/whl/cu126
```

The `--extra-index-url` points `pip` to the PyTorch CUDA 12.6 wheels, matching the index configured for `uv` in `pyproject.toml`.

### 3. External data source (optional)

The data preparation pipeline expects a clone of the [SPRSound](https://github.com/SJTU-YONGFU-RESEARCH-GRP/SPRSound) repository. This is only required if you intend to regenerate the dataset locally. The pipeline scripts and notebooks can be inspected and reviewed without it.

```bash
git clone https://github.com/SJTU-YONGFU-RESEARCH-GRP/SPRSound.git
```

The auxiliary [ICBHI 2017 Challenge](https://bhichallenge.med.auth.gr/ICBHI_2017_Challenge) dataset used in `ICBHI/` is not git-clonable — it must be downloaded manually from the challenge website, with every file placed directly under `ICBHI/ICBHI/data/` (non-data files such as `filename_differences.txt`, `filename_format.txt`, … removed). See [ICBHI/README.md](ICBHI/README.md) for details.

---

## 📦 Dependencies

The project declares the following direct dependencies in `pyproject.toml`:

| Dependency        | Purpose                                                                          |
| ----------------- | -------------------------------------------------------------------------------- |
| `ipywidgets`      | Interactive widgets for Jupyter notebooks (e.g. progress bars, interactive controls). |
| `jupyter`         | Notebook environment used to run the project's `.ipynb` notebooks.               |
| `kaleido`         | Static image export engine for `Plotly` figures (requires Google Chrome).          |
| `matplotlib`      | Static plotting for exploratory analysis and visualisation notebooks |
| `nbformat`        | Parsing and validating Jupyter notebook structure (`.ipynb`).                    |
| `optuna`          | Hyperparameter optimization for the classification pipeline (TPE sampler + Hyperband pruner) and Bayesian search of the parameters of the transient removal filter. |
| `pandas`          | Tabular data handling and metadata CSV processing.                               |
| `plotly`          | Interactive plotting in the visualization notebooks. |
| `pywavelets`      | Stationary Wavelet Transform (SWT) used by the transient removal filter (dataset pipeline and `denoising/`). |
| `scikit-image`    | Image processing utilities (used for RTF image export and resizing).             |
| `scikit-learn`    | Machine-learning utilities (e.g. `StratifiedGroupKFold` for patient-level data splits in the classification pipeline, and for the tuning/test split and cross-validation folds of the parameter optimization in `denoising/`). |
| `scipy`           | Numerical computing, signal processing (STFT, Welch PSD, AR filtering, frequency response) and `scipy.ndimage` labelling/filters of the transient removal filter. |
| `seaborn`         | Statistical plotting (built on `matplotlib`) for the results figures of the transient removal filter evaluation (`denoising/evaluation_denoise.ipynb`). |
| `soundfile`       | Reading and writing audio files (`.wav`).                                        |
| `tensorboard`     | Logging and visualization of training curves and Optuna trial hyperparameters in the classification pipeline. |
| `torch`           | Deep-learning framework used to build and train the classification CNN models.   |
| `torchvision`     | PyTorch computer-vision utilities (image transforms/augmentation) for the classification data pipeline. |
| `tqdm`            | Progress bars for long-running batch operations in the pipeline scripts.         |

---

## 🗂️ Repository Structure

The repository, as cloned, contains the following files and directories:

```text
EILO-BioAcoustics-Analysis/
├── .python-version
├── README.md
├── pyproject.toml
├── requirements.txt
├── uv.lock
├── dataset/
│   └── README.md
├── denoising/
│   └── README.md
├── classification/
│   └── README.md
└── ICBHI/
    └── README.md
```

---

## 🧭 Directory Overview

| Directory / File       | Description                                                                                                              |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| `dataset/`             | Data preparation pipeline: ingestion of SPRSound, metadata curation, quality filtering, fragment extraction, RTFs, label and duration filtering, and exploratory notebooks. See [dataset/README.md](dataset/README.md) for the full pipeline description. |
| `denoising/`           | Development of the transient (click) removal filter used in the fragment pre-processing: algorithm development notebooks, interactive summary figures, evaluation of the algorithm with artificially inserted artifacts, and the optimization of its parameters. Its optimized version (C4) is used by the dataset pipeline (`dataset/src/remove_noise.py`). See [denoising/README.md](denoising/README.md) for the full pipeline description. |
| `classification/`      | Respiratory sound classification pipeline (work in progress): patient-level data splits, training and hyperparameter tuning (Optuna) of a baseline 2D-CNN, evaluation on the test set, statistical comparison of two models, explainability (Grad-CAM and occlusion), and a planned ablation study for model-architecture selection. See [classification/README.md](classification/README.md) for the full pipeline description. |
| `ICBHI/`               | Auxiliary analysis on the ICBHI 2017 Challenge dataset: extracts per-cycle fragments and studies respiratory-cycle duration distributions in a pediatric population, as a sanity check for whether SPRSound's fragments need duration-based filtering. Not part of the main dataset/classification pipeline. See [ICBHI/README.md](ICBHI/README.md) for the full description. |
| `README.md`            | This file.                                                                                                                |

---

## 📝 Changelog

- **v3.2.5**
    - Model `STFT_dB_binary` trained (hyperparameter tuning, cross-validation and ensemble) and evaluated on the test set; `classification/training.ipynb` executed with it. The hyperparameter tuning stopped at trial 115 of 150 (time limit of the HPC job), after the best trial (38) had converged.

- **v3.2.4**
    - New variant of the input with log (dB) amplitude, to compare it with the linear amplitude of `STFT`:
        - `dataset/src/calculate_rtf.py`: new `calculate_stft_db()` (type `STFT_dB`): the same spectrogram as `calculate_stft()` (linear frequency, 50–1050 Hz, normalized to its maximum), in dB with a floor of −70 dB (`EPS`), mapped to [0, 1], gamma correction (new constant `GAMMA_DB` = 1.5) and one channel of a custom colormap for dB: the colors of `COLORMAP`, perceptually uniform and without the implicit gamma (cube) of `COLORMAP_1CH`, i.e. 1 − x. `calculate_stft()` is unchanged.
        - `dataset/get_rtf.py`: new type `STFT_dB`, computed from `preprocessed/` (with the transient removal) and saved in `dataset/dataset/spectrogram_dB/`.
        - `classification/hyperparameter_tuning.py`: new type `STFT_dB` (also accepted by `save_study_figures.py`, `train_classifier.py`, `evaluate_classifier.py` and `compare_models.py`); its results are saved in `classification/results/STFT_dB_binary/`.

- **v3.2.3**
    - New notebook `classification/explainability.ipynb`: explainability of a model of the binary task with Grad-CAM and occlusion, on the test set (ensemble) or the validation set (model of each fold). Examples of each type of sound and outcome, profiles by frequency and time of each type of sound, correct vs missed adventitious sounds, sanity check with a randomized model, and attention on the transients of the models with and without the transient removal.
    - New package `classification/src/explainability/`:
        - `attribution.py`: `grad_cam()` (last convolution of a convolutional block, before its MaxPool; in an ensemble, sum of the maps of its models), `occlusion()` (bands of frequencies or of times replaced by 0, the value of `FreqMask` / `TimeMask`) and `cam_profiles()`.
        - `data.py`: time and frequency axes of the images, loading of models and images, and `apply_by_model()` (each fragment explained with the model not trained with it).
    - New `classification/src/utils/explainability_figures.py`: figures of the notebook.

- **v3.2.2**
    - Documentation of the statistical comparison of two models (v3.2.1):
        - `classification/README.md`: new section of step 5 (`compare_models.py`: tests, arguments, inputs and outputs), the notebook `model_comparison.ipynb`, and the new files in the Table of Contents, Repository layout, Quickstart, Pipeline overview, `src/` modules, Final folder layout and Status (the ablation study is now step 6).
        - `README.md`: the description of `classification/` in the Directory Overview includes the evaluation on the test set and the comparison of models.

- **v3.2.1**
    - Model `STFT_no_denoise_binary` trained (cross-validation and ensemble) and evaluated on the test set; `classification/training.ipynb` executed with it.
    - New script `classification/compare_models.py`: paired statistical comparison of two models of the binary task (`-t STFT STFT_no_denoise`), from their validation and test predictions. Δ = model B − model A; the resamples and permutations are of patients. Option `--only-figures`. Results in `classification/results/comparison/<model_a>_vs_<model_b>/`.
        - Cross-validation, fold level: paired t-test, corrected resampled t-test (Nadeau & Bengio), exact Wilcoxon signed-rank test and Bayesian correlated t-test (ROPE ±0.01), with the 5 folds and without fold 1.
        - Cross-validation (validation predictions of every fold) and test: paired bootstrap of the patients (confidence intervals of Δ and of each model), permutation test with Holm correction, and McNemar test (exact and clustered by patient). Test: also DeLong test of the ROC-AUC.
        - `classification/src/utils/comparison_figures.py`: figures of the comparison (metrics of each fold, posteriors of the Bayesian test, bars with the significance of the metrics, differences, bootstrap distribution and Precision-Recall curves).
        - `classification/src/utils/paths.py`: `get_comparison_path()`.
    - New notebook `classification/model_comparison.ipynb`: tables and figures of the comparison.

- **v3.2.0**
    - New variant of the input without the transient (click) removal, to measure its effect on the classification:
        - `dataset/pre_process_fragments.py`: option `--no-denoise`, which skips `remove_noise()` and saves the fragments in `dataset/dataset/preprocessed_no_denoise/`. Without it, the pre-processing is unchanged.
        - `dataset/get_rtf.py`: new type `STFT_no_denoise`, the same STFT computed from `preprocessed_no_denoise/` and saved in `dataset/dataset/spectrogram_no_denoise/`.
        - `classification/hyperparameter_tuning.py`: new type `STFT_no_denoise` (also accepted by `save_study_figures.py`, `train_classifier.py` and `evaluate_classifier.py`); its results are saved in `classification/results/STFT_no_denoise_binary/`.

- **v3.1.9**
    - Reexecuted

- **v3.1.8**
    - `.gitignore`: the models of the folds (`classification/results/<model>/models/cv/*.pt`) are now versioned.

- **v3.1.7**
    - New version of `classification/training.ipynb`: tables and figures of the results of the pipeline (data splits, hyperparameter tuning, cross-validation, test and error analysis). The functionality of the previous version is in the scripts of steps 2 and 3.
    - Cross-validation metrics (`classification/train_classifier.py`): mean and standard deviation with the 5 folds and **corrected**, without fold 1 (the hyperparameters were selected with it). New file `cv_summary.csv`, and also shown in the `metrics` figure and in `classification/training.ipynb`.
    - Final model (`classification/src/models/ensemble.py`): mean of the distances of the models to their own thresholds in the logit domain, divided by their temperature (temperature scaling, new `classification/src/training/calibration.py`). Before, mean of the probabilities and of the thresholds. The ensembles already saved must be generated again (`train_classifier.py --skip-cv`).

- **v3.1.6**
    - Executed test.

- **v3.1.5**
    - `classification/train_classifier.py`: new option `--only-figures`, which saves only the figures from the results already stored (`.csv` files of `classification/results/<model>/cv/`), without the models or the images.
    - New script `classification/evaluate_classifier.py` (step 4 of the classification pipeline): evaluation of the final model on the test set, with confidence intervals (bootstrap of the patients). Results in `classification/results/<model>/test/`.
    - The final models (`classification/models/`) and the `.csv` files of the cross-validation and of the test (`classification/results/<model>/{cv, test}/`) are now tracked by git.

- **v3.1.4**
    - `classification/train_classifier.py`: the final model (ensemble) is saved in `classification/models/<model>_ensemble.pt` (before, `classification/results/<model>/models/`). The models of the folds stay in `classification/results/<model>/models/cv/`.
    - The Optuna studies (`.db`) and the figures of `classification/results/` are now tracked by git.

- **v3.1.3**
    - New script `classification/train_classifier.py` (step 3 of the classification pipeline): cross-validation with the best hyperparameters of the tuning, optimization of the decision thresholds of each fold, final model (ensemble) and figures. Option `--skip-cv` to reuse the models already trained.
        - `classification/src/training/thresholds.py`: thresholds with the highest F1 of `Adventitious` (binary) or macro F1 (multiclass).
        - `classification/src/models/ensemble.py`: `CNNEnsemble`, mean of the probabilities and of the thresholds of the models of the folds.
        - `classification/src/utils/checkpoint.py`: `save_model()` / `load_model()`. The `.pt` files also contain the architecture and the labels.
        - `classification/src/utils/cv_figures.py`: figures of the cross-validation.
    - `classification/src/models/cnn2d.py`: the decision thresholds are stored in the model and used by `predict()`.
    - `train_cv()` saves the models and the metrics at the end of each fold.
    - New structure of `classification/results/`: one folder per model, with all its results (`<model>/{optuna, tensorboard, cv, models}`). Before, `{optuna, cv}/<model>`, `tensorboard/{optuna, cv}/<model>` and `classification/models/cv/<model>`. The paths are defined in `classification/src/utils/paths.py`.

- **v3.1.2**
    - New script `classification/save_study_figures.py`: saves the Optuna figures of a stored hyperparameter tuning study, without training any trial.
    - Figures of the hyperparameter tuning (`classification/hyperparameter_tuning.py`):
        - An error when saving a figure (e.g. Google Chrome, required by `kaleido`, is not installed) no longer stops the script: a warning is printed and the remaining figures are saved.
        - The file being saved is printed.
        - Hyperparameter importances with a fixed seed (`IMPORTANCE_SEED = 42`), shared by all the figures. Before, the 5 hyperparameters of `parallel_coordinate` and `slice` could change between executions and differ from the top 5 of `param_importances`.

- **v3.1.1**
    - Hyperparameter tuning (`classification/src/tuning/tune.py`):
        - Hyperband pruner: `min_resource = 20` (before, 10), `max_resource = 30` (before, 120) and `reduction_factor = 2` (before, 3). Less aggressive cuts (epochs 20, 40, 80 and 160), and no trial is pruned before epoch 20.
    - `MAX_EPOCHS = 200` (before, 120), defined only in `classification/src/training/train.py` and shared by the hyperparameter tuning and the cross-validation.

- **v3.1.0**
    - Larger hyperparameter search space of the 2D-CNN (`classification/src/tuning/tune.py`):
        - `depth`: up to 7 convolutional blocks (before, 5), the maximum for a 224 × 224 input.
        - `base_filters`: new value 64.
        - `max_filters` (new): maximum number of filters of a convolutional block, `{256, 512, 1024}`.
        - `batch_size`: `{16, 32, 64, 128}` (before, fixed to 32).
        - Powers of 2 sampled through their exponent (`log2_<name>`) instead of as categorical values. The actual values of each trial are stored in its user attribute `params`.
        - 150 trials (before, 5), the first 15 random (`N_STARTUP_TRIALS`, 10%).
        - New `with_actual_values()`: copy of the study with the actual values instead of the exponents, used by the figures of `classification/hyperparameter_tuning.py` and `classification/training.ipynb`.
    - `classification/src/models/cnn2d.py`: new `max_filters` argument (default 1024), which limits the doubling of the filters at every block. `train_cv()` reads it from `params`.

- **v3.0.7**
    - Representation test: Prepared linear frequency; linear amplitude; custom colormap.

- **v3.0.6**
    - Representation test: Prepared linear frequency; log amplitude.

- **v3.0.5**
    - Representation test: Prepared log frequency; linear amplitude.

- **v3.0.4**
    - Denoising filter:
        - border rule with `Z_EDGE = Z_CLICK`.
        - The features `bands` and `r_med` of a candidate only use the samples of the fragment, not the padding of the SWT.
    - Representation test: Prepared linear frequency; linear amplitude

- **v3.0.3**
    - Binary classification (`Normal` vs. `Adventitious`) in the classification pipeline:
        - `classification/src/models/cnn2d.py`: new `CNNClassifier_Binary` (single logit, sigmoid); the encoder, embedding and classifier head shared with `CNNClassifier_MultiClass` in `CNNClassifierBase`. `build()` returns the binary model when `num_classes` is 1 or 2.
        - `classification/src/training/losses.py`: new `BinaryFocalLoss`. `build_loss.py` builds it with `binary=True`.
        - `classification/src/training/train.py`: `fit()` builds the binary loss and `evaluate()` the binary metrics (probabilities `(1 − p, p)`, prediction `p ≥ 0.5`). The monitored score in binary is the EMA of the PR-AUC of `Adventitious`, not the macro PR-AUC.
        - `classification/hyperparameter_tuning.py`: new `-c`/`--classification` argument.
    - Monitored score: bias-corrected EMA, with `EMA_ALPHA = 0.25`.

- **v3.0.2**
    - Pre-processing separated from the RTF computation: the dataset pipeline has 7 steps.
        - New step 5 `dataset/pre_process_fragments.py`: transient removal, duration normalization and standardization of each fragment → `dataset/dataset/preprocessed/{id}.wav`.
        - `dataset/get_rtf.py` (now step 6): only computes the RTFs, from `dataset/dataset/preprocessed/` (`PREPROCESSED_PATH`); unused imports and constants of the pre-processing removed.
    - Cyclic padding with an equal-power crossfade between consecutive copies: plain tiling left a step (a click) at each junction.
    - `dataset/visualization_fragment.ipynb`: imports the pipeline (`pre_process_fragments.py`, `src/calculate_rtf.py`) instead of its own copies.
    - `.wav` files written as 32-bit float (`SUBTYPE = "FLOAT"`) in `dataset/pre_process_fragments.py`, `dataset/get_fragments.py` and `ICBHI/get_fragments.py`: the default 16-bit PCM clips the values outside [−1, 1].

- **v3.0.1**
    - Deterministic file search, independent of the OS (`os.listdir` order depends on the file system): `sorted(os.listdir(...))`. Same order as before on Windows.

- **v3.0.0**
    - Optimized denoising algorithm (C4) ported to the dataset pipeline:
        - Removed `dataset/src/remove_heart_sounds.py` (previous version of the filter).
        - New `dataset/src/remove_noise.py`: imports `denoising/src/algorithm/remove_noise.py`.
        - `dataset/get_rtf.py`: `pre_process` uses `remove_noise`.
        - `dataset/visualization_fragment.ipynb`: imports `src.remove_noise` instead of its copy of the previous filter.

---

- **v2.4.0**
    - Optimized denoising algorithm:
        - `denoising/src/algorithm/remove_noise.py` renamed to `remove_noise_legacy.py` (v4): the optimization, the evaluation, the scripts and the notebooks use it.
        - New `denoising/src/algorithm/remove_noise.py`: the constants of C4 fixed, and only the features of its click rules.
    - `denoising/src/algorithm/summary_plots.py`: works with both versions. The figures of the isolation and the misalign only for the legacy one; the rows of the table of the click classification fit their number of conditions.
    - `denoising/README.md`: the algorithm described is C4; the v4 description is moved to a new section on the legacy version.
    - New `denoising/denoise_soundwaveletSWT_C4.ipynb`: as `denoise_soundwaveletSWT.ipynb`, with the current version (C4).

- **v2.3.22**
    - Phase 5 (validation) of the parameter optimization of the denoising algorithm: done.
        - Evaluation experiments: experiments 1 and 2 with C4 and comparison with the baseline.
    - `denoising/parameter_optimization.ipynb`: each figure is saved and shown in `denoising/README.md`.
    - `denoising/src/evaluation/evaluation_plots.py`: 
        - `plot_conservation` no longer fails when a class of the clean signal (or the control) has no detections out of the zone (e.g. `Normal` with C4): it stays in the legend, without points.
        - The legend of the panel "NMSE out of zone vs false positives per class" is now above the panel (as the one of "NMSE out of zone vs SNR per class"): inside, it hid the last boxes.
        - Figures `conservation` of baseline and C4 regenerated.

- **v2.3.21**
    - Phase 5 (validation) of the parameter optimization of the denoising algorithm:
        - Comparison: full run of C4, figure of the paired comparisons with their significance and results.
        - Generalization: optimism of each comparison on each test set, with a joint bootstrap of the clean signals and the artifacts.

- **v2.3.20**
    - Phase 5 (validation) of the parameter optimization of the denoising algorithm:
        - Removed the sensitivity to λ.
        - Preparation of comparison of baseline, C2, C3 and C4 on the tuning and test sets: ΔS with bootstrap CI, Wilcoxon signed-rank test over the clean signals and the artifacts.

- **v2.3.19**
    - Phase 4 (attenuation) of the parameter optimization of the denoising algorithm: done.
        - Results of `denoising/search_attenuation.py` → C4.
        - Updated `denoising/parameter_optimization.ipynb`: 7. Phase 4: Attenuation.

- **v2.3.18**
    - Phase 4 (attenuation) of the parameter optimization of the denoising algorithm:
        - New script `denoising/search_attenuation.py`: Bayesian search of `G_FAC`, `GAIN_SMOOTH` and `LOCAL_BG` maximizing S.
        - New modules `denoising/src/optimization/attenuation/attenuation_score.py` (S of a run of experiment 1) and `attenuation_search.py` (search).
        - New configuration `C4` in `denoising/src/optimization/configs.py`.
    - `denoising/src/algorithm/remove_noise.py`: attenuation and reconstruction extracted into `attenuate`.

- **v2.3.17**
    - Phase 3 (rule selection) of the parameter optimization of the denoising algorithm: done.
        - Full run with C3.
        - Updated `denoising/parameter_optimization.ipynb`:
            - 6.6: importance of each condition and of each case of C3.
            - 6.7. Full run: scores of the baseline, C2 and C3, transitions of the detection, check of the candidate table and Ŝ vs S.

- **v2.3.16**
    - Updated `denoising/PARAMETER_OPTIMIZATION.md`.
    - Phase 3 (rule selection) of the parameter optimization of the denoising algorithm:
        - Backward pruning:
            - New script `denoising/prune_thresholds.py`: at each step, search of the thresholds of the remaining conditions, importance of each condition and removal of the least important one, down to a single condition; choice with the 1-SE rule (paired with the best step) → T1.
            - New module `denoising/src/optimization/thresholds/threshold_importance.py`: importance of each condition, removable conditions, removed condition and 1-SE rule.
            - `denoising/src/optimization/thresholds/threshold_search.py`: searches of reduced structures.
        - Final thresholds:
            - New script `denoising/grid_thresholds.py`: grid search of the 3 thresholds of T1 reduced → C3.
            - New module `denoising/src/optimization/thresholds/threshold_grid.py`: grid, best point and region within 1 SE.
        - Updated `denoising/parameter_optimization.ipynb`: Backward pruning and final thresholds.
    - Configurable click rules: new constant `RULES` in `denoising/src/algorithm/remove_noise.py` (`None`: the rules of v4); new configuration `C3` in `denoising/src/optimization/configs.py`.

- **v2.3.15**
    - `denoising/src/optimization` reorganized into one subpackage per phase.
    - Phase 3 (rule selection) of the parameter optimization of the denoising algorithm:
        - Univariate analysis: filter of each case with its main condition, AUC of each feature with the SE of the bootstrap grouped by signal and by artifact, direction of each threshold and summary table.
        - Provisional optimization:
            - New script `denoising/search_thresholds.py`: Bayesian search of the 23 thresholds of the click rules with the estimated score Ŝ, nested cross-validation
            - New module `denoising/src/optimization/thresholds/threshold_score.py`: Ŝ from the candidate table and the full run of C2
            - New module: `denoising/src/opimization/thresholds/threshold_search.py`: structure of the rules, search ranges, start set, TPE. 
            - Results and figures in `parameter_optimization.ipynb`.
        - Importance of each condition: ablation, unique rejections, stability over the folds and importance of each case, on T0.

- **v2.3.14**
    - Phase 3 (rule selection) of the parameter optimization of the denoising algorithm:
        - Descriptive analysis:  classes of the candidates of C2, statistics of each feature, distributions, pairwise scatter plots and correlation matrices (matplotlib/seaborn and plotly).

- **v2.3.13**
    - Phase 2 (feature definition) of the parameter optimization of the denoising algorithm: done.
        - Full run with C2.
        - Updated `denoising/parameter_optimization.ipynb`: 5.6. Full run: candidate table of C2, comparison of the scores with the baseline and scores of each cell.

- **v2.3.12**
    - Configurations of the constants of the denoising algorithm in the evaluation experiments (preparation of the full run of phase 2 of the parameter optimization):
        - New module `denoising/src/optimization/configs.py`: configurations `baseline`, `C1` and `C2`.
        - `denoising/run_experiment.py` and `denoising/save_figures.py`: new option `-c, --config` (default: `baseline`). The results are saved in `denoising/results/experiments/<config>/experiment_{1,2}.csv` and the figures in `denoising/results/figures/<config>/experiment_{1,2}/`.
        - `denoising/src/evaluation/evaluation.py`: new function `experiment_file(experiment, config)`.
        - `denoising/src/evaluation/evaluation_plots.py`: new function `save_figures(experiment, config)`.
        - The results and figures of the current experiments moved to `baseline/`. The optimization scripts and the notebooks read `baseline/experiment_1.csv`.
    - Phase 2 of parameter optimization:
        - Get features from C2 configuration
        - Execution of section 5.5. Choice

- **v2.3.11**
    - Results of the Bayesian search of the parameters of the features (phase 2 of the parameter optimization) → C2'.
    - Updated `denoising/parameter_optimization.ipynb` (phase 2):
        - 5.1: General functions of the results of the search.
        - 5.2.2, 5.3.2 and 5.4.2. Optimization: C2' of each group, with its figures.
        - 5.5. Choice (Preparation): C2' of each group, C2 = C1 + C2', and check with `baseline`, `C1` and `C2`.
    - Updated `denoising/README.md`: shortened.
    - Updated `denoising/PARAMETER_OPTIMIZATION.md` (C2').

- **v2.3.10**
    - Phase 2 (feature definition) of the parameter optimization of the denoising algorithm: Bayesian search of the parameters of the features.
    - Updated `denoising/parameter_optimization.ipynb` (phase 2):
        - 5.1. Metric: region of the ROC curve of each feature according to its use in the click rules.
    - Updated `denoising/src/algorithm/remove_noise.py`: `candidate_features` can compute only some features (`names`).
    - New executable script `denoising/search_features.py`: Bayesian search (Optuna TPE) of the parameters of one group of features with a nested cross-validation.
    - New modules:
        - `denoising/src/optimization/feature_score.py`: metric of section 5.1
        - `denoising/src/optimization/feature_search.py`: search space of each group, default configuration + TPE, choice of C2.
    - Updated `denoising/get_features.py`: the configuration `C2` reads C2' from the results of the search (run `all` of each group) instead of the constant `C2_PRIME`.

- **v2.3.9**
    - Phase 2 (feature definition) of the parameter optimization of the denoising algorithm: metric and baselines.
    - Updated `denoising/src/algorithm/remove_noise.py` (same results as before):
        - New function `candidate_features`: features of the candidates, split out of `find_click_events`, which now only applies the click rules.
        - New function `generate_features`: candidate generation + inputs of the features + features of each candidate. `remove_noise` now calls it.
        - Fixed `band_resolution`: its cache did not depend on `WAVELET`, so changing only the wavelet on the module returned the FWHM of the previous one.
    - New executable script `denoising/get_features.py`: features of the candidates of the mixtures of experiment 1 for a configuration.
    - Updated `denoising/parameter_optimization.ipynb` (phase 2):
        - 5.1. Metric: standardized partial ROC-AUC (FPR ≤ 0.1, McClish) over all the candidates of the tuning mixtures: artifacts (one per mixture with some candidate in its zone, weight $c_s / N_{a,c}$) vs the candidates out of the zone (weight $1 / N_{a,c}$).
        - 5.2.1, 5.3.1 and 5.4.1. Baselines: metric and figure (weighted ROC curve and distribution of each feature) of width, isolation and impulsiveness, with the configurations `baseline` and `C1`.
    - Updated `denoising/PARAMETER_OPTIMIZATION.md`.

- **v2.3.8**
    - Updated `denoising/PARAMETER_OPTIMIZATION.md`.
    - Terminated Phase 1 of parameter optimization of denoising algorithm.
    - Updated `denoising/parameter_optimization.ipynb`.

- **v2.3.7**
    - Results of the Bayesian search of the candidate generation (phase 1 of the parameter optimization): 5 folds of the nested cross-validation and whole tuning set (`denoising/results/optimization/candidates/search/`). Every run needed the safeguard (b2).
    - Updated `denoising/parameter_optimization.ipynb` (sections 4.3–4.5):
        - Figures of the search: history of the searches of each run, choice of C1 with the recall–load and load–overflow Pareto fronts, nested cross-validation (C1 − baseline on the training and validation mixtures of each fold, optimism) and stability of the parameters of C1.
        - Mean ± SD over the folds of the nested cross-validation, printed after its table.

- **v2.3.6**
    - Uptaded `denoising/PARAMETER_OPTIMIZATION.md`.
    - Updated `denoising/README.md`.
    - Updated `README.md`
    - Updated `denoising/search_candidates.py`: New results route. 
    - Updated `.gitignore`: Versioned all `.csv` files.
    - `denoising/parameter_optimization.ipynb:` Preparation of results visualization after bayesian search of parameters in candidate generation. 

- **v2.3.5**
    - `denoising/search_candidates.py`: the log of each evaluated configuration no longer prints its parameters.

- **v2.3.4**
    - Phase 1 (candidate generation) of the parameter optimization of the denoising algorithm: screening results and Bayesian search.
        - Screening of the 7 parameters of the candidate generation run.
        - Updated `denoising/parameter_optimization.ipynb` (section 4.3): figure of the screening, range of each metric per parameter, and the parameters of the search (ranges, constraints; `MAX_EVENT` fixed at 140 ms).
        - Updated `denoising/PARAMETER_OPTIMIZATION.md`:
            - (a) Maximum recall → recall<sub>max</sub> and its SE;
            - (b) Minimum load with recall ≥ recall<sub>max</sub> − SE (1-SE rule, instead of 0.005) and median $w_i$ ≥ baseline (constraint only in (b), with a safeguard);
            - Constraint `REF_OUTER` − `REF_INNER` ≥ `MAX_EVENT`;
            - `MAX_EVENT` fixed; 
            - Nested 5-fold cross-validation.
        - New executable script `denoising/search_candidates.py`: Bayesian search (Optuna TPE) of the candidate generation with a nested cross-validation (5 folds + whole tuning set).
        - New module `denoising/src/optimization/candidate_search.py`: protocol of the search (search space, constraints, searches (a) and (b), safeguard, choice of C1, training/validation mixtures of each fold).
        - Updated `denoising/get_splits.py`: it also saves the 5 folds of the cross-validation of the tuning set.
        - Updated `denoising/README.md`.
    - `.gitignore`: the split and folds (`denoising/splits/`), the candidates of the baseline on the tuning set, and the results of the screening and of the search are now versioned (not the Optuna studies `.db` nor the logs of the search).

- **v2.3.3**
    - Phase 1 (candidate generation) of the parameter optimization of the denoising algorithm:
        - Updated `denoising/PARAMETER_OPTIMIZATION.md`: 
            - The candidate recall is now weighted by the cost of missing an artifact at each SNR and is the metric optimized in the search
            - New diagnostics: unweighted recall, recall at every SNR and of each artifact, and load in the mixtures.
        - `denoising/src/algorithm/remove_noise.py`: the candidate generation (steps 1–4: decomposition, detection and long-event protection) is now the function `generate_candidates`, called by `remove_noise` (same output) and callable alone.
        - New executable script `denoising/get_candidates.py`: candidates of the mixtures of experiment 1 (all or one set) and their per-mixture metrics, saved in `denoising/results/optimization/candidates/{name}/{set}.csv`.
        - New executable script `denoising/screen_candidates.py`: screening of the candidate generation, one parameter at a time.
        - New module `denoising/src/optimization/candidate_score.py`: metrics of the candidate generation.
        - Updated `denoising/parameter_optimization.ipynb`: metrics of the candidate generation and baseline.

- **v2.3.2**
    - Updated `denoising/PARAMETER_OPTIMIZATION.md`: definition of the score, computation of the penalty λ and estimated score of phase 3.
    - Updated `denoising/parameter_optimization.ipynb`:
        - Updated score function (`score`) and new descriptive summary of the score (`describe_score`).
        - Computation of the penalty λ (section 3.2) and baseline (section 3.3).
        - Markdown updated as in `PARAMETER_OPTIMIZATION.md`.
    - Updated `denoising/README.md`.

- **v2.3.1**
    - Updated `denoising/PARAMETER_OPTIMIZATION.md`: tuning/test split changed to 75 % / 25 %; penalty λ (now 0.2) before the baseline (now 0.3).
    - New executable script `denoising/get_splits.py`: tuning/test split (75 % / 25 %) of the clean signals (stratified by label) and of the artifacts (stratified by duration) for the parameter optimization, saved in `denoising/splits/` (not versioned).
    - New module `denoising/src/optimization/splits.py`: loading of the tuning/test split (`load_split`) and split of the results of an experiment into the four sets: tuning, test, new signals and new artifacts (`split_results`).
    - Updated `denoising/parameter_optimization.ipynb`: loading of the tuning/test split and split of `experiment_1.csv` into the four sets (section 3.1); penalty λ (now section 3.2) before the baseline (now section 3.3).
    - Reorganized `denoising/src/` into subpackages, with the imports of the notebooks and scripts updated:
        - `algorithm/`: `remove_noise.py`, `summary_plots.py`.
        - `evaluation/`: `evaluation.py`, `evaluation_plots.py`.
        - `optimization/`: `splits.py`.

- **v2.3.0**
    - Updated `denoising/README.md`.
    - New document `denoising/PARAMETER_OPTIMIZATION.md`: plan of the parameter optimization of the transient removal algorithm.
    - New notebook `denoising/parameter_optimization.ipynb`: skeleton of the optimization (one section per phase) and the score function.

- **v2.2.8**
    - New result figure of experiment 2 in `denoising/evaluation_denoise.ipynb`:
        - `plot_idempotence`: clicks detected in the second pass (in / out of the artifact zones) and change introduced by the second pass (NMSE between the 1st and 2nd pass outputs), per number of artifacts and vs SNR, detection after one and two passes and extra attenuation of the artifacts in the second pass.
    - New module `denoising/src/evaluation_plots.py`: the result figures of experiments 1 and 2, with the entry point `save_figures(experiment)`, which saves each figure as `.png`, `.svg` and `.html` in `denoising/results/figures/experiment_{1, 2}/`.
    - New executable script `denoising/save_figures.py`: saves the result figures of experiment 1, 2 or both from the terminal.

- **v2.2.7**
    - New result figure of experiment 2 in `denoising/evaluation_denoise.ipynb`:
        - `plot_conservation_multiple`: conservation of the signal out of the artifact zones with several artifacts: cumulative distribution of the NMSE out of the zones per number of artifacts and for 2 and 3 artifacts with / without merges, NMSE out of the zones vs SNR and false positives vs SNR, with the controls.
    - Redesigned experiment 2 (evaluation of denoising algorithm): New metrics saved (detected and SNR of second pass).

- **v2.2.6**
    - Re-run experiments for evaluation of the denoising algorithm.
    - Recreated the figures of the evaluation of the denoising algorithm.

- **v2.2.5**
    - Modified some figures of the results of the evaluation of the denoising algorithm.
    - Review of the selected artifacts, cut and remove some.

- **v2.2.4**
    - Updated `denoising/README.md`.
    - The `.csv` of the experiments of `denoising` are now saved in `denoising/results/experiments/`; `experiment_1.csv` and `experiment_2.csv` moved there.
    - `denoising/evaluation_denoise.ipynb`: the plotly figures of the results are also saved as `.html` in `denoising/results/figures/experiment_{1, 2}/` (`save_html`, defined in the imports cell).
    - Result figures of experiment 2 in `denoising/evaluation_denoise.ipynb` (section 6.4), documented in `denoising/README.md`:
        - `plot_experiment_comparison`: experiment 2 vs experiment 1 per number of artifacts in the mixture: detection rate (total and own), SNR at 50 % detection, ΔSNR, local RMS error and proportion of attenuated artifacts vs SNR.
        - `plot_interaction_artifacts`: change in the detection and in the ΔSNR of an artifact when it is accompanied vs alone, as a function of the gap between artifacts and of the SNR, proportion of merged artifacts, masking of a weak artifact by a strong one, and effect of merging on the removal and on the signal between artifacts.
        - `plot_mixture_performance`: number of detected artifacts per mixture, rate of mixtures with all the artifacts detected (vs SNR and vs global SNR, with the rate expected without interaction) and global RMS peak error before / after the filter vs global SNR.

- **v2.2.3**
    - Executed experiments 1 and 2 from `denoising` for the evaluation of the denoising algorithm. 

- **v2.2.2**
    - Updated `denoising/run_experiment.py`: one value of SNR was missing

- **v2.2.1**
    - Updated `denoising/README.md`.
    - Ordered scripts in `denoising`: Now the non-executable scripts lie in `denoise/src/`.
    - Added `band_resolution` calculation in `denoising/summary_plots.ipynb` when needed, replacing `FWHM`.
    - Copied the signals used in `denoising/evaluation_denoise.ipynb` preventing the non-deterministic scripts between OS.
    - New executable script: `run_experiment.py` that allows to run the evaluation experiments on terminal.

- **v2.2.0**
    - New experiment 2 in `denoising/evaluation_denoise.ipynb`: insertion of several artifacts + idempotence.
        - Layouts of 3 artifacts separated by the same gap, mixed as paired subsets at the same positions (singles, pairs and the triplet).
        - Two SNR conditions: *equal* (all the artifacts at the same SNR) and *unequal* (one strong artifact at −20 dB, masking the weak ones).
        - Every mixture is processed twice, f(f(x)), to measure the idempotence of the filter.
        - Not run yet in its final version: no results nor figures.
    - `denoising/evaluation.py`, functions of experiment 2.

- **v2.1.4**
    - Added two figures to the evaluation of the denoise algorithm in `denoising/evaluation_denoise.ipynb`:
        - `plot_amplitude`: RMS error (%) before and after the filter vs SNR.
        - `plot_factor_analysis`: detection rate and mean ΔSNR per artifact and SNR, SNR at 50 % detection vs artifact duration, detection rate and ΔSNR vs local relative power of the clean signal, local power vs global SNR of detected / not detected mixtures, global RMS peak error vs global SNR, and ΔSNR vs NMSE out of the artifact zone.

- **v2.1.3**
    - Updated `README.md`.
    - Updated `denoising/README.md`.

- **v2.1.2**
    - Minor changes:
        - Training metrics computed without Data Augmentation: new `train_eval_loader` in `classification/src/data/dataloaders.py`. The training loss of `train_one_epoch` is unchanged.
        - Fixed the docstring of `classification/get_splits.py`: it requires `dataset/fragments_metadata_filtered.csv`.
    - Rebuilt the experiment in `denoising/evaluation_denoise.ipynb`:
        - Ampliation of `SNR_LIST` to `[-30, -20, -10, -5, 0, 5, 10, 20]`, before `[-20, -10, -5, 0, 5]`.
    - Added two figures to evaluation denoise algorithm in `denoising/evaluation_denoise.ipynb`:
        - `plot_elimination`: SNR out vs SNR in of the detected artifacts, ΔSNR distribution per SNR level, proportion of attenuated artifacts (ΔSNR ≥ 3 dB) and detection rate vs SNR, net SNR improvement vs SNR, and SNR improvement of the detected artifacts by class of the clean signal.
        - `plot_conservation`: NMSE out of the artifact zone vs SNR, NMSE out of the artifact zone vs number of detections out of the zone for mixtures and control signals, the same two per class of the clean signal, and cumulative distribution of the NMSE out of the artifact zone.

- **v2.1.1**
    - First result figures of experiment 1 in `denoising/evaluation_denoise.ipynb` (section 5.4.1):
        - `plot_detection`: detection rate vs SNR per artifact and global, detection rate vs SNR by class of the clean signal, false positives vs SNR, and SNR at 50 % detection per artifact with its 95 % CI (bootstrap over the clean signals).
    - `SNR_LIST` extended.

- **v2.1.0**
    - Towards the evaluation of the transient removal algorithm:
        - New module `denoising/remove_noise.py`: the algorithm as an importable module.
        - New module `denoising/evaluation.py`: artifact insertion at a given local SNR, evaluation metrics and `run_experiment`, which runs the experiment in parallel with `multiprocessing` (one worker process per CPU core) and saves the metrics as a `.csv`.
        - New notebook `denoising/evaluation_denoise.ipynb`: selection of clean signals and artifacts, and experiment 1 (insertion of a single artifact + control signals without any artifact). The figures of the results are still missing.
        - Results of experiment 1 saved in `denoising/results/experiment_1.csv` (tracked by git, the rest of the `.csv` are still ignored).

- **v2.0.1**
    - Updated `denoising/README.md`.
    - Updated `dataset/README.md`.
    - Updated `denoising/denoise_soundwaveletSWT.ipynb` with the new algorithm version.

- **v2.0.0**
    - Modified the transient removal algorithm:
        - Decision rules based on the effective width of the events and on the alignment of the band peaks.
        - New *aligned transient* rule.
        - Not implemented in `dataset/src/remove_heart_sounds.py` and `dataset/denoise_soundwaveletSWT.ipynb` yet. 

    - New subpackage `denoising/` for the transient removal algorithm:
        - Moved `dataset/denoise_soundwaveletSWT.ipynb` → `denoising/denoise_soundwaveletSWT.ipynb`.
        - New notebook `denoising/denoise_summary_plots.ipynb`: New version of the algorithm and interactive (`Plotly`) versions of the summary figures.
        - New script `denoising/summary_plots.py`: the visualization functions of the notebook to show all the figures one after the other.

---

- **v1.5.2**
    - Heart sound removal → transient removal: the goal of the filter is now to attenuate clicks, crackles and other short broadband transients that mask the respiratory sound, without damaging the respiratory, adventitious or heart sounds (heart sounds are no longer the main target).
    - Renamed `dataset/cardio_soundwaveletSWT.ipynb` → `dataset/denoise_soundwaveletSWT.ipynb`, with the new algorithm (`remove_noise`, before `remove_heart_sounds`):
        - Click-only mode (`CLICK_ONLY = True`): after the detection per band and the long-event protection, each candidate is classified with 4 features (bands and intensity, peak width, impulsiveness `z` from a robust AR(20) model, isolation before/after) and only the transients are attenuated.
        - Spectrograms of the plots in linear power with new custom colormap.
    - Not yet ported to the pipeline: `dataset/src/remove_heart_sounds.py` (used by `dataset/get_rtf.py`) and `dataset/visualization_fragment.ipynb` still use the previous version.

- **v1.5.1**
    - New duration normalization applied.

- **v1.5.0**
    - New script `classification/hyperparameter_tuning.py` (step 2 of the classification pipeline): hyperparameter tuning of the model with Optuna.
    - Segment duration (`dataset/get_rtf.py`): fragments are now normalized to 2 seconds (before, 4 seconds):
        - If < 2 seconds, cyclic padding.
        - If >= 2 seconds, choose the most energetic window.

- **v1.4.6**
    - Updated `classification/data_splits.ipynb`.

- **v1.4.5**
    - Duration-based filered database: 
        - Rejected fragments outside [0.5, 3] seconds of duration.
    - Removed `Duration-based filtering` section from `dataset/EDA_filtered.ipynb`.

- **v1.4.4**
    - Heart sound removal (`dataset/src/remove_heart_sounds.py`):
        - Long-event protection per band: a long event (> `MAX_EVENT`) only protects its band and the `PROTECT_LEVELS` adjacent ones (now `0`), before all levels.
        - Band splitting (stationary wavelet packet): the levels in `SPLIT_LEVELS` (now 3, 4 and 5, 62–500 Hz) are split into 2 half-bands → 10 bands
        - Border protection disabled (`EDGE = 0`, before 0.02 s) and no widening of the protected zones (`PROTECT_MARGIN = 0`, before 0.05 s).
    - STFT normalization (`dataset/src/calculate_rtf.py`): the spectrogram is now normalized to its maximum within 50–1050 Hz (before, over the whole frequency range).

- **v1.4.3**
    - Towards duration-based filtering of the fragments: new section *Duration-based filtering* in `dataset/EDA_filtered.ipynb`:
        - Fragments kept (globally and by label) as a function of the minimum / maximum duration thresholds.
        - Table of fragments kept for each combination of thresholds and detail for some concrete thresholds (`duration_filter_summary`).
        - Duration distribution by label after the filter.

- **v1.4.2**
    - Allocation of precomputed tensors in memory:
        - New `CachedImageDataset` in `classification/src/data/dataset.py`: images are loaded into memory once with the deterministic transforms already applied; only the augmentations run per item (~3× faster data loading per epoch).
        - Split `classification/src/data/transforms.py` into deterministic (`get_deterministic_transforms`) and random (`get_augmentation_transforms`) transforms.
        - New `cache` argument in `get_dataloaders` (default `True`). With cache, the validation `DataLoader` runs without workers.

- **v1.4.1**
    - Changed support `n` to prevalence `p` in PR-AUC per class to epoch log during training.

- **v1.4.0**
    - Added PR-AUC per class to epoch log during training.
    - Improved hyperparameter tuning logs in TensorBoard.

- **v1.3.12**
    - New pre-processing step in `dataset/get_rtf.py`: heart sound (S1/S2) removal before the duration normalization:
        - New module `dataset/src/remove_heart_sounds.py`: adaptive wavelet filter (`soundwaveletSWT`, SWT `db4`) with a long-event protection.
        - Local reference computed every 5 ms and interpolated: ×17 faster.
    - New notebook `dataset/cardio_soundwaveletSWT.ipynb` (development and tests of the filter).
    - Added the heart sound removal to `dataset/visualization_fragment.ipynb`.

- **v1.3.11**
    - Tested parallelization: Works well
    - Changed parallelization's chunck size to 1, before 32.

- **v1.3.10**
    - Parallelized `dataset/get_rtf.py` with `multiprocessing` (one worker process per CPU core).

- **v1.3.9**
    - Towards the parallelization of the file `dataset/get_rtf.py`:
        - Reproducibility in cyclic padding.
        - Moved the per-fragment processing into a new function `process_file`.

- **v1.3.8**
    - Added `requirements.txt`.

- **v1.3.7**
    - Added examples to `EDA_filtered.ipynb`.

- **v1.3.6**
    - Implemented tensorboard for logging training processes.

- **v1.3.5**
    - Modified STFT parameter: new window length `N = 400` samples.
    - Changed some hyperparameter values.
    - New monitored score: Exponential Moving Average (EMA) of the validation macro PR-AUC:
        - New callback `classification/src/training/callbacks/ema.py`.

- **v1.3.4**
    - Changed some hyperparameter values
    - Tested hyperparameter tuning code: model trains correctly, not optimal

- **v1.3.3**
    - Added progress bars to training loops.

- **v1.3.2**
    - Fixed bug in `classification/src/training/train.py`.

- **v1.3.1**
    - Updated `classification/README.md`.

- **v1.3.0**
    - Generated splits from filtered csv.
    - Normalization is now applied per image (before per training set).
    - Added circularity to `TimeShift` in `classification/src/data/transforms.py`.
    - Changed learning rate scheduler: `ReduceLROnPlateau` for Linear Warm-Up + Cosine Annealing
    - Created new submodule `classification/src/training/callbacks` including custom callbacks: `early_stopping.py` (before in `classification/src/training`) and `lwu_ca.py`.
    - Now `classification/src/utils/build_scheduler.py` does not only builds the `lwu_ca`, now can initialize the `ReduceLROnPlateau`. 

- **v1.2.4**
    - Modification of RTF extraction pipeline:
        - Normalized the segment durations to 4 seconds:
            - If < 4 seconds, cyclic padding
            - If > 4 seconds, choose the most energetic window
        - Signal normalization before RTF (standardization)
    - Modification of STFT parameters:
        - Spectrogram normalization (max = 0 dB)
        - Clip frequencies < 1050 Hz

- **v1.2.3**
    - Filtered SPRSound database by label (dropped crackles)
    - Updated `ICBHI/README.md`.

- **v1.2.2**
    - Updated `ICBHI/README.md`.

- **v1.2.1**
    - Added label distribution to `ICBHI/EDA.ipynb`.

- **v1.2.0**
    - Study of ICBHI 2017 database: auxiliary analysis for duration-based filtering.
    - Optimized `dataset/get_metadata.py` script: Now the images are not fully read, just extract the metadata info with `soundfile.info`.
    - Removed .csv files from Git tracking.

- **v1.1.1**
    - Fixed images visualization in `dataset/README.md`.

- **v1.1.0**
    - Implemented the classification training & hyperparameter tuning pipeline (`classification/src/`):
        - Data loading / Data augmentation / Dataloaders
        - 2D-CNN model
        - Training loop
        - Optuna based hyperparameter tuning search space
    - Added `classification/training.ipynb` to drive hyperparameter tuning and cross-validation tests (*work in progress*).
    - Expanded Exploratory Data Analysis (EDA) in `dataset/EDA.ipynb`.

- **v1.0.0**
    - Started `classification` repository.
    - Split data in Train/Validation/Test sets by patient.
    - Defined ablation study to select the architecture model.

---

- **v0.1.2**
    - Created folder `dataset/src`.
    - Moved file `dataset/calculate_rtf.py` to `dataset/src/calculate_rtf.py`.

- **v0.1.1**
    - Updated repository link

- **v0.1.0**
    - Added the initial repository structure with `pyproject.toml`, `uv.lock`, and Python 3.14 environment pinning.
    - Added the dataset preparation pipeline under `dataset/`, comprising five ordered scripts.
    - Added the fragment extraction step with bandpass filtering (70–1900 Hz) and resampling (8 kHz → 4 kHz).
    - Added STFT-based RTF computation, exporting 224×224 log-frequency, dB-scale spectrogram images.
    - Added three exploratory notebooks: `visualization_signal.ipynb`, `visualization_fragment.ipynb`, and `EDA.ipynb`.
    - Added detailed `dataset/README.md` documenting the full pipeline and exploratory results.
