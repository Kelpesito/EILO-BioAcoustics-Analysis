# 🧹 Denoising — Transient (Click) Removal Filter

Development of the **transient removal filter** of **EILO-BioAcoustics-Analysis**: a pre-processing step that attenuates **clicks, crackles and other short broadband transients** in the respiratory sound fragments produced by the [📊 Dataset pipeline](../dataset/README.md).

- **Why:** some fragments contain impulsive noise (stethoscope friction, contact noise, saturation of the original recording, …) loud enough to **mask the respiratory sound, or to fake one**.
- **Goal:** remove those transients **without damaging** the respiratory, adventitious or heart sounds. When in doubt, the signal is kept.
- **Origin:** a modification of `soundwaveletSWT`, an adaptive wavelet filter originally designed to attenuate heart sounds (inspired by [Zhan et al., 2010](https://doi.org/10.1016/j.jelekin.2009.07.007)). Heart sounds are **no longer a target**: they are present in every class, `Normal` included.

> The filter ([remove_noise.py](src/algorithm/remove_noise.py)) uses the parameters chosen by the [parameter optimization](PARAMETER_OPTIMIZATION.md) (configuration **C4**). The previous version (v4: thresholds selected by eye, every feature and rule, every constant configurable) is kept as [remove_noise_legacy.py](src/algorithm/remove_noise_legacy.py): the optimization and the evaluation use it ([🗄️ Legacy version (v4)](#️-legacy-version-v4)).

> The current version is used by the dataset pipeline: `dataset/src/remove_noise.py` (used by `dataset/pre_process_fragments.py`) imports it (see [📋 Status](#-status)).

---

## Table of Contents

- [📂 Repository layout](#-repository-layout)
- [⚙️ Quickstart](#️-quickstart)
- [🔁 Algorithm overview](#-algorithm-overview)
    - [1️⃣ Decomposition into 10 bands](#1️⃣-decomposition-into-10-bands)
    - [2️⃣ Band signals (MRA)](#2️⃣-band-signals-mra)
    - [3️⃣ Detection per band](#3️⃣-detection-per-band)
    - [4️⃣ Long-event protection](#4️⃣-long-event-protection)
    - [5️⃣ Candidate features](#5️⃣-candidate-features)
    - [6️⃣ Click rules](#6️⃣-click-rules)
    - [7️⃣ Attenuation and reconstruction](#7️⃣-attenuation-and-reconstruction)
    - [⚙️ Parameters](#️-parameters)
    - [⚠️ Known limitations](#️-known-limitations)
    - [🗄️ Legacy version (v4)](#️-legacy-version-v4)
- [🖼️ Example](#️-example)
    - [Current version (C4)](#current-version-c4)
    - [Legacy version (v4)](#legacy-version-v4)
- [▶️ Scripts](#️-scripts)
    - [1️⃣ Evaluation experiments — run_experiment.py](#1️⃣-evaluation-experiments--run_experimentpy)
    - [2️⃣ Result figures — save_figures.py](#2️⃣-result-figures--save_figurespy)
    - [3️⃣ Tuning/test split and folds — get_splits.py](#3️⃣-tuningtest-split-and-folds--get_splitspy)
    - [4️⃣ Candidates — get_candidates.py](#4️⃣-candidates--get_candidatespy)
    - [5️⃣ Screening of the candidate generation — screen_candidates.py](#5️⃣-screening-of-the-candidate-generation--screen_candidatespy)
    - [6️⃣ Search of the candidate generation — search_candidates.py](#6️⃣-search-of-the-candidate-generation--search_candidatespy)
    - [7️⃣ Features of the candidates — get_features.py](#7️⃣-features-of-the-candidates--get_featurespy)
    - [8️⃣ Search of the features — search_features.py](#8️⃣-search-of-the-features--search_featurespy)
    - [9️⃣ Search of the thresholds — search_thresholds.py](#9️⃣-search-of-the-thresholds--search_thresholdspy)
    - [🔟 Backward pruning — prune_thresholds.py](#-backward-pruning--prune_thresholdspy)
    - [1️⃣1️⃣ Final thresholds — grid_thresholds.py](#1️⃣1️⃣-final-thresholds--grid_thresholdspy)
    - [1️⃣2️⃣ Search of the attenuation — search_attenuation.py](#1️⃣2️⃣-search-of-the-attenuation--search_attenuationpy)
- [📁 Final folder layout](#-final-folder-layout)
- [📓 Notebooks](#-notebooks)
    - [denoise_soundwaveletSWT.ipynb — Transient removal filter](#denoise_soundwaveletswtipynb--transient-removal-filter)
    - [denoise_soundwaveletSWT_C4.ipynb — Transient removal filter, current version (C4)](#denoise_soundwaveletswt_c4ipynb--transient-removal-filter-current-version-c4)
    - [denoise_summary_plots.ipynb — Development of the summary figures](#denoise_summary_plotsipynb--development-of-the-summary-figures)
    - [evaluation_denoise.ipynb — Evaluation of the algorithm](#evaluation_denoiseipynb--evaluation-of-the-algorithm)
    - [parameter_optimization.ipynb — Parameter optimization](#parameter_optimizationipynb--parameter-optimization)
- [📈 Summary figures — summary_plots.py](#-summary-figures--summary_plotspy)
- [📋 Status](#-status)

---

## 📂 Repository layout

```
denoising/
├── assets/                        ← summary figures of the example (legacy; C4: example_C4/), result figures of the evaluation (baseline: exp{1,2}_<name>.png; C4: C4_exp{1,2}_<name>.png) and figures of the parameter optimization (optimization_<NN>_<name>.png; used in this file)
├── audio/                         ← the 70 fragments of the evaluation (38 clean signals + 32 artifact sources)
├── README.md                      ← this file
├── PARAMETER_OPTIMIZATION.md      ← plan of the parameter optimization (score + phases 0–5)
├── __init__.py
├── denoise_soundwaveletSWT.ipynb  ← original filter + legacy version of the algorithm (v4) + example
├── denoise_soundwaveletSWT_C4.ipynb ← original filter + current version of the algorithm (C4) + example
├── denoise_summary_plots.ipynb    ← development of the interactive (plotly) summary figures
├── evaluation_denoise.ipynb       ← evaluation experiments of the algorithm
├── parameter_optimization.ipynb   ← parameter optimization of the algorithm
├── run_experiment.py              ← script 1: experiment 1 or 2 of the evaluation
├── save_figures.py                ← script 2: result figures of the experiments
├── get_splits.py                  ← script 3: tuning/test split and folds of the cross-validation
├── get_candidates.py              ← script 4: candidates of the mixtures and their metrics (phase 1)
├── screen_candidates.py           ← script 5: screening of the candidate generation (phase 1)
├── search_candidates.py           ← script 6: Bayesian search of the candidate generation → C1 (phase 1)
├── get_features.py                ← script 7: features of the candidates for a configuration (phase 2)
├── search_features.py             ← script 8: Bayesian search of the parameters of the features → C2' (phase 2)
├── search_thresholds.py           ← script 9: Bayesian search of the thresholds of the click rules with Ŝ (phase 3)
├── prune_thresholds.py            ← script 10: backward pruning of the conditions of the click rules → T1 (phase 3)
├── grid_thresholds.py             ← script 11: grid search of the final thresholds → C3 (phase 3)
├── search_attenuation.py          ← script 12: Bayesian search of the parameters of the attenuation → C4 (phase 4)
├── src/                           ← importable modules (used by the notebooks and the scripts)
│   ├── algorithm/
│   │   ├── remove_noise.py        ← the algorithm, optimized (constants of C4; only the features of its click rules)
│   │   ├── remove_noise_legacy.py ← the previous version (v4; same code as the Funciones cell of denoise_soundwaveletSWT.ipynb), used by the optimization and the evaluation
│   │   └── summary_plots.py       ← summary figures of one fragment, for both versions (used by denoise_soundwaveletSWT.ipynb)
│   ├── evaluation/
│   │   ├── evaluation.py          ← mixtures, metrics and parallel execution of experiments 1 and 2
│   │   └── evaluation_plots.py    ← plotly result figures of experiments 1 and 2 (copy of the notebook; used by save_figures.py)
│   └── optimization/
│       ├── splits.py              ← loading of the tuning/test split and folds, split of the results into the four sets
│       ├── configs.py             ← configurations baseline, C1, C2, C3 and C4 (constants of remove_noise_legacy; option -c of the scripts)
│       ├── candidates/            ← phase 1
│       │   ├── candidate_score.py    ← metrics of the candidate generation (copy of sections 2 and 4.1 of the notebook)
│       │   └── candidate_search.py   ← protocol of the search of phase 1: search space, constraints, (a)/(b)/b2, choice of C1, folds
│       ├── features/              ← phase 2
│       │   ├── feature_score.py      ← metric of the features (copy of section 5.1 of the notebook)
│       │   └── feature_search.py     ← protocol of the search of phase 2: search space of each group, default + TPE, choice of C2'
│       ├── thresholds/            ← phase 3
│       │   ├── threshold_score.py    ← estimated score Ŝ of a set of click rules (section 6.3), from the candidate table and the full run
│       │   ├── threshold_search.py   ← protocol of the search of phase 3: structure of the rules, search space, start set + TPE
│       │   ├── threshold_importance.py ← importance of each condition, removed condition and 1-SE rule of the backward pruning
│       │   └── threshold_grid.py     ← grid of the final thresholds, best point and region within 1 SE
│       └── attenuation/           ← phase 4
│           ├── attenuation_score.py  ← score S of a run of experiment 1 (section 2 of the notebook) and diagnostics of the attenuation
│           └── attenuation_search.py ← protocol of the search of phase 4: search space, C3 + TPE, choice of C4
└── results/                       ← experiments and their figures (see 📁 Final folder layout)
```

- The notebooks import the modules as a package from `denoising/` (e.g. `from src.algorithm import remove_noise_legacy as rn`), so they must be run with `denoising/` as the working directory.
- They read the fragments of step 4 of the [📊 Dataset pipeline](../dataset/README.md#4️⃣-extract-annotated-respiratory-fragments--get_fragmentspy) (`dataset/dataset/audio/{id}.wav`, 4 kHz), except the evaluation (`evaluation_denoise.ipynb`, but its *Example*), which reads `denoising/audio/`, so the experiments can be reproduced without regenerating the dataset.

---

## ⚙️ Quickstart

The algorithm is [src/algorithm/remove_noise.py](src/algorithm/remove_noise.py) and its summary figures [src/algorithm/summary_plots.py](src/algorithm/summary_plots.py). From `denoising/`:

```python
import soundfile as sf

from src.algorithm import remove_noise as rn
from src.algorithm.summary_plots import summary_plots

signal, fs = sf.read(rf"..\dataset\dataset\audio\{file}.wav")  # file: fragment id

clean = rn.remove_noise(signal, fs)                                 # Filtered signal (same length as signal)
clean, details = rn.remove_noise(signal, fs, return_details=True)   # + intermediate results
stages = rn.generate_candidates(signal, fs)  # Steps 1-4: candidates (stages["candidate_span"]), no classification
stages = rn.generate_features(signal, fs)    # Steps 1-5: candidates and their features (stages["features"])

# Summary figures: they need some constants of the algorithm; save_dir -> also saved as .png
PARAMS = dict(G_FAC=rn.G_FAC, K=rn.K, Z_CLICK=rn.Z_CLICK, Z_TOLERANCE=rn.Z_TOLERANCE, AR_ORDER=rn.AR_ORDER)
summary_plots(signal, fs, details, PARAMS, save_dir="assets", scale=5)
```

- The parameters ([⚙️ Parameters](#️-parameters)) are module constants: set them before calling, e.g. `rn.K = 6` (all of them are read at each call).
- The legacy version is used the same way (`from src.algorithm import remove_noise_legacy as rn`); see [🗄️ Legacy version (v4)](#️-legacy-version-v4) for its constants and the extra `PARAMS` of its summary figures.

---

## 🔁 Algorithm overview

`remove_noise(signal, fs)` works in 7 steps:

| Step | What it does | Output |
|:----:|:-------------|:-------|
| **1** | SWT (`db8`) + split of 3 levels | 10 frequency bands |
| **2** | Reconstruction of each band alone (MRA) | Time-domain signal of each band |
| **3** | Envelope vs. local reference (`K` times) | Detection mask per band |
| **4** | Long events (> 140 ms) are kept | Mask without respiratory/adventitious sounds |
| **5** | Union of the bands → candidate spans, 3 features each | Candidates |
| **6** | 2 click rules + border rule | Click spans |
| **7** | Gain ≈ 0 inside the clicks, sum of the bands | Filtered signal |

- Before step 1, only the first channel is used and its mean is removed; the signal is padded at the end (mirror) up to a multiple of 2⁸ samples, as the SWT requires, and cropped back at the end.
- Steps 1–4 (candidate generation) are `generate_candidates` and steps 1–5 (candidates and their features) `generate_features`, which `remove_noise` calls first. They can be called alone. Step 6 is `find_click_events` and step 7 `attenuate`.
- The constants are those of **C4**, the configuration chosen by the [parameter optimization](PARAMETER_OPTIMIZATION.md) (phases 1–4: candidate generation, features, click rules and attenuation): same output as [remove_noise_legacy.py](src/algorithm/remove_noise_legacy.py) with `C4` (checked on 140 signals: identical), but only the features used by the rules of C3 are computed.

### 1️⃣ Decomposition into 10 bands

1. **SWT** (`db8`) until the approximation is below ~15 Hz (`F_APPROX`): **7 detail levels** at 4 kHz, one octave each.
2. **Band splitting:** levels 3, 4 and 5 (62–500 Hz, `SPLIT_LEVELS`) are split into 2 half-bands with one more SWT step, with the filters dilated to that level (*stationary wavelet packet*).
3. **10 bands**, from high to low frequency. The approximation (< 15 Hz) is discarded.

| Band | D1 | D2 | D3a | D3b | D4a | D4b | D5a | D5b | D6 | D7 |
|:-----|:--:|:--:|:---:|:---:|:---:|:---:|:---:|:---:|:--:|:--:|
| **Frequency (Hz)** | 1000–2000 | 500–1000 | 375–500 | 250–375 | 188–250 | 125–188 | 94–125 | 62–94 | 31–62 | 16–31 |

### 2️⃣ Band signals (MRA)

Each band is reconstructed **alone**, the coefficients of the rest set to 0 (multiresolution analysis, `band_signals`):

- Each band signal is the output of a **zero-phase** filter (analysis + its adjoint): an event appears at the **same instant in every band**.
- By linearity, the sum of the 10 band signals is the original signal (> 15 Hz).
- The following steps work on these band signals, so the filtered signal only changes **where some gain is < 1**.

### 3️⃣ Detection per band

1. **Envelope:** magnitude of the analytic signal (Hilbert), smoothed with a 15.8 ms moving average (`ENV_SMOOTH`).
2. **Local reference:** median of the envelope **36–233 ms at each side** of every sample (`REF_INNER`, `REF_OUTER`); the central ±36 ms are excluded so the event does not raise its own reference. Computed every 5 ms and interpolated (`REF_STEP`).
3. **Detection:** envelope > **`K` = 5.50 × reference** (~15 dB). The mask is widened 8.8 ms (`MASK_DILATION`).

> Very short fragments can have no reference at all: no detection there.

### 4️⃣ Long-event protection

Clicks, crackles and S1/S2 are short; respiratory and adventitious sounds (wheezes, stridor, rhonchi) are long.

- A detected event **longer than 140 ms** (`MAX_EVENT`) is a respiratory/adventitious sound: removed from the mask (kept in the signal).
- Only in the **band where it is detected**: in the low bands, the long filters merge close short impulses into one "long" event, which would otherwise protect them in every band.

### 5️⃣ Candidate features

The time spans where **some band** still has a detection are the **candidates**. Their features (`candidate_features`):

| Feature | Definition |
|:--------|:-----------|
| `bands` | Number of bands with a detection in the span |
| `r_med` | Intensity: median over the detected bands of the maximum of envelope / reference in the span |

`bands` and `r_med` only use the samples of the fragment: the SWT is circular, so the padding added to reach a valid length wraps around to the start of the fragment, and a loud start gives detections in the padding that are not in the signal.
| `z_max` | Maximum **impulsiveness** in the span (±10 ms, `Z_TOLERANCE`): a robust **AR(6)** model of the fragment (Huber M-estimator, IRLS; AR click detector of Godsill & Rayner) predicts each sample, and `z` = \|prediction error\| / local robust scale (108 ms, `Z_WIN`). Respiratory, heart and tonal adventitious sounds are predictable (low `z`); the onset of a click is not |

> The other features of v4 (`r_max`, widths, `misalign`, `isolation`) are not used by the rules of C3, so they are not computed ([🗄️ Legacy version (v4)](#️-legacy-version-v4)).

### 6️⃣ Click rules

A candidate is a **click** (removed) if it meets **all the conditions of any** rule (the rules of C3, [phase 3](PARAMETER_OPTIMIZATION.md#35-final-thresholds)):

| Rule | Target | Conditions |
|:-----|:-------|:-----------|
| **1. Broadband click** | Strong in the bands where it is detected | `bands` ≥ 3 (`MIN_BANDS`) · `r_med` ≥ 12.8 (`R_MED`) |
| **2. Impulsive click** | Not predicted by the AR model | `z_max` ≥ 6.92 (`Z_CLICK`) |

- **Border rule:** a candidate closer than 10 ms to a border (`EDGE_CLICK`) is only a click if also `z_max` > 6.92 (`Z_EDGE` = `Z_CLICK`): its real duration is unknown (e.g. an adventitious sound cut by the annotation), so at a border only the impulsive clicks (rule 2) are removed, and a broadband click (rule 1) must be impulsive as well.
- All the other candidates (heart sounds, bursts of adventitious sounds, breathing, …) are **kept**.

> Crackles are removed on purpose: the target classes are the continuous adventitious sounds (in SPRSound this also removes the crackle part of `Wheeze+Crackle`, see [dataset step 7](../dataset/README.md#7️⃣-filter-fragments-by-label-and-duration--filter_datasetpy)).

### 7️⃣ Attenuation and reconstruction

1. **Where:** inside each click span, only the samples **detected in each band** (after the protection): a protected long event is never attenuated, not even under a click.
2. **Reference:** the **immediate background**, median envelope in the 454 ms before and after the click (`LOCAL_BG`), if lower than the 36–233 ms reference (which can include a nearby loud sound).
3. **Gain:** min(1, `G_FAC` · reference / envelope), with **`G_FAC` = 0.015**; 1 everywhere else. Smoothed 16.5 ms (`GAIN_SMOOTH`): an abrupt step leaves audible tics.
4. **Reconstruction:** Σ (gain × band signal) over the 10 bands: same length as the input, without the < 15 Hz component.

> `K` decides **where** to act, `G_FAC` **how much**: with `G_FAC` ≈ 0 the detections of the clicks are **removed**, not attenuated (the optimization chose it: $S$ = 0.9259 vs 0.9151 with the attenuation of v4, `G_FAC` = 1.5, [phase 4](PARAMETER_OPTIMIZATION.md#4️⃣-phase-4--attenuation)). `G_FAC` = 1 would leave the event at the background median, 1.5 approximately at the respiratory sound level.

### ⚙️ Parameters

Values of **C4**, chosen by the [parameter optimization](PARAMETER_OPTIMIZATION.md) (the phase of each group; the constants keep all their digits, rounded here). The constants without a phase keep the value of v4.

| Group | Parameter | Value | Role |
|:------|:----------|:------|:-----|
| Decomposition (1) | `WAVELET` / `F_APPROX` | `db8` / 15 Hz | Wavelet and lower limit of the decomposition |
| | `SPLIT_LEVELS` | [3, 4, 5] | Levels split into 2 half-bands |
| Detection (1) | `K` | 5.50 | Detection threshold (times the reference) |
| | `REF_INNER` / `REF_OUTER` | 36 / 233 ms | Reference window at each side of the sample |
| | `REF_STEP` | 5 ms | Reference computed every 5 ms and interpolated (`None` → every sample) |
| | `ENV_SMOOTH` / `MASK_DILATION` | 15.8 / 8.8 ms | Envelope smoothing / mask widening |
| Protection | `MAX_EVENT` | 0.14 s | Longer events are kept, in their band |
| Impulsiveness (2) | `AR_ORDER` / `HUBER_C` / `HUBER_ITER` | 6 / 1.345 / 10 | Robust AR model |
| | `Z_WIN` / `Z_STEP` / `Z_TOLERANCE` | 108 / 5 / 10 ms | Local scale of the prediction error; tolerance around the span |
| Rule 1 (3) | `MIN_BANDS` / `R_MED` | 3 / 12.8 | Broadband click |
| Rule 2 (3) | `Z_CLICK` | 6.92 | Impulsive click |
| Border | `EDGE_CLICK` / `Z_EDGE` | 10 ms / 6.92 (= `Z_CLICK`) | Border candidates also need `z_max` > `Z_EDGE` (not optimized: 20 during the optimization) |
| Attenuation (4) | `G_FAC` | 0.015 | Attenuation level (times the reference) |
| | `LOCAL_BG` / `GAIN_SMOOTH` | 454 / 16.5 ms | Immediate background / gain smoothing |

### ⚠️ Known limitations

- A click **inside a long sound** (e.g. within a stridor) is protected by step 4.
- **Weak** clicks (little above their band background and predictable by the AR model) are missed.
- Transients at the **borders** are only removed if they are impulsive (`z_max` > `Z_EDGE` = `Z_CLICK`): a broadband but predictable transient at a border is kept.
- `G_FAC` ≈ 0 removes the signal under the strong artifacts too (a gap), and the output is **not idempotent**: a second pass finds clicks in 20–32 % of the mixtures of experiment 2 (v4: 3–9 %; [5.3](PARAMETER_OPTIMIZATION.md#53-evaluation-experiments)). The filter is meant to be applied once.
- The parameters were optimized on synthetic mixtures (artifacts added to clean signals, [evaluation](#evaluation_denoiseipynb--evaluation-of-the-algorithm)).

### 🗄️ Legacy version (v4)

[remove_noise_legacy.py](src/algorithm/remove_noise_legacy.py) is the version before the optimization (v4, thresholds **selected by eye** on real fragments), with **every feature and rule of v4** and every constant configurable. It is the version used by the [parameter optimization](PARAMETER_OPTIMIZATION.md) and the evaluation: the configurations `baseline` (its default constants) and `C1`–`C4` of [configs.py](src/optimization/configs.py) (option `-c` of the [scripts](#️-scripts)) are sets of its constants. Same steps as above, with these differences:

- **Steps 1 and 3:** `db4`; `K` = 5, reference 0.1–0.4 s, `ENV_SMOOTH` = 4 ms, `MASK_DILATION` = 15 ms.
- **Step 4:** a long event can also protect the neighbouring bands (`PROTECT_LEVELS`, default 0), and the events at the borders can be protected (`EDGE`, default 0: disabled), with a margin (`PROTECT_MARGIN`).
- **Step 5:** 8 features (the 3 above, with an AR(20) model and `Z_WIN` = 0.1 s, and the next ones).
- **Step 6:** 4 click rules (or those of `RULES`).
- **Step 7:** `G_FAC` = 1.5 (attenuation down to about the respiratory sound level), `LOCAL_BG` = 50 ms, `GAIN_SMOOTH` = 5 ms.
- The arguments `levels` (bands to process), `max_event` and `split_levels` (default values: `MAX_EVENT` and `SPLIT_LEVELS`, ⚠️ fixed when the module is imported: change them as arguments, e.g. `rn.remove_noise(signal, fs, max_event=0.2)`).

**Features of v4** (besides `bands`, `r_med` and `z_max`):

| Feature | Definition |
|:--------|:-----------|
| `r_max` | Intensity: maximum of envelope / reference over all the bands in the span |
| `width_med` / `width_max` | **Effective width**, median / maximum over the detected bands (`effective_width`): area / height of the band envelope above a floor (the larger of 2 × the median reference, `BG_FACTOR`, and the peak − 20 dB, `WIDTH_FLOOR_DB`), scaled to the FWHM of a Gaussian, measured on the span extended 2 FWHM of the band at each side (`EXTEND`). Unlike the time above the threshold, it does not grow with the intensity; it includes the time resolution of each band |
| `misalign` | Alignment of the band peaks: median over the detected bands of \|t_peak − t_ref\| / FWHM (t_ref: median of the peak times). A click is a singularity, aligned across scales (≈ 0); a respiratory or adventitious sound builds up and decays at different times in each band (~0.3–1) |
| `isolation` | Peak of the full-band envelope in the span / the larger of its medians in the **0.1 s before and after** (`ISO_WIN`). The onset of a wheeze or stridor only stands out over what comes before; a click or crackle stands out over **both** sides |

> **FWHM:** time resolution of each band, the Full Width at Half Maximum of the envelope of its response to a unit impulse (`band_resolution`): the narrowest an event can look in that band. With `db4`: 4.0, 4.0, 6.0, 7.5, 11.0, 13.5, 21.5, 27.0, 27.0 and 53.5 ms (D1 to D7).

**Click rules of v4** (`RULES = None`):

| Rule | Target | Conditions |
|:-----|:-------|:-----------|
| **1. Broadband click** | Strong, narrow click in most bands | `bands` ≥ 6 · `r_med` ≥ 8 · `width_med` ≤ 30 ms |
| **2. Impulsive click** | Very impulsive click, in few bands | `z_max` > 30 · `r_max` > 30 · `width_med` ≤ 70 ms · `isolation` ≥ 5 |
| **3. Isolated transient** | Crackles, even in a single band | `r_max` ≥ 12 · `width_max` ≤ 35 ms · `isolation` ≥ 12 |
| **4. Aligned transient** | Thumps, short scrapes, low-band clicks | `bands` ≥ 4 · `misalign` ≤ 0.3 · `width_med` ≤ 25 ms · `r_med` ≥ 8 · `isolation` ≥ 4 |

- `RULES` sets other rules on the same features, as a dict case → list of conditions (feature, operator, threshold), e.g. those of C3 (rules 1 and 2 of the [click rules](#6️⃣-click-rules) above); the border rule is always applied.
- No single feature worked alone with the thresholds of v4: after the 70–1900 Hz band-pass filter, many clear clicks have a low `z`, and bursts of wheeze, stridor and rhonchi are also broadband.

**Parameters of v4** (default values):

| Group | Parameter | Value | Role |
|:------|:----------|:------|:-----|
| Decomposition | `WAVELET` / `F_APPROX` | `db4` / 15 Hz | Wavelet and lower limit of the decomposition |
| | `SPLIT_LEVELS` | [3, 4, 5] | Levels split into 2 half-bands (`None` → 7 bands) |
| Detection | `K` | 5 | Detection threshold (times the reference) |
| | `REF_INNER` / `REF_OUTER` | 0.1 / 0.4 s | Reference window at each side of the sample |
| | `REF_STEP` | 5 ms | Reference computed every 5 ms and interpolated (`None` → every sample) |
| | `ENV_SMOOTH` / `MASK_DILATION` | 4 / 15 ms | Envelope smoothing / mask widening |
| Protection | `MAX_EVENT` | 0.14 s | Longer events are kept (`None` → no protection) |
| | `PROTECT_LEVELS` | 0 | A long event in band *b* protects bands *b* ± `PROTECT_LEVELS` (`None` → all) |
| | `EDGE` / `PROTECT_MARGIN` | 0 / 0 s | Border protection and widening of the protected zones (disabled) |
| Width | `BG_FACTOR` / `WIDTH_FLOOR_DB` / `EXTEND` | 2 / 20 dB / 2 FWHM | Floor and window of the effective width |
| Rule 1 | `MIN_BANDS` / `R_MED` / `MAX_WIDTH` | 6 / 8 / 30 ms | Broadband click |
| Rule 2 | `Z_CLICK` / `R_CLICK` / `MAX_WIDTH_IMPULSIVE` / `ISOLATION_IMPULSIVE` | 30 / 30 / 70 ms / 5 | Impulsive click |
| Rule 3 | `R_TRANSIENT` / `MAX_WIDTH_TRANSIENT` / `ISOLATION` / `ISO_WIN` | 12 / 35 ms / 12 / 0.1 s | Isolated transient |
| Rule 4 | `MIN_BANDS_FEW` / `MAX_MISALIGN` / `MAX_WIDTH_ALIGNED` / `R_MED_ALIGNED` / `ISOLATION_ALIGNED` | 4 / 0.3 / 25 ms / 8 / 4 | Aligned transient |
| Border | `EDGE_CLICK` / `Z_EDGE` | 10 ms / 20 | Border candidates also need `z_max` > `Z_EDGE` |
| Rules | `RULES` | `None` | Click rules: `None` → rules 1–4 with the constants above; otherwise case → conditions (e.g. C3) |
| Impulsiveness | `AR_ORDER` / `HUBER_C` / `HUBER_ITER` | 20 / 1.345 / 10 | Robust AR model |
| | `Z_WIN` / `Z_STEP` / `Z_TOLERANCE` | 0.1 s / 5 ms / 10 ms | Local scale of the prediction error; tolerance around the span |
| Attenuation | `G_FAC` | 1.5 | Attenuation level (times the reference) |
| | `LOCAL_BG` / `GAIN_SMOOTH` | 50 / 5 ms | Immediate background / gain smoothing |

Summary figures of v4: the same as those of [summary_plots.py](#-summary-figures--summary_plotspy), plus `isolation` and `misalign`, with the constants of these features in `PARAMS`:

```python
from src.algorithm import remove_noise_legacy as rn

clean, details = rn.remove_noise(signal, fs, return_details=True)
PARAMS = dict(G_FAC=rn.G_FAC, K=rn.K, Z_CLICK=rn.Z_CLICK, Z_TOLERANCE=rn.Z_TOLERANCE, AR_ORDER=rn.AR_ORDER,
              ISO_WIN=rn.ISO_WIN, ISOLATION=rn.ISOLATION, ISOLATION_IMPULSIVE=rn.ISOLATION_IMPULSIVE,
              ISOLATION_ALIGNED=rn.ISOLATION_ALIGNED, MAX_MISALIGN=rn.MAX_MISALIGN)
summary_plots(signal, fs, details, PARAMS)
```

---

## 🖼️ Example

Summary figures of the filter applied to a fragment ([📈 Summary figures](#-summary-figures--summary_plotspy)): first the current version (C4, [denoise_soundwaveletSWT_C4.ipynb](#denoise_soundwaveletswt_c4ipynb--transient-removal-filter-current-version-c4)), then the legacy version (v4, [denoise_soundwaveletSWT.ipynb](#denoise_soundwaveletswtipynb--transient-removal-filter)). **Red** spans: clicks (removed or attenuated); **green**: candidates that are not clicks (kept).

### Current version (C4)

Summary figures of the filter applied to an example fragment.

**Decomposition summary:** original signal; one row per band with the band signal (gray), filtered (green), envelope (blue), threshold `K` × reference (red), gain and removed component; filtered signal and removed component. With `G_FAC` ≈ 0 the gain drops to ~0 inside the detections of the clicks.

![Decomposition summary (C4)](assets/example_C4/decomposition_summary.png)

**Detection map:** original and filtered signal with the candidates; envelope / reference (dB) of each band in time, with the detections (red: removed, green: kept, orange: protected long event; dashed blue: `K`).

![Detection map (C4)](assets/example_C4/detection_map.png)

**Impulsiveness:** robust AR(6) model (signal vs. prediction, prediction error and local scale, Huber weights, `z` with the `z_max` of each candidate and `Z_CLICK` = 6.92); PSD of signal, prediction and error, frequency response and poles of the model.

![Impulsiveness (C4)](assets/example_C4/impulsiveness.png)

**Click classification:** every condition of the 2 rules and of the border rule for each candidate (✓/✗, value and threshold; green: rule met).

![Click classification (C4)](assets/example_C4/click_criteria.png)

**Noise removal:** original (> 15 Hz), filtered and residual, each with its spectrogram (50–1050 Hz, as the RTFs; the residual normalized to the maximum of the original).

![Noise removal (C4)](assets/example_C4/noise_removal.png)

**Effect in frequency:** original vs. filtered and residual, PSD of the three and attenuation (dB), and removed energy per band (% of its energy).

![Effect in frequency (C4)](assets/example_C4/frequency_response.png)

### Legacy version (v4)

Fragment `9728`, with the default constants (`baseline`: AR(20), 4 click rules, `G_FAC` = 1.5). Figures in `assets/`; those of `isolation` and `misalign` only exist for this version.

**Decomposition summary:** original signal; one row per band with the band signal (gray), filtered (green), envelope (blue), threshold `K` × reference (red), gain and removed component; filtered signal and removed component.

![Decomposition summary](assets/decomposition_summary.png)

**Detection map:** original and filtered signal with the candidates; envelope / reference (dB) of each band in time, with the detections (red: attenuated, green: kept, orange: protected long event; dashed blue: `K`).

![Detection map](assets/detection_map.png)

**Impulsiveness:** robust AR(20) model (signal vs. prediction, prediction error and local scale, Huber weights, `z` with the `z_max` of each candidate and `Z_CLICK`); PSD of signal, prediction and error, frequency response and poles of the model.

![Impulsiveness](assets/impulsiveness.png)

**Isolation:** full-band envelope, the windows before and after each candidate with their medians, and its `isolation` with the thresholds of rules 2, 3 and 4.

![Isolation](assets/isolation.png)

**Misalign:** normalized envelope of each band with its peak in each candidate, `misalign` of each candidate and deviation of each peak from t_ref (±0.3 FWHM). The clicks have their peaks aligned in almost every band.

![Misalign](assets/misalign.png)

**Click classification:** every condition of every rule for each candidate (✓/✗, value and threshold; green: rule met).

![Click classification](assets/click_criteria.png)

**Noise removal:** original (> 15 Hz), filtered and residual, each with its spectrogram (50–1050 Hz, as the RTFs; the residual normalized to the maximum of the original).

![Noise removal](assets/noise_removal.png)

**Effect in frequency:** original vs. filtered and residual, PSD of the three and attenuation (dB), and removed energy per band (% of its energy).

![Effect in frequency](assets/frequency_response.png)

---

## ▶️ Scripts

Terminal versions of the heavy parts of the notebooks (e.g. for the HPC), **in order of execution**. All of them run from any folder (e.g. the repository root) and, except steps 9–11 (single process), accept `-p, --processes` (worker processes; default: one per CPU core).

| Step | Script | Notebook (sections) | Requires | Output |
|:----:|:-------|:--------------------|:---------|:-------|
| **1** | `run_experiment.py` | evaluation (4, 5.1, 6.1); optimization (5.6, `C2`; 6.7, `C3`; 8.1, `C4`) | `audio/`; 6 (`C1`); 8 (`C2`); 11 (`C3`); 12 (`C4`) | `results/experiments/<config>/experiment_{1,2}.csv` |
| **2** | `save_figures.py` | evaluation (5.4, 6.4) | step 1 (same configuration) | `results/figures/<config>/experiment_{1,2}/` |
| **3** | `get_splits.py` | optimization (3.1) | — | `splits/` |
| **4** | `get_candidates.py` | optimization (4.1–4.2) | steps 1, 3 | `results/optimization/candidates/<name>/` |
| **5** | `screen_candidates.py` | optimization (4.3) | steps 1, 3 | `results/optimization/candidates/screening/` |
| **6** | `search_candidates.py` | optimization (4.4–4.5) | steps 1, 3, 4 (`baseline/tune.csv`) | `results/optimization/candidates/search/` |
| **7** | `get_features.py` | optimization (5.1–5.5) | steps 1, 3; 6 (`C1`); 8 (`C2`) | `results/optimization/features/<config>/` |
| **8** | `search_features.py` | optimization (5.2.2–5.4.2) | steps 3, 6, 7 (`C1/tune.csv`) | `results/optimization/features/search/<group>/` |
| **9** | `search_thresholds.py` | optimization (6.3) | steps 1 (`C2`), 3, 7 (`C2/tune.csv`) | `results/optimization/thresholds/` |
| **10** | `prune_thresholds.py` | optimization (6.5) | as step 9 | `results/optimization/thresholds/pruning/` |
| **11** | `grid_thresholds.py` | optimization (6.6) | as step 9; 10 (T1, comparison) | `results/optimization/thresholds/grid/` |
| **12** | `search_attenuation.py` | optimization (7) | steps 1 (`C3`), 3, 11 | `results/optimization/attenuation/` |

> Some modules are **copies of notebook code**: if the notebook changes, they must also be changed. `run_experiment.py` (constants, signals and mixtures of evaluation 4, 5.1 and 6.1), `evaluation_plots.py` (evaluation 5.4 and 6.4), `candidate_score.py` (optimization 2 and 4.1) and `feature_score.py` (optimization 5.1).

---

### 1️⃣ Evaluation experiments — [run_experiment.py](run_experiment.py)

Rebuilds the mixtures of experiment 1 or 2 of [evaluation_denoise.ipynb](#evaluation_denoiseipynb--evaluation-of-the-algorithm) (`get_mixes_1`, `get_mixes_2`: identical to the notebook) and processes them with `run_experiment` ([evaluation.py](src/evaluation/evaluation.py)), with the constants of the legacy version of the algorithm ([remove_noise_legacy.py](src/algorithm/remove_noise_legacy.py)) of a configuration (`-c`, [configs.py](src/optimization/configs.py); `C4` gives the same output as [remove_noise.py](src/algorithm/remove_noise.py)):

| Configuration (`-c`) | Constants of `remove_noise_legacy` |
|:---------------------|:----------------------------|
| `baseline` (default) | Default constants (the evaluation of the notebook) |
| `C1` | + C1 (`results/optimization/candidates/search/all.json`, step 6) |
| `C2` | + C1 + C2' (`results/optimization/features/search/<group>/all.json`, step 8): full run of phase 2 |
| `C3` | + C1 + C2' + click rules of C3 (`RULES`, from `results/optimization/thresholds/grid/all.json`, step 11): full run of phase 3 |
| `C4` | + C1 + C2' + click rules of C3 + attenuation of C4 (`G_FAC`, `GAIN_SMOOTH`, `LOCAL_BG`, from `results/optimization/attenuation/all.json`, step 12) |

```bash
python denoising/run_experiment.py -e 1        # Experiment 1: single artifact (baseline)
python denoising/run_experiment.py -e 2 -p 4   # Experiment 2: several artifacts + idempotence
python denoising/run_experiment.py -e 1 -c C2  # Experiment 1 with C2 (full run of phase 2, optimization 5.6)
python denoising/run_experiment.py -e 1 -c C3  # Experiment 1 with C3 (full run of phase 3, optimization 6.7)
```

**Generates:** `results/experiments/<config>/experiment_{1,2}.csv` (`baseline`: the **same file** as the notebook; load it with `read_results(experiment_file(1, config))`); overwritten. Steps 4–8 read the mixtures of `baseline/experiment_1.csv`.

---

### 2️⃣ Result figures — [save_figures.py](save_figures.py)

Saves (does not show) the plotly result figures of the experiments ([evaluation_plots.py](src/evaluation/evaluation_plots.py), entry point `save_figures(experiment, config)`), once the `.csv` of the experiment exists with the same configuration (`-c`, as step 1).

```bash
python denoising/save_figures.py                       # Experiments 1 and 2 (baseline)
python denoising/save_figures.py -e 1 -c C2            # -e: only experiment 1 or 2; -c: configuration
python denoising/save_figures.py -e 2 -f idempotence   # -f: only some figures; -s: scale of the .png (default: 5)
```

**Generates:** `results/figures/<config>/experiment_{1,2}/<name>.{png,svg,html}` (plotly.js from the CDN); overwritten. Names: `detection`, `elimination`, `conservation`, `amplitude`, `factor_analysis` (experiment 1); `experiment_comparison` (also reads `experiment_1.csv` of the same configuration), `interaction_artifacts`, `mixture_performance`, `conservation_multiple`, `idempotence` (experiment 2).

---

### 3️⃣ Tuning/test split and folds — [get_splits.py](get_splits.py)

Split of the mixtures of experiment 1 for [parameter_optimization.ipynb](#parameter_optimizationipynb--parameter-optimization) (`StratifiedGroupKFold`, `RANDOM_STATE = 42`): the clean signals grouped by `clean_id` and stratified by label, the artifacts grouped by `art_id` and stratified by duration.

- **Tuning/test:** the first of 4 folds is the test set.
- **Cross-validation:** the tuning clean signals and artifacts are split again into 5 folds, the same way (nested cross-validation of phases 1 and 2).

```bash
python denoising/get_splits.py
```

**Generates:** `splits/clean_split.csv` (`clean_id`, `label`, `set`), `splits/artifact_split.csv` (`art_id`, `art_duration_ms`, `set`), with `set` = `tune` / `test`; `splits/cv_clean_folds.csv` and `splits/cv_artifact_folds.csv` (`fold` = 1–5). Versioned, so the HPC and the notebook use the same split (regenerated identically with the same seed).

---

### 4️⃣ Candidates — [get_candidates.py](get_candidates.py)

Rebuilds each mixture of `baseline/experiment_1.csv` (all the SNR) and its control, generates its candidates (`generate_candidates`, default constants) and computes their metrics against the zone of the artifact (±25 ms, `candidate_metrics`).

```bash
python denoising/get_candidates.py               # All the mixtures of experiment 1
python denoising/get_candidates.py -s tune       # -s: tune, test, new_signals or new_artifacts
python denoising/get_candidates.py -n baseline   # -n: output folder (default: baseline)
```

**Generates:** `results/optimization/candidates/<name>/<set>.csv` (`all.csv` without `-s`), one row per mixture and control (zone metrics NaN in the controls):

- `n_candidates` (candidates of the signal), `n_candidates_out` (that do not touch the zone), `has_candidate` (some touches it).
- `zone_ms` / `overflow_ms`: length of the zone / time of the candidates that touch it outside it.
- `cand_start`, `cand_end`: span of each candidate (JSON lists; read with `read_results`).

`baseline/tune.csv` is required by step 6 (versioned).

---

### 5️⃣ Screening of the candidate generation — [screen_candidates.py](screen_candidates.py)

Each parameter of the candidate generation is varied **alone** (the others at their default value, **bold**), on the tuning set; its candidates are generated with `run_candidates` (step 4, not saved) and scored with `candidate_score` ([candidate_score.py](src/optimization/candidates/candidate_score.py)).

| Parameter | Values |
|:----------|:-------|
| `WAVELET` | db1, db2, **db4**, db6, db8, db10, coif2, coif4 |
| `K` | 1, 3, **5**, 7, 9, 11, 13, 15 |
| `ENV_SMOOTH` | 0, 1, 2, **4**, 8, 16, 32, 64 ms (0 → no smoothing) |
| `MASK_DILATION` | 0, 5, 10, **15**, 20, 25, 30, 40 ms (0 → no widening) |
| `REF_INNER` | 10, 20, 30, 50, 70, **100**, 150, 200 ms |
| `REF_OUTER` | 250, 300, **400**, 500, 600, 700, 800, 900 ms |
| `MAX_EVENT` | 60, 80, 100, 110, 120, 130, **140**, 160 ms |

```bash
python denoising/screen_candidates.py                            # All the parameters, on the tuning set
python denoising/screen_candidates.py --params K MASK_DILATION   # --params: only some; -s: set (default: tune)
```

**Generates:** `results/optimization/candidates/screening/<PARAMETER>.csv`, one row per value: `value`, `default`, metrics (`recall`, `load`, `w_med`), diagnostics (`recall_unweighted`, `recall_w`, `overflow_ms_med`, `load_mix`) and recall per SNR (`recall_-30` … `recall_20`). Rewritten after each value (an interrupted run keeps the values done). Each value is a full run of the tuning set (~26 700 mixtures): 56 runs in total.

---

### 6️⃣ Search of the candidate generation — [search_candidates.py](search_candidates.py)

Bayesian search (Optuna TPE) of phase 1 ([candidate_search.py](src/optimization/candidates/candidate_search.py)) → **C1**:

- **(a) Maximum recall** → recall<sub>max</sub> and its SE (bootstrap grouped by signal and artifact).
- **(b) Minimum load** with recall ≥ recall<sub>max</sub> − SE and median $w_i$ ≥ that of the baseline, starting from the configurations of (a); **safeguard (b2)** if no configuration meets both.
- **C1:** minimum load among the configurations that meet the constraints. `REF_OUTER` is searched from `REF_INNER` + `MAX_EVENT` (constraint met by construction); `MAX_EVENT` is fixed (140 ms).
- **Nested cross-validation:** each of the 5 folds runs the protocol on its training mixtures (~64 % of the tuning set) and evaluates its C1 and the baseline on its validation mixtures; the run `all` repeats it on the whole tuning set (final C1).

```bash
python denoising/search_candidates.py                       # The 5 folds and the whole tuning set
python denoising/search_candidates.py --runs 1              # --runs: folds 1-5 and/or all (one job per run)
python denoising/search_candidates.py --trials-a 100 --trials-b 100 -p 64
```

**Generates:** `results/optimization/candidates/search/`: `<run>_trials.csv` (one row per configuration: search, parameters, metrics, feasible), `<run>.json` (constraints, C1 and its metrics and those of the baseline, training and validation), `summary.csv` (one row per finished run), `<runs>.log` (same messages as the terminal) and `<run>.db` (Optuna studies: an interrupted run resumes; a run with its `.json` is skipped). About 200 configurations per run.

---

### 7️⃣ Features of the candidates — [get_features.py](get_features.py)

Rebuilds each mixture of `baseline/experiment_1.csv` and its control, generates its candidates and their features (`generate_features`) and classifies them with the current click rules (`find_click_events`), for a configuration:

| `-c` | Constants of the algorithm |
|:-----|:---------------------------|
| `baseline` (default) | Default values |
| `C1` | + C1 (`results/optimization/candidates/search/all.json`) |
| `C2` | + C1 + C2' (run `all` of each group of step 8, `results/optimization/features/search/<group>/all.json`) |
| `C3` | + C1 + C2' + click rules of C3 (step 11): the candidates and features of C2, only the classification changes |
| `C4` | + attenuation of C4 (step 12): the same as `C3` (the attenuation does not change the candidates nor the rules) |

The baselines of phase 2 are `baseline` and `C1` (default parameters of the features, with the candidates of each one).

```bash
python denoising/get_features.py -c baseline -s tune   # Baselines of phase 2
python denoising/get_features.py -c C1 -s tune         # -s: as step 4
```

**Generates:** `results/optimization/features/<config>/<set>.csv`, **one row per candidate** (a mixture without candidates has no row):

- Identification of the mixture (as step 4) and `n_positions` ($N_{a,c}$: mixtures of its cell, weights of the metric).
- `cand`, `start`, `end`: index of the candidate in the mixture and its span (samples).
- `touches_zone`: it touches the zone of the artifact (±25 ms; empty in the controls).
- Features (`bands`, `r_med`, `r_max`, `z_max`, `isolation`, `width_med`, `width_max`, `misalign`, `at_border`), each rule (`rule_<name>`; empty for the rules that the configuration does not have) and `is_click`.

---

### 8️⃣ Search of the features — [search_features.py](search_features.py)

Bayesian search (Optuna TPE) of the parameters of **one group of features** ([feature_search.py](src/optimization/features/feature_search.py)), maximizing its metric ([feature_score.py](src/optimization/features/feature_score.py), section 5.1). The candidates are those of C1 and only the features of the group are recomputed (only the mixtures: the controls are not used by the metric).

| Group (`-g`) | Parameters (search range) | Configurations | Recomputed per mixture |
|:-------------|:--------------------------|:--------------:|:-----------------------|
| `width` | `BG_FACTOR` [1, 8] (log), `WIDTH_FLOOR_DB` [6, 40] dB, `EXTEND` [0, 4] FWHM | 60 | Candidate generation + widths (~155 ms) |
| `isolation` | `ISO_WIN` [20, 500] ms (log) | 20 | Envelope + isolation of the spans of C1 (~1 ms) |
| `impulsiveness` | `Z_WIN` [20, 500] ms (log), `AR_ORDER` [1, 40] (integer) | 40 | AR model + `z_max` of the spans of C1 (~30 ms) |

- The first configuration is the default one (baseline); the best one of the run `all` is the **C2'** of the group (read by `get_features.py -c C2`).
- **Nested cross-validation:** the same 5 folds as step 6, plus the run `all`.
- **Time per configuration** (HPC, 64 cores, whole tuning set): ~4 s (isolation), ~33 s (impulsiveness), ~52 s (width: ~52 min per run).

```bash
python denoising/search_features.py -g width                    # -g: width, isolation or impulsiveness
python denoising/search_features.py -g isolation --runs 1       # --runs: folds 1-5 and/or all (one job per run)
python denoising/search_features.py -g width --trials 60 -p 64  # --trials: configurations per run
```

**Generates:** `results/optimization/features/search/<group>/`: `<run>_trials.csv` (one row per configuration: trial, baseline, parameters, metric, sAUC and AUC of each feature), `<run>.json` (C2' of the run and its metric and that of the baseline, training and validation), `summary.csv`, `<runs>.log` and `<run>.db` (resume, as step 6).

> ⚠️ If a run is stopped while it evaluates its **first** configuration (the default one), delete its `<run>.db` before launching it again: otherwise it ends without the baseline.

---

### 9️⃣ Search of the thresholds — [search_thresholds.py](search_thresholds.py)

Bayesian search (Optuna TPE) of the **thresholds of the click rules** ([threshold_search.py](src/optimization/thresholds/threshold_search.py)), maximizing the estimated score $\hat{S}$ ([threshold_score.py](src/optimization/thresholds/threshold_score.py)) without running the filter: detection and false positives recomputed from the candidate table of C2 (step 7) with the new rules, quality of the detected and undetected positions of each cell measured in the full run of C2 (step 1). With the rules of C2, $\hat{S} = S$ exactly (checked at the start of each run).

- **Structure:** the 23 conditions of the prefilter of 6.2 (each range includes the value that switches the condition off); the border rule is fixed (`z_max` > 20). The first set (start set) has the thresholds of C2 where they apply; the best set of the run `all` is **T0**.
- **Nested cross-validation:** the same 5 folds as step 6, plus the run `all`; each fold evaluates its best set, the start set and C2 on its validation mixtures.
- **Time:** ~2 ms per set of thresholds (+ TPE): ~4 min per run of 500 sets, on one core.

```bash
python denoising/search_thresholds.py                     # The 5 folds and the whole tuning set
python denoising/search_thresholds.py --runs 1            # --runs: folds 1-5 and/or all (one job per run)
python denoising/search_thresholds.py --trials 500 --startup 50
```

**Generates:** `results/optimization/thresholds/`: `<run>_trials.csv` (one row per set: trial, start, thresholds `<case>:<feature>` with the widths in s, $\hat{S}$, $\hat{Q}$, $\widehat{FP}$, detection and click candidates), `<run>.json` (best set and $\hat{S}$ of the best set, the start set and C2, training and validation; keys `best`, `start`, `v4`), `summary.csv`, `<runs>.log` and `<run>.db` (resume, as step 6).

---

### 🔟 Backward pruning — [prune_thresholds.py](prune_thresholds.py)

Backward pruning of the conditions of the click rules, from the 23 of step 9 down to one ([threshold_importance.py](src/optimization/thresholds/threshold_importance.py)). Each step:

- **Search** of the thresholds of the current structure, as step 9 (5 folds + all, in memory), starting from the best set of the previous step without the removed condition.
- **Importance** of each condition (ablation, $\Delta\hat{S}$) and **removal** of the one with the highest mean $\Delta\hat{S}$ on validation (`--importance validation`, default; `all`: whole tuning set). A main condition of a case is only removed when it is the last one of its case.
- **Choice** (1-SE rule, paired with the best step **T\***): the step with the fewest conditions within 1 SE of T\* → **T1**.
- **Time:** ~9 s per run of 500 sets: ~15–20 min for the 23 steps, on one core.

```bash
python denoising/prune_thresholds.py                              # --trials 500, --startup 50, --seed 42
python denoising/prune_thresholds.py --importance all             # Removed condition chosen on the whole tuning set
```

**Generates:** `results/optimization/thresholds/pruning/`: `settings.json` (a later execution with other settings stops), `step_<nn>/` (`<run>_trials.csv`, `<run>.json` with the best set, its $\hat{S}$ and the importance of its conditions, `importance.csv`, `step.json`), `pruning.csv` (one row per step: structure, removed condition, $\hat{S}$ of the run all, on training and on validation, differences with C2 and with T\*), `selection.json` (T\* and T1) and `prune.log`. An interrupted execution continues from the last finished run.

---

### 1️⃣1️⃣ Final thresholds — [grid_thresholds.py](grid_thresholds.py)

Grid search of the thresholds of the final structure ([threshold_grid.py](src/optimization/thresholds/threshold_grid.py)): T1 without its (almost) switched off conditions and without the isolated and aligned transients, i.e. broadband click (`bands` ≥, `r_med` ≥) or impulsive click (`z_max` ≥), plus the fixed border rule.

- **Grid:** `bands` 1–10 × 100 values of `r_med` and of `z_max` (log scale); $\hat{S}$ of every point (~0.8 ms per point).
- **Choice:** the best point; the one of the run `all` is **C3** (read by `configs.py`, configuration `C3`).
- **Region within 1 SE** of the best point (paired, bootstrap grouped by signal and artifact): diagnostic of the flatness of the optimum.
- **Nested cross-validation:** each fold evaluates its best point, C2 and T1 on its validation mixtures. ~1.5 min per run, on one core.

```bash
python denoising/grid_thresholds.py                    # The 5 folds and the whole tuning set
python denoising/grid_thresholds.py --runs all         # --runs, --points 100, --boot 500, --seed 42
```

**Generates:** `results/optimization/thresholds/grid/`: `<run>_grid.csv.gz` (one row per point: thresholds, $\hat{S}$, $\hat{Q}$, $\widehat{FP}$, detection, click candidates, difference with the best point, its SE and `within`), `<run>.json` (best point, `params` in the format of step 9, size of the region, and $\hat{S}$ of the best point, C2 and T1, training and validation), `summary.csv` and `<runs>.log`. A run with its `.json` is skipped.

---

### 1️⃣2️⃣ Search of the attenuation — [search_attenuation.py](search_attenuation.py)

Bayesian search (Optuna TPE) of the parameters of the attenuation ([attenuation_search.py](src/optimization/attenuation/attenuation_search.py)), maximizing the score $S$ ([attenuation_score.py](src/optimization/attenuation/attenuation_score.py)) with the rest of the constants of C3. Each configuration is a **run of experiment 1** on the training mixtures of the run and their controls (`remove_noise` + metrics of each mixture, as step 1, in parallel, without saving them). The attenuation does not change the detection nor the false positives.

| Parameter | C3 | Search range |
|:----------|:--:|:------------:|
| `G_FAC` | 1.5 | [0, 5] |
| `GAIN_SMOOTH` | 5 ms | [0, 50] ms |
| `LOCAL_BG` | 50 ms | [0, 500] ms |

- **Search:** 100 configurations per run (linear scales); the first one is the attenuation of C3 (its $S$ must be that of the full run of C3, step 1: otherwise, a warning in the log), and 10 configurations before TPE starts. The best one of the run `all` is **C4** (read by `configs.py`, configuration `C4`).
- **Nested cross-validation:** the same 5 folds as step 6, plus the run `all`; each fold evaluates its best configuration on its validation mixtures (C3: scores of its full run).
- **Time:** ~0.19 s per mixture and core: ~82 CPU-min per configuration on the whole tuning set (~1.5 min with 64 cores), so ~2.5 h for the run `all` and ~1.6 h per fold; better one job per run.

```bash
python denoising/search_attenuation.py                          # The 5 folds and the whole tuning set
python denoising/search_attenuation.py --runs all -p 64         # --runs: folds 1-5 and/or all (one job per run)
python denoising/search_attenuation.py --trials 100 --startup 10 --seed 42
```

**Generates:** `results/optimization/attenuation/`: `<run>_trials.csv` (one row per configuration: trial, C3, parameters, $S$, $Q$, $FP$, detection, $Q_s$ at each SNR `Q_<s>`, median local RMS error of the detected artifacts at each SNR `err_loc_<s>`, median NMSE of the mixtures with false positives `nmse_false` and of the controls `nmse_controls`), `<run>.json` (C4 of the run and the scores of the best configuration and of C3, training and validation), `summary.csv`, `<runs>.log` and `<run>.db` (resume, as step 6).

> ⚠️ As step 8: if a run is stopped while it evaluates its **first** configuration (that of C3), delete its `<run>.db` before launching it again.

---

## 📁 Final folder layout

After running the scripts, the outputs are (compare with [📂 Repository layout](#-repository-layout)):

```
denoising/
├── splits/                          ← step 3
│   ├── clean_split.csv                      # clean_id, label, set (tune / test)
│   ├── artifact_split.csv                   # art_id, art_duration_ms, set (tune / test)
│   ├── cv_clean_folds.csv                   # clean_id, label, fold (1-5) of the tuning clean signals
│   └── cv_artifact_folds.csv                # art_id, art_duration_ms, fold (1-5) of the tuning artifacts
└── results/
    ├── experiments/<config>/        ← step 1: experiment_1.csv, experiment_2.csv (baseline, C2, C3, C4)
    ├── figures/
    │   ├── <config>/                ← step 2: experiment_{1,2}/<name>.{png,svg,html}
    │   └── optimization/            ← parameter_optimization.ipynb: <NN>_<name>.{png,svg,html} (the .png also in assets/)
    └── optimization/
        ├── candidates/
        │   ├── <name>/<set>.csv     ← step 4: one row per mixture (metrics of its candidates)
        │   ├── screening/           ← step 5: <PARAMETER>.csv, one row per value
        │   └── search/              ← step 6: <run>.db, <run>_trials.csv, <run>.json, <runs>.log, summary.csv
        ├── features/
        │   ├── <config>/<set>.csv   ← step 7: one row per candidate (span, touches_zone, features, rules)
        │   └── search/<group>/      ← step 8: <run>.db, <run>_trials.csv, <run>.json, <runs>.log, summary.csv
        ├── thresholds/              ← step 9: <run>.db, <run>_trials.csv, <run>.json, <runs>.log, summary.csv
        │   ├── pruning/             ← step 10: settings.json, step_<nn>/, pruning.csv, selection.json, prune.log
        │   └── grid/                ← step 11: <run>_grid.csv.gz, <run>.json, <runs>.log, summary.csv
        └── attenuation/             ← step 12: <run>.db, <run>_trials.csv, <run>.json, <runs>.log, summary.csv
```

Every `.csv`, `.csv.gz` and `.json` is versioned (each `experiment_2.csv` with git LFS): among others, `splits/` (the HPC and the notebook must use the same split and folds) and `candidates/baseline/tune.csv` (required by step 6). Not versioned: the `.db` (only to resume a run) and `.log` of the searches.

---

## 📓 Notebooks

Development and documentation tools: running them does not modify the dataset pipeline outputs. From `denoising/`, open the notebook and run all cells in order (after editing, restart the kernel). The fragments must exist in `dataset/dataset/audio/` (step 4 of the dataset pipeline); the experiments of the evaluation only need `denoising/audio/`.

### [denoise_soundwaveletSWT.ipynb](denoise_soundwaveletSWT.ipynb) — Transient removal filter

1. **Código original:** Python version of `soundwaveletSWT.m` (heart sound attenuator), with the variable names of the MATLAB code for a line-by-line comparison.
2. **Adaptación al proyecto:** changes with respect to the original (in Spanish).
3. **Funciones:** the legacy version of the algorithm (v4, same code as [remove_noise_legacy.py](src/algorithm/remove_noise_legacy.py)), with all the parameters as constants at the top.
4. **Visualización + Ejemplo:** runs the filter on an example fragment (`9728`) and shows the 8 summary figures ([summary_plots.py](#-summary-figures--summary_plotspy)), saved as `.png` in `assets/` ([🖼️ Example](#️-example)).

### [denoise_soundwaveletSWT_C4.ipynb](denoise_soundwaveletSWT_C4.ipynb) — Transient removal filter, current version (C4)

Same structure as [denoise_soundwaveletSWT.ipynb](#denoise_soundwaveletswtipynb--transient-removal-filter), in English, with the current version of the algorithm:

1. **Original code:** the same cell (Python version of `soundwaveletSWT.m`).
2. **Adaptation to the project:** changes with respect to the original, with the parameters, features and rules of C4.
3. **Functions:** the current version of the algorithm (same code as [remove_noise.py](src/algorithm/remove_noise.py)), with all the parameters as constants at the top.
4. **Visualization + Example:** runs the filter on an example fragment and shows its 6 summary figures (without `isolation` and `misalign`), saved as `.png` in `assets/example_C4/`.

### [denoise_summary_plots.ipynb](denoise_summary_plots.ipynb) — Development of the summary figures

Where the legacy version (v4) of the algorithm and its figures were developed: the algorithm (same output as **Funciones**), the fragment, and one cell per figure (decomposition summary, detection map, impulsiveness, isolation, misalign, click classification, noise removal, effect in frequency). Most are **interactive plotly reproductions** of matplotlib figures (same layout, linked time axes, toggling legends, hover). They were then copied to [summary_plots.py](#-summary-figures--summary_plotspy).

### [evaluation_denoise.ipynb](evaluation_denoise.ipynb) — Evaluation of the algorithm

Artifacts are added to clean signals, where the expected result is known, and the output of the filter is measured. ✅ Both experiments are run and their figures done.

1. **Algorithm:** imported from [remove_noise_legacy.py](src/algorithm/remove_noise_legacy.py) (constants can be changed before an experiment, e.g. `rn.K = 6`; the figures of the notebook are those of its default constants, `baseline`).
2. **Example:** the filter and its summary figures on one fragment.
3. **Selection of signals:**
    - **Clean signals:** 38 fragments (10 `Normal`, 10 `Wheeze`, 10 `Rhonchi`, 8 `Stridor`), 1 per patient, without audible or visible clicks, scrapes or impacts.
    - **Artifacts:** 32 clearly visible transients cut from other fragments, at most 1 per patient, from patients not in the clean set.
4. **Experiment 1 — Insertion of a single artifact:**
    - **Mixtures:** each clean signal × each artifact that fits, at `N_REPS = 5` random positions (≥ 0.1 s from the borders) and local SNR of `SNR_LIST` = −30, −20, −10, −5, 0, 5, 10 and 20 dB (repeated positions dropped); ~60 700 rows. **Control:** each clean signal without artifact (`art_id` = `snr_db` = `"Control"`).
    - **Descriptors** (`insert_artifact`): duration of the artifact, local relative power of the clean signal around it (±25 ms) and global SNR.
    - **Metrics** (`metrics`, reference: clean signal > 15 Hz): *detection* (click in the artifact zone ±25 ms) and false clicks; *elimination*: SNR in / out, ΔSNR and `attenuated` (ΔSNR ≥ 3 dB); *conservation*: NMSE out of the zone; *amplitude*: error (%) of the maximum and mean moving RMS (30 ms), local and global, before and after the filter.
    - **Execution:** `run_experiment` (parallel, `multiprocessing`) → `results/experiments/baseline/experiment_1.csv` (also [script 1](#1️⃣-evaluation-experiments--run_experimentpy)).
5. **Experiment 2 — Insertion of several artifacts:** close artifacts, masking and idempotence.
    - **Layouts:** for each clean signal, `N_GROUPS = 20` random triplets of artifacts, placed one after another with an edge-to-edge gap of `GAP_LIST` = 25, 50, 100, 300 and 500 ms at a random position.
    - **Paired subsets:** every non-empty subset of each layout (3 singles, 3 pairs and the triplet) at **the same positions** (`group_id`, `subset`): each artifact is compared alone and accompanied, everything else equal.
    - **SNR conditions:** *equal* (all the artifacts at the same SNR of `SNR_LIST`) and *unequal* (masking: one strong at −20 dB, `is_strong`, and weak ones at −10, −5 and 0 dB). Duplicated mixtures are kept once. Controls as in experiment 1.
    - **Mixtures** (`insert_artifacts`): each artifact scaled with respect to the **clean** signal (independent of the others).
    - **Metrics** (`metrics_multi`): zones ±25 ms cut at the midpoint of the gap when they overlap (`artifact_zones`); *per artifact*: detection, `merged` (its click also touches another zone), SNR in / out (with that artifact alone), ΔSNR, `attenuated`, local amplitude errors; *per mixture*: detected artifacts (`n_detected`, `all_detected`), false clicks, NMSE out of the zones and **between** consecutive artifacts, global errors and global SNR.
    - **Idempotence:** every mixture is processed twice, f(f(x)): clicks of the second pass (`n_clicks_pass2`, in the zones), its change (`idem_nmse_db`), the metrics recomputed after the second pass (suffix `_pass2`), artifacts detected in either pass (`_any`) and global SNR before / after each pass (`snr_glob_*`).
    - **Execution:** `run_experiment(..., worker=process_mixture_multi)` → `results/experiments/baseline/experiment_2.csv` (tuples saved as JSON lists; `read_results` reads them back).
6. **Results:** each figure is a function of the results table; the notebook saves it as `assets/exp{1,2}_<name>.png` (below) and [script 2](#2️⃣-result-figures--save_figurespy) saves its plotly version. The figures below are those of the baseline; those of C4 are in [8.3. Evaluation](#parameter_optimizationipynb--parameter-optimization) of the parameter optimization and are compared with them in [5.3 Evaluation experiments](PARAMETER_OPTIMIZATION.md#53-evaluation-experiments).

**Experiment 1**

`plot_detection` — (A) detection rate vs SNR per artifact and global, (B) by class of the clean signal, (C) false positives vs SNR and in the controls, (D) SNR at 50 % detection per artifact (95 % CI, bootstrap over the clean signals).

![Detection](assets/exp1_detection.png)

`plot_elimination` — (A) SNR out vs SNR in of the detected artifacts, attenuated or not, (B) ΔSNR per SNR (violins), (C) attenuated rate and detection rate vs SNR, (D) net SNR improvement (all mixtures and only detected ones), (E) by class of the clean signal.

![Elimination](assets/exp1_elimination.png)

`plot_conservation` — (A) NMSE out of the zone vs SNR and in the controls, (B) vs number of false positives, (C, D) the same by class, (E) cumulative distribution of the NMSE (references at 1 % and 0.01 % of the signal power).

![Conservation](assets/exp1_conservation.png)

`plot_amplitude` — RMS error (%) before / after the filter vs SNR (median ± IQR): maximum / mean RMS, local / global (with the controls), each with a zoom of −7 to 22 dB.

![Amplitude](assets/exp1_amplitude.png)

`plot_factor_analysis` — (A) detection and (B) ΔSNR per artifact and SNR (heatmaps), (C) SNR at 50 % vs duration, (D, F) detection and ΔSNR vs local power of the clean signal, (E) local power vs global SNR of detected / not detected, (G) global RMS peak error vs global SNR, (H) ΔSNR vs NMSE out of the zone.

![Factor analysis](assets/exp1_factor_analysis.png)

**Experiment 2**

`plot_experiment_comparison` — equal condition per number of artifacts, with experiment 1 as reference and the paired difference below each panel: (A) detection rate with merged ones, (B) own detection (and borrowed), (C) SNR at 50 % (total and own, 95 % CI), (D) ΔSNR of the detected, (E) local RMS error after the filter, (F) attenuated rate among the detected.

![Experiment 2 vs experiment 1](assets/exp2_experiment_comparison.png)

`plot_interaction_artifacts` — accompanied − alone: (A) change of detection (total and own) vs gap, for pairs and triplets, and (B) merged rate vs gap, with the characteristic distances of the algorithm (2·`TOL`, `REF_INNER`, `REF_OUTER`); (C) change of detection and (D) of ΔSNR per gap and SNR (heatmaps); (E) masking: detection of a weak artifact next to the strong one; (F) ΔSNR alone / merged / not merged, with the NMSE between the two artifacts.

![Interaction between artifacts](assets/exp2_interaction_artifacts.png)

`plot_mixture_performance` — per number of artifacts: (A) detected artifacts per mixture vs SNR (stacked), (B) rate of mixtures with all detected, with the rate expected without interaction, (C) global RMS peak error vs global SNR, (D) all-detected rate vs global SNR.

![Mixture-level performance](assets/exp2_mixture_performance.png)

`plot_conservation_multiple` — (A) cumulative distribution of the NMSE out of the zones per number of artifacts and controls, (B) with / without merged artifacts, (C) NMSE vs SNR, (D) false positives vs SNR (controls at the right of the SNR axis).

![Conservation with several artifacts](assets/exp2_conservation_multiple.png)

`plot_idempotence` — second pass: (A) mixtures with clicks in the second pass (in / out of the zones), (B) cumulative distribution of the NMSE between both passes, (C, D) the same vs SNR, (E) artifacts detected after one and after one or two passes (recovered ones below), (F) extra attenuation of the second pass.

![Idempotence](assets/exp2_idempotence.png)

### [parameter_optimization.ipynb](parameter_optimization.ipynb) — Parameter optimization

Optimization of the parameters of the algorithm, following [PARAMETER_OPTIMIZATION.md](PARAMETER_OPTIMIZATION.md), on mixtures like those of experiment 1.

Each figure is saved by its cell (`save_figure`, imports cell) as `results/figures/optimization/<NN>_<name>.{png,svg,html}`, numbered in the order of the notebook (list `FIGURES`), and its `.png` is copied to `assets/optimization_<NN>_<name>.png` (below). The figures with a matplotlib and a plotly version are saved once (plotly); the univariate analysis (6.2) only has a matplotlib version: its `.html` contains the `.svg`.

1. **Import libraries** and saving of the figures.
2. **Score definition:** per-artifact quality $q$, global quality $Q$, false positives $FP$ and score $S = Q - \lambda \cdot FP$, averaged first over the positions of each cell (SNR, artifact, clean signal).
3. **Phase 0 — Preparation:**
    - **3.1. Tuning/test split** ([script 3](#3️⃣-tuningtest-split-and-folds--get_splitspy)): the four sets of `experiment_1.csv`.
    - **3.2. Penalty λ:** masking SNR $s^* \approx -7.8$ dB → $\lambda = \Delta q_{s^*} = 0.21$ (measured; ideal elimination: $-s^*/30 = 0.26$).
    - **3.3. Baseline:** $S = 0.8987$ on the tuning set.
4. **Phase 1 — Candidate generation:**
    - **4.1. Metrics:** candidate recall (weighted by the cost of missing an artifact, $c_s = 1 - q(s)$), load and overflow ([script 4](#4️⃣-candidates--get_candidatespy)).
    - **4.2. Baseline:** recall = 0.986, load = 7.4 candidates per control, median $w_i$ = 0.86. About half of the artifact zones already touch a candidate of the clean signal (recall ≈ 0.54 at 20 dB), hence the cost weights.
    - **4.3. Screening** ([script 5](#5️⃣-screening-of-the-candidate-generation--screen_candidatespy)): one row per parameter and one column per metric.

      ![Screening](assets/optimization_01_screening.png)
    - **4.4. Search** ([script 6](#6️⃣-search-of-the-candidate-generation--search_candidatespy)): history of the searches of each run. Every run needed the safeguard.

      ![Search of the candidate generation](assets/optimization_02_candidate_search_history.png)
    - **4.5. Choice:** C1 with its Pareto fronts, nested cross-validation and stability:

      | | `WAVELET` | `K` | `ENV_SMOOTH` | `MASK_DILATION` | `REF_INNER` | `REF_OUTER` | Recall | Load | Median $w_i$ |
      |:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
      | **Baseline** | db4 | 5 | 4 ms | 15 ms | 100 ms | 400 ms | 0.986 | 7.4 | 0.860 |
      | **C1** | db8 | 5.50 | 15.8 ms | 8.8 ms | 36.1 ms | 233.1 ms | 0.993 | 3.3 | 0.876 |

      Validation (C1 − baseline, mean ± SD over the folds): recall +0.010 ± 0.011, load −1.8 ± 2.7, median $w_i$ +0.005 ± 0.025. The C1 of the folds differ (`WAVELET` db6 or db8, `K` 4.1–6.4, `MASK_DILATION` 1.3–22 ms).

      ![Choice of C1](assets/optimization_03_candidate_choice.png)

      ![Nested cross-validation of C1](assets/optimization_04_candidate_cv.png)

      ![Stability of C1](assets/optimization_05_candidate_c1_stability.png)
5. **Phase 2 — Feature definition:**
    - **5.1. Metric:** standardized partial ROC-AUC (McClish) of each feature over all the candidates of the tuning mixtures ([script 7](#7️⃣-features-of-the-candidates--get_featurespy)), in the region of its use in the rules (selectors `isolation`, `z_max`: FPR ≤ 0.1; vetoes `width_med`, `width_max`: TPR ≥ 0.9). Artifacts: one per mixture with candidates in its zone (most artifact-like value, weight $c_s/N_{a,c}$); rest: the candidates out of the zone (weight $1/N_{a,c}$). Metric of a group: mean over its features.
        - Below: the figure `plot_features` (general: any configurations and features; plotly version of `plot_features_mpl`): weighted ROC curve of each configuration and cumulative distribution of each feature; and the general functions of the results of the search (`load_feature_search`, `describe_feature_search`, `plot_feature_search_history`, `plot_feature_search_values`, `plot_feature_search_cv`).
    - **5.2–5.4. Width, isolation and impulsiveness:** baseline (metric and figure with `baseline` and `C1`) and optimization ([script 8](#8️⃣-search-of-the-features--search_featurespy)): C2' of the group, nested cross-validation, history, metric vs value of each parameter and stability.

      ![Width: baselines](assets/optimization_06_width_baselines.png)

      ![Width: history of the search](assets/optimization_07_width_search_history.png)

      ![Width: metric vs value of each parameter](assets/optimization_08_width_search_values.png)

      ![Width: nested cross-validation](assets/optimization_09_width_search_cv.png)

      ![Isolation: baselines](assets/optimization_10_isolation_baselines.png)

      ![Isolation: history of the search](assets/optimization_11_isolation_search_history.png)

      ![Isolation: metric vs value of each parameter](assets/optimization_12_isolation_search_values.png)

      ![Isolation: nested cross-validation](assets/optimization_13_isolation_search_cv.png)

      ![Impulsiveness: baselines](assets/optimization_14_impulsiveness_baselines.png)

      ![Impulsiveness: history of the search](assets/optimization_15_impulsiveness_search_history.png)

      ![Impulsiveness: metric vs value of each parameter](assets/optimization_16_impulsiveness_search_values.png)

      ![Impulsiveness: nested cross-validation](assets/optimization_17_impulsiveness_search_cv.png)
    - **5.5. Choice:** C2' of each group (parameters, limit of the range, metric and validation), C2 = C1 + C2', and check with `baseline`, `C1` and `C2` (metric and new ROC curves):

      | Group | Parameters (default → C2') | Metric (default → C2') | Validation (C2' − default) |
      |:--|:--|:--:|:--:|
      | **Width** | `BG_FACTOR` 2 → 1.02, `WIDTH_FLOOR_DB` 20 → 6.4 dB, `EXTEND` 2 → 3.98 FWHM | 0.534 → 0.572 | +0.037 ± 0.020 |
      | **Isolation** | `ISO_WIN` 100 → 493.4 ms | 0.781 → 0.840 | +0.052 ± 0.072 |
      | **Impulsiveness** | `Z_WIN` 100 → 108.5 ms, `AR_ORDER` 20 → 6 | 0.918 → 0.943 | +0.012 ± 0.054 |

      Width and isolation end at the limit of their ranges (kept). In width, the floor is the peak − 6 dB, so `BG_FACTOR` has almost no effect, and `width_max` stays at the level of chance (sAUC ≈ 0.50); `width_med` improves from 0.576 to 0.643. Check: the features of C2 (`get_features.py -c C2`, same candidates as C1) give the metric of the C2' of each group; isolation stays below that of `baseline` (0.863: the `ENV_SMOOTH` of C1).

      ![C2: width](assets/optimization_18_width_c2.png)

      ![C2: isolation](assets/optimization_19_isolation_c2.png)

      ![C2: impulsiveness](assets/optimization_20_impulsiveness_c2.png)
    - **5.6. Full run:** candidate table (`get_features.py -c C2`) and scores of every mixture with C2 (`run_experiment.py -e 1 -c C2` → `results/experiments/C2/experiment_1.csv`), compared with the baseline:

      | | $S$ | $Q$ | $FP$ | SNR at 50 % detection |
      |:--|:--:|:--:|:--:|:--:|
      | **Baseline** | 0.8987 | 0.9176 | 0.090 | −7.2 dB |
      | **C2** | 0.9089 | 0.9197 | 0.052 | −9.4 dB |

      The candidate table reproduces the detection and the false positives of the full run (100 % of the mixtures). With the current rules, C2 has fewer false positives (Rhonchi 0.156 → 0) and attenuates the detected artifacts better, but detects fewer at −10 and −5 dB (1905 mixtures lost vs 756 gained). The undetected artifacts keep $q = q(s)$. Last: the scores of each cell (inputs of $\hat{S}$ in phase 3).
6. **Phase 3 — Rule selection:**
    - **6.1. Descriptive analysis:** features of the candidates of C2 in two classes: artifacts (candidates in $Z_i$, SNR < 0 dB) and rest (out of $Z_i$). Statistics per class (`describe`, CV, skewness, kurtosis), distributions (histogram + kernel density), pairwise scatter plots (seaborn `pairplot`, all the candidates) and Spearman correlation matrices (artifacts, rest, all); last cell: interactive (plotly) versions of the three figures. `z_max` and `isolation` separate best, `width_med` works as a veto, `r_med`/`r_max` do not separate by themselves, `width_max` is inverted and `misalign` depends on `bands`.

      ![Distributions of the features](assets/optimization_21_feature_distributions.png)

      ![Pairs of features](assets/optimization_22_feature_pairs.png)

      ![Correlation between the features](assets/optimization_23_feature_correlations.png)
    - **6.2. Univariate analysis:** for each case, filter with its main condition (`bands` ≥ 6, `z_max` > 30, `isolation` ≥ 12, `misalign` ≤ 0.3), relaxed one percentile at a time until the analytic SE of the AUC is ≤ 0.03 (only the impulsive case: `z_max` ≥ 14.2), and AUC of the other 7 features with the SE of the bootstrap grouped by signal and by artifact: condition ≥ / ≤ if |AUC − 0.5| ≥ max(0.1, 3·SE).

      ![Univariate analysis](assets/optimization_24_univariate_analysis.png)
    - **6.3. Provisional optimization** ([script 9](#9️⃣-search-of-the-thresholds--search_thresholdspy)): estimated score $\hat{S}$ (detections recomputed from the candidate table, quality of each cell from the full run; $\hat{S} = S$ with the rules of C2), Bayesian search of the 23 thresholds and nested cross-validation. Summary (T0 = best set of the whole tuning set, % of the candidates that meet each condition; $\hat{S}$ of C2, the start set and T0) and figures: history, $\hat{S}$ vs value of each threshold, cross-validation and stability. T0 improves $\hat{S}$ from 0.9089 to 0.9163 on the tuning set, but not on validation (best − C2: −0.006 ± 0.013): $\hat{Q}$ generalizes (+0.009), the false positives do not (+0.072); unstable thresholds.

      ![History of the search of the thresholds](assets/optimization_25_threshold_search_history.png)

      ![Estimated score vs value of each threshold](assets/optimization_26_threshold_search_values.png)

      ![Nested cross-validation of the thresholds](assets/optimization_27_threshold_search_cv.png)

      ![Stability of the thresholds](assets/optimization_28_threshold_stability.png)
    - **6.4. Importance of each condition** (on T0): ablation ($\Delta\hat{S}$ without the condition, whole tuning set and validation of the folds), unique rejections, stability of the threshold over the folds, and detections, false positives and ablation of each case. The isolated transient makes 86 % of the detections alone and all the false positives; only 4 conditions matter (vetoes of false positives: isolated transient `bands` ≥ and `misalign` ≤, impulsive `r_med` ≥, aligned `width_max` ≥).

      ![Importance of each condition (T0)](assets/optimization_29_condition_importance_t0.png)

      ![Importance of each case (T0)](assets/optimization_30_case_importance_t0.png)
    - **6.5. Backward pruning** ([script 10](#-backward-pruning--prune_thresholdspy)): $\hat{S}$ of each step, T\* (best step) and **T1** (paired 1-SE rule), rules of T1 and the thresholds of each fold, importance of its conditions; figures: pruning curve, structure of each step, importance of each condition and of each case of T1 (as 6.4). No structure improves C2 on validation (T\*: +0.006 ± 0.006; T1: −0.000 ± 0.008); T1 has 9 conditions, 4 of them (almost) switched off, and only the broadband and impulsive clicks detect anything alone.

      ![Backward pruning: score of each step](assets/optimization_31_pruning_curve.png)

      ![Backward pruning: structure of each step](assets/optimization_32_pruning_structure.png)

      ![Importance of each condition (T1)](assets/optimization_33_condition_importance_t1.png)

      ![Importance of each case (T1)](assets/optimization_34_case_importance_t1.png)
    - **6.6. Final thresholds** ([script 11](#1️⃣1️⃣-final-thresholds--grid_thresholdspy)): grid of the 3 thresholds of T1 reduced, best point of each run, $\hat{S}$ of C2, T1 and the best point on training and validation; figures: profiles of $\hat{S}$, landscape of $\hat{S}$ (one panel per `bands`, with the region within 1 SE) and nested cross-validation; importance of each condition and of each case of C3 (as 6.4). **C3:** `bands` ≥ 3 and `r_med` ≥ 12.8 (broadband), `z_max` ≥ 6.92 (impulsive); $\hat{S}$ = 0.9181 (T1: 0.9180), validation − C2 +0.004 ± 0.007. Its 3 conditions matter (`r_med` ≥ most: $\Delta\hat{S}$ −0.046 without it) and both cases detect on their own.

      ![Profiles of the estimated score](assets/optimization_35_grid_profiles.png)

      ![Landscape of the estimated score](assets/optimization_36_grid_landscape.png)

      ![Nested cross-validation of the final thresholds](assets/optimization_37_grid_cv.png)

      ![Importance of each condition (C3)](assets/optimization_38_condition_importance_c3.png)

      ![Importance of each case (C3)](assets/optimization_39_case_importance_c3.png)
    - **6.7. Full run** (`run_experiment.py -e 1 -c C3`): scores of the baseline, C2 and C3 (as 5.6), transitions of the detection C2 → C3, check of the candidate table and $\hat{S}$ vs $S$:

      | | $S$ | $Q$ | $FP$ | SNR at 50 % detection |
      |:--|:--:|:--:|:--:|:--:|
      | **Baseline** | 0.8987 | 0.9176 | 0.090 | −7.2 dB |
      | **C2** | 0.9089 | 0.9197 | 0.052 | −9.4 dB |
      | **C3** | 0.9151 | 0.9214 | 0.030 | −7.0 dB |

      Fewer false positives (Wheeze 0.083 → 0.003) and more detections between −10 and 10 dB. The candidate table of C2 with the rules of C3 reproduces the detection and the false positives of the full run (100 %); $S$ is 0.003 below $\hat{S}$, all in $Q$ at −10 and −5 dB: the new detections are attenuated worse than those of C2 (local RMS error of the detected artifacts: 21.9 % and 15.6 % vs 5.3 % and ~0 %).

    Each section of phase 3 from 6.5 on runs with only the imports cell.
7. **Phase 4 — Attenuation** ([script 12](#1️⃣2️⃣-search-of-the-attenuation--search_attenuationpy)): Bayesian search of `G_FAC`, `GAIN_SMOOTH` and `LOCAL_BG` maximizing $S$ (each configuration = experiment 1), nested cross-validation → C4. Summary (C4, scores of C3 and C4 globally and per SNR, check of $S$ of C3, best configuration of each run, cross-validation) and figures: history of the search, $S$ and diagnostics (local RMS error at −30 and −10 dB, NMSE of the false positives) vs value of each parameter, quality and local RMS error per SNR (C3 vs C4), and cross-validation and stability of the parameters. The section runs with only the imports cell.

   | | `G_FAC` | `GAIN_SMOOTH` | `LOCAL_BG` | $S$ | $Q$ | $FP$ |
   |:--|:--:|:--:|:--:|:--:|:--:|:--:|
   | **C3** | 1.5 | 5 ms | 50 ms | 0.9151 | 0.9214 | 0.030 |
   | **C4** | 0.015 | 16.5 ms | 454 ms | 0.9259 | 0.9322 | 0.030 |

   `G_FAC` ≈ 0 in every fold (the detections of the clicks are removed), `GAIN_SMOOTH` 15.8–17.0 ms, `LOCAL_BG` not determined (≈ inactive with `G_FAC` ≈ 0). The gain is at −30 and −20 dB ($Q_s$ +0.048 and +0.034) and is validated (best − C3 on validation +0.0105 ± 0.0031, 5/5 folds, no optimism). Costs not seen by $S$: over-attenuation of the detected artifacts at −30 and −20 dB (local RMS error −6.8 % and −2.0 %) and slightly more damage of the false positives (NMSE −8.7 → −8.1 dB); the residue at −10 and −5 dB falls from 21.9 % and 15.6 % to ~10 %.

   ![History of the search of the attenuation](assets/optimization_40_attenuation_search_history.png)

   ![Score and diagnostics vs value of each parameter](assets/optimization_41_attenuation_search_values.png)

   ![Quality and local RMS error per SNR (C3 vs C4)](assets/optimization_42_attenuation_snr.png)

   ![Nested cross-validation of the attenuation](assets/optimization_43_attenuation_search_cv.png)
8. **Phase 5 — Validation:**
    - **8.1. Comparison:** paired comparison of baseline, C2, C3 and C4 (P\*) on the four sets (tuning, test, new signals, new artifacts), with the full runs of experiment 1 (`run_experiment.py -e 1 -c <config>`; a missing configuration is skipped): each phase with the previous one and C4 − baseline. $\Delta S$, $\Delta Q$, $\Delta FP$ with their 95 % CI (bootstrap grouped by clean signal and by artifact), clean signals and artifacts that improve (score of each one, $S_c$ and $S_a$, whose mean is $S$) with the Wilcoxon signed-rank test and Holm adjustment; diagnostics per SNR and per label. Figures: scores of each configuration on each set, paired comparisons ($\Delta S$ with its CI, $\Delta S_c$, $\Delta S_a$), paired comparisons with their significance ($\Delta S$, $\Delta Q$, $\Delta FP$ with their CI, filled if it excludes 0; fraction of clean signals and artifacts that improve / worsen with the Holm-adjusted Wilcoxon p as stars) and detection, quality and local RMS error per SNR (tuning and test). Runs with only the imports cell.

      | $\Delta S$ [95 % CI] | Tuning | Test | New signals | New artifacts |
      |:--|:--:|:--:|:--:|:--:|
      | **C4 − C3** | +0.011 [+0.009, +0.013] | +0.009 [+0.004, +0.013] | +0.010 [+0.006, +0.013] | +0.011 [+0.009, +0.013] |
      | **C4 − baseline** | +0.027 [+0.008, +0.048] | +0.025 [−0.009, +0.061] | +0.021 [−0.012, +0.063] | +0.026 [+0.007, +0.047] |

      P\* improves the current version on every set, significantly only with the 29 tuning clean signals; the gain of the mean comes from a few signals whose false positives disappear (Wilcoxon over the signals not significant). The attenuation of phase 4 is the only robust step (CI > 0 on every set); phases 2–3 are noisy and C3 − C2 does not improve the new clean signals. Not seen by $S$: over-attenuation at −30 dB and removal of the signal in the zone of weak artifacts (5–20 dB).

      ![Scores of each configuration on each set](assets/optimization_44_comparison_scores.png)

      ![Paired comparisons](assets/optimization_45_comparison_deltas.png)

      ![Paired comparisons with their significance](assets/optimization_46_comparison_significance.png)

      ![Comparison per SNR (tuning set)](assets/optimization_47_comparison_snr_tune.png)

      ![Comparison per SNR (test set)](assets/optimization_48_comparison_snr_test.png)
    - **8.2. Generalization:** optimism of each comparison on each test set ($\Delta S_{\text{tune}} - \Delta S_T$, and of $\Delta Q$ and $-\Delta FP$), with the 95 % CI of one bootstrap of all the clean signals and artifacts (each one within its part of the split: the sets share clean signals or artifacts). Table and figure (optimism with its CI). No significant optimism of $S$; the largest is that of C3 − C2 on the new clean signals (+0.005 to +0.007, through the false positives); C4 − C3 ≤ 0.002; new artifacts ≈ 0. With the 9 test clean signals the CI of C4 − baseline is about ±0.04: the generalization to new clean signals cannot be confirmed. Runs with only the imports cell.

      ![Generalization](assets/optimization_49_generalization.png)
    - **8.3. Evaluation:** experiments 1 and 2 of [evaluation_denoise.ipynb](#evaluation_denoiseipynb--evaluation-of-the-algorithm) with C4 (`run_experiment.py -e {1,2} -c C4`, `save_figures.py -c C4` → `results/figures/C4/`; the `.png` copied to `assets/C4_exp{1,2}_<name>.png`), to compare with the figures of the baseline of that section ([5.3 Evaluation experiments](PARAMETER_OPTIMIZATION.md#53-evaluation-experiments)). C4 detects the strong artifacts better and has fewer false positives, but removes the signal under the strong artifacts (mean local RMS error −33 % at −30 dB), each false positive removes more, and it is not idempotent (clicks in the second pass of 20–32 % of the mixtures; baseline 3–9 %).

      **Experiment 1**

      ![Detection (C4)](assets/C4_exp1_detection.png)

      ![Elimination (C4)](assets/C4_exp1_elimination.png)

      ![Conservation (C4)](assets/C4_exp1_conservation.png)

      ![Amplitude (C4)](assets/C4_exp1_amplitude.png)

      ![Factor analysis (C4)](assets/C4_exp1_factor_analysis.png)

      **Experiment 2**

      ![Experiment 2 vs experiment 1 (C4)](assets/C4_exp2_experiment_comparison.png)

      ![Interaction between artifacts (C4)](assets/C4_exp2_interaction_artifacts.png)

      ![Mixture-level performance (C4)](assets/C4_exp2_mixture_performance.png)

      ![Conservation with several artifacts (C4)](assets/C4_exp2_conservation_multiple.png)

      ![Idempotence (C4)](assets/C4_exp2_idempotence.png)

---

## 📈 Summary figures — [summary_plots.py](src/algorithm/summary_plots.py)

Figure functions of `denoise_summary_plots.ipynb`, from `remove_noise(..., return_details=True)` of [remove_noise.py](src/algorithm/remove_noise.py) or [remove_noise_legacy.py](src/algorithm/remove_noise_legacy.py). `summary_plots(signal, fs, details, params, save_dir=None, scale=5)` shows them one after the other:

| Function | File (`save_dir`) | Content |
|:---------|:------------------|:--------|
| `decomposition_summary_plot` | `decomposition_summary.png` | Band signals, envelopes, thresholds, masks, gains and removed component |
| `plot_detection_map` | `detection_map.png` | Time–band map of envelope / reference with the masks |
| `plot_impulsiveness` | `impulsiveness.png` | Robust AR model, prediction error and impulsiveness `z` |
| `plot_isolation` | `isolation.png` | Isolation windows and `isolation` per candidate (only legacy) |
| `plot_misalign` | `misalign.png` | Band peaks and `misalign` per candidate (only legacy) |
| `plot_click_criteria` | `click_criteria.png` | Conditions of each rule per candidate |
| `plot_noise_removal` | `noise_removal.png` | Original, filtered and residual, with spectrograms |
| `plot_frequency_response` | `frequency_response.png` | PSD, attenuation and removed energy per band |

- `params`: the constants the figures need, those of the module that produced `details` (`G_FAC`, `K`, `Z_CLICK`, `Z_TOLERANCE`, `AR_ORDER`; legacy, also `ISO_WIN`, `ISOLATION`, `ISOLATION_IMPULSIVE`, `ISOLATION_ALIGNED`, `MAX_MISALIGN`).
- The figures of `isolation` and `misalign` are only shown with the `details` of the legacy version (`details["signal_envelope"]`): the features of C4 do not include them.
- The rows of the table of `plot_click_criteria` are as tall as the rule with most conditions.
- `save_dir`: each figure is also saved as `<save_dir>/<name>.png` (plotly static export with `kaleido`, image scale `scale`).
- The FWHM of each band (`plot_misalign`) is computed with `band_resolution` of the legacy version, so it follows any change of its decomposition.

---

## 📋 Status

- [x] Click-only transient removal (4 rules + border rule), checked by eye and by ear on real fragments.
- [x] Summary figures (`summary_plots.py`) and example in `denoise_soundwaveletSWT.ipynb`.
- [x] Evaluation (`evaluation_denoise.ipynb`): experiment 1 (single artifact) and experiment 2 (several artifacts + idempotence).
- [x] Optimization of the thresholds.
- [x] Optimized version (`remove_noise.py`, C4); the previous one kept as `remove_noise_legacy.py`.
- [x] Port of the current version to the dataset pipeline.
