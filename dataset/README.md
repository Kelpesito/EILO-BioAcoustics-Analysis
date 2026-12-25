# 📊 Dataset — Respiratory Sound Preparation Pipeline

This folder contains the **data preparation pipeline** for the **EILO-BioAcoustics-Analysis** project. It transforms the raw [SPRSound](https://github.com/SJTU-YONGFU-RESEARCH-GRP/SPRSound) dataset of pediatric respiratory sound recordings into clean, fragment-level audio and time–frequency representations ready for modeling.

The pipeline is implemented as **7 ordered, independent scripts** that build on each other's outputs.

---

## Table of Contents

- [📂 Repository layout](#-repository-layout)
- [⚙️ Quickstart (full pipeline)](#️-quickstart-full-pipeline)
- [🔁 Pipeline overview](#-pipeline-overview)
    - [1️⃣ Extract the raw SPRSound records — get_sprsound_dataset.py](#1️⃣-extract-the-raw-sprsound-records--get_sprsound_datasetpy)
    - [2️⃣ Build the metadata table — get_metadata.py](#2️⃣-build-the-metadata-table--get_metadatapy)
    - [3️⃣ Split records by quality — get_poor_quality_records.py](#3️⃣-split-records-by-quality--get_poor_quality_recordspy)
    - [4️⃣ Extract annotated respiratory fragments — get_fragments.py](#4️⃣-extract-annotated-respiratory-fragments--get_fragmentspy)
    - [5️⃣ Pre-process the fragments — pre_process_fragments.py](#5️⃣-pre-process-the-fragments--pre_process_fragmentspy)
    - [6️⃣ Compute time–frequency representations — get_rtf.py](#6️⃣-compute-timefrequency-representations--get_rtfpy)
        - [⚙️ RTF configurarion](#rtf-configurarion-see-calculate_rtf)
    - [7️⃣ Filter fragments by label and duration — filter_dataset.py](#7️⃣-filter-fragments-by-label-and-duration--filter_datasetpy)
- [📁 Final folder layout](#-final-folder-layout)
- [📓 Notebooks](#-notebooks)
    - [▶️ How to run](#-how-to-run)
    - [visualization_signal.ipynb — Raw record + preprocessing](#visualization_signalipynb--raw-record--preprocessing)
    - [visualization_fragment.ipynb — Single fragment + STFT](#visualization_fragmentipynb--single-fragment--stft)
    - [visualization_db.ipynb — dB representations of the STFT](#visualization_dbipynb--db-representations-of-the-stft)
    - [EDA.ipynb — Exploratory Data Analysis](#edaipynb--exploratory-data-analysis)
        - [📝 Results](#-results)
    - [EDA_filtered.ipynb — Exploratory Data Analysis (crackle-filtered)](#eda_filteredipynb--exploratory-data-analysis-crackle-filtered)
        - [📝 Results](#-results-1)

---

## 📂 Repository layout

When you clone the repository, the `dataset/` folder ships with the pipeline scripts and five exploratory notebooks — but no data. After running the full pipeline, see [📂 Final folder layout](#-final-folder-layout) for what ends up in this directory.

```
dataset/
├── assets/                      ← folder with the images in this file
├── README.md                    ← this file
├── get_sprsound_dataset.py      ← step 1
├── get_metadata.py              ← step 2
├── get_poor_quality_records.py  ← step 3
├── get_fragments.py             ← step 4
├── pre_process_fragments.py     ← step 5
├── get_rtf.py                   ← step 6
├── filter_dataset.py            ← step 7
├── src/
│   ├── calculate_rtf.py         ← RTF functions used by get_rtf.py
│   └── remove_noise.py          ← transient removal used by pre_process_fragments.py (imports denoising/, see step 5)
├── EDA.ipynb                    ← exploratory analysis of fragments_metadata.csv
├── EDA_filtered.ipynb           ← exploratory analysis of fragments_metadata_filtered.csv
├── visualization_signal.ipynb   ← raw record + preprocessing visualization
├── visualization_fragment.ipynb ← single-fragment pre-processing + STFT visualization
└── visualization_db.ipynb       ← comparison of dB representations of the STFT (input of STFT_dB)
```

The development of the transient removal filter lives in [`denoising/`](../denoising/) (see the [🧹 Denoising README](../denoising/README.md)).

---

## ⚙️ Quickstart (full pipeline)

From the project root:

```bash
# 0. Clone SPRSound (one-time)
git clone https://github.com/SJTU-YONGFU-RESEARCH-GRP/SPRSound.git

# 1–7. Run the pipeline in order
python dataset/get_sprsound_dataset.py
python dataset/get_metadata.py
python dataset/get_poor_quality_records.py
python dataset/get_fragments.py
python dataset/pre_process_fragments.py
python dataset/get_rtf.py -t STFT
python dataset/filter_dataset.py
```

The resulting `dataset/dataset/spectrogram/*.tiff` files together with `dataset/fragments_metadata.csv` (or, with crackle fragments and too short / too long fragments removed, `dataset/fragments_metadata_filtered.csv`) are the canonical input for downstream training.

---

## 🔁 Pipeline overview

| Step | Script | Input | Output |
|:----:|:-------|:------|:-------|
| **1/7** | `get_sprsound_dataset.py` | `../SPRSound/` (cloned repo) | `full_dataset/wav/`, `full_dataset/json/` |
| **2/7** | `get_metadata.py` | `full_dataset/wav/`, `full_dataset/json/` | `metadata.csv` |
| **3/7** | `get_poor_quality_records.py` | `full_dataset/`, `metadata.csv` | `good_quality/`, `poor_quality/` |
| **4/7** | `get_fragments.py` | `good_quality/` | `dataset/audio/`, `fragments_metadata.csv` |
| **5/7** | `pre_process_fragments.py` | `dataset/audio/` | `dataset/preprocessed/` |
| **6/7** | `get_rtf.py` | `dataset/preprocessed/` | `dataset/{spectrogram,spectrogram_dB,scalogram,wsst}/*.tiff` |
| **7/7** | `filter_dataset.py` | `fragments_metadata.csv` | `fragments_metadata_filtered.csv` |

Each step depends on the outputs of the previous ones, so they must be run in order. Step 7 is a fork rather than a continuation: it does not feed steps 5 and 6, it filters the same `fragments_metadata.csv` that step 4 produces, in parallel to them.

> Because step 7 only depends on step 4's output (`fragments_metadata.csv`), it can be run right after step 4 — before steps 5 and 6 — if you only need the filtered fragment list and not the spectrograms yet, or if you want the RTF of the filtered dataset, directly.

---

### 1️⃣ Extract the raw SPRSound records — [get_sprsound_dataset.py](get_sprsound_dataset.py)

Collects all `.wav` and `.json` files from the four SPRSound sub-repositories (BioCAS2022, BioCAS2023, BioCAS2024, BioCAS2025) and copies them into a single flat structure.

**Requires:** a clone of the SPRSound repository at `../SPRSound/`
```bash
git clone https://github.com/SJTU-YONGFU-RESEARCH-GRP/SPRSound.git
```

**Generates:**
```
dataset/
├── full_dataset/
│   ├── wav/   # {patient}_{age}_{gender}_{position}_{record_id}.wav
│   └── json/  # {patient}_{age}_{gender}_{position}_{record_id}.json
```

**Run:**
```bash
python dataset/get_sprsound_dataset.py
```

---

### 2️⃣ Build the metadata table — [get_metadata.py](get_metadata.py)

Walks every `.json` annotation file and produces a single `metadata.csv` describing each record.

**Per-record fields:**

| Field | Description |
|:------|:------------|
| `record_id` | SPRSound record id |
| `patient_id` | SPRSound patient id |
| `age` | Patient's age |
| `gender` | `"0"` = male, `"1"` = female |
| `position` | Recording position (e.g. chest, back, neck) |
| `json_path` | Relative path to the `.json` annotation |
| `wav_path` | Relative path to the `.wav` file |
| `Poor Quality` | `1` if SPRSound flags the record as *Poor Quality*, else `0` |

**Run:**
```bash
python dataset/get_metadata.py
```

**Generates:** `dataset/metadata.csv`

---

### 3️⃣ Split records by quality — [get_poor_quality_records.py](get_poor_quality_records.py)

Reads `metadata.csv` and copies each record into one of two folders based on SPRSound's `record_annotation` flag.

**Generates:**
```
dataset/
├── good_quality/
│   ├── wav/
│   └── json/
└── poor_quality/
    ├── wav/
    └── json/
```

Only `good_quality/` records are used downstream for fragment extraction.

**Run:**
```bash
python dataset/get_poor_quality_records.py
```

---

### 4️⃣ Extract annotated respiratory fragments — [get_fragments.py](get_fragments.py)

For every `good_quality` record, this script:

1. Loads the `.wav` signal and the event annotations from the `.json`.
2. **Pre-processes** the signal:
   - 8th-order Butterworth **bandpass filter** at **70–1900 Hz**
   - **Resamples** from 8 kHz to 4 kHz
3. Crops the signal at each event's `[start, end]` timestamp.
4. Renames each fragment to a sequential id (`1.wav`, `2.wav`, …), saved as 32-bit float `.wav` (`SUBTYPE`: the default 16-bit PCM clips the values outside [−1, 1] and quantizes).
5. Builds a `fragments_metadata.csv` with per-fragment labels and patient info.

**Per-fragment fields:**

| Field | Description |
|:------|:------------|
| `id` | Sequential fragment id (matches the `.wav` filename) |
| `name` | Anonymized patient id (`P1`, `P2`, …) |
| `age` | Patient's age |
| `gender` | `"0"` = male, `"1"` = female |
| `position` | Recording position |
| `record_id` | SPRSound source record id |
| `segment` | Index of this segment within its record (0-based) |
| `label` | One of: `Normal`, `Rhonchi`, `Wheeze`, `Stridor`, `Coarse Crackle`, `Fine Crackle`, `Wheeze+Crackle` |
| `category` | `"Normal"` if `label == "Normal"`, else `"Adventitious"` |
| `duration` | Fragment duration in seconds |

**Generates:**
```
dataset/dataset/
├── audio/                       # {id}.wav  (resampled, filtered fragments, 32-bit float)
└── fragments_metadata.csv
```

**Run:**
```bash
python dataset/get_fragments.py
```

---

### 5️⃣ Pre-process the fragments — [pre_process_fragments.py](pre_process_fragments.py)

Each fragment `.wav` is **pre-processed** (`pre_process`: transient removal, normalization to a fixed 2-second duration and standardization) and saved as 32-bit float `.wav` (`SUBTYPE`: after the z-score many samples are outside [−1, 1], clipped by the default 16-bit PCM) in `dataset/preprocessed/`, ready for the RTFs of step 6. Kept apart from step 6 so the (costly) pre-processing is done once for every RTF.

**1. Transient removal** (see the [🧹 Denoising README](../denoising/README.md)): some fragments contain **clicks, crackles and other short broadband transients** loud enough to mask the respiratory sound, or to fake one. This step attenuates them **without damaging the respiratory, adventitious or heart sounds**. In short:

1. The signal is split into **10 frequency bands** (SWT `db8`), each reconstructed as a time-domain signal.
2. In each band, the events that stand out over a local reference are **detected**.
3. **Long events** (> 140 ms) are kept: they are respiratory or adventitious sounds.
4. Each remaining candidate is **classified** with 2 click rules (broadband and impulsive) and a border rule.
5. Only the **clicks** are removed (brought down to ~1.5 % of the background around them). The < 15 Hz component is removed.

The full description of the algorithm (features, rules, parameters and limitations) and example figures are in the [🧹 Denoising README](../denoising/README.md#-algorithm-overview).

> The filter is developed, evaluated and optimized in [`denoising/`](../denoising/): [src/remove_noise.py](src/remove_noise.py) only imports its optimized version ([denoising/src/algorithm/remove_noise.py](../denoising/src/algorithm/remove_noise.py), configuration C4), so `pre_process_fragments.py` and `visualization_fragment.ipynb` always use the evaluated code. The parameters are constants of that module (`rn.K`, ...).

**2. Duration normalization:** fragment durations vary (see [EDA results](#-results)), but RTFs need a fixed-length input, so every fragment is brought to a fixed **2-second** window (`SEGMENT_DURATION`) before the RTF is computed:

- **Duration < 2 s → cyclic padding with crossfade:** the signal is repeated enough times to exceed 2 s, then a random 2-second window, starting within the first copy, is cropped. Consecutive copies overlap by 10 ms (`FADE_DURATION`, at most 1/4 of the fragment) with an **equal-power crossfade** (`sin`/`cos` windows, $w_{in}^2 + w_{out}^2 = 1$): plain tiling leaves a step at each junction (the end and the start of the fragment are unrelated), a broadband click in the RTF; a linear crossfade would leave a −3 dB dip, as the end and the start of the fragment are uncorrelated. This avoids the discontinuities of zero-padding and of plain tiling, keeps the direction of time (unlike a mirrored padding) and avoids always exposing the same phase of the fragment to the model. The random window is seeded per fragment (`SEED + fragment id`), so the output is reproducible regardless of the processing order.
- **Duration ≥ 2 s → most-energetic window:** the signal is passed through an energy filter (`signal²` convolved with a 2-second moving-sum kernel) and the 2-second window with the highest cumulative energy is selected, on the assumption that this window best captures the annotated event rather than surrounding silence/background.
- **Normalization:** in both cases, the resulting 2-second segment is z-score normalized (subtract mean, divide by standard deviation) before being saved.

> In the filtered dataset (0.5–3 s, see [EDA_filtered results](#-results-1)) the median fragment lasts 1.68 s, so with a 2-second window 68.2% of the fragments are cyclically padded (`Normal` 67.4%, `Wheeze` 78.8%, `Rhonchi` 59.1%, `Stridor` 62.5%) and the rest are cropped to their most energetic 2 seconds.

**Run:**
```bash
python dataset/pre_process_fragments.py               # with the transient removal
python dataset/pre_process_fragments.py --no-denoise  # without it (input of STFT_no_denoise)
```

| Argument | Description |
|:---------|:------------|
| `--no-denoise` | Skip the transient removal (1), to measure its effect on the classification. The fragments are saved in `preprocessed_no_denoise/` |

**Generates:**
```
dataset/dataset/
├── preprocessed/             # pre-processed fragments (2 s, z-score, 32-bit float)
│   └── {id}.wav
└── preprocessed_no_denoise/  # the same without the transient removal (--no-denoise)
    └── {id}.wav
```

> Fragments are processed in parallel with `multiprocessing` (one worker process per CPU core); each one is seeded by its id, so the output does not depend on the processing order.

---

### 6️⃣ Compute time–frequency representations — [get_rtf.py](get_rtf.py)

For each pre-processed fragment (step 5), this step computes a **time–frequency representation (RTF)** and stores it as a 224×224 `.tiff` image suitable for CNN-based models. Each RTF is written to its own subfolder so they can be used independently for ablations or multi-view training.

**Available RTFs:**

| RTF | Status | Library | Input (step 5) | Description |
|:----|:------:|:--------|:---------------|:------------|
| `STFT` | ✅ implemented | `scipy.signal.ShortTimeFFT` | `preprocessed/` | Spectrogram with linear frequency and linear amplitude, custom colormap (see config below) |
| `STFT_no_denoise` | ✅ implemented | `scipy.signal.ShortTimeFFT` | `preprocessed_no_denoise/` | `STFT` without the transient removal |
| `STFT_dB` | ✅ implemented | `scipy.signal.ShortTimeFFT` | `preprocessed/` | Spectrogram with linear frequency and log (dB) amplitude, gamma correction and custom colormap for dB (see config below) |
| `SCALOGRAM` | 🟡 planned |  |  |  |
| `WSST` | 🟡 planned |  |  |  |

> All RTFs share the same output contract: 224×224 float32 array written as `.tiff`. 

#### RTF configurarion (see [calculate_rtf](src/calculate_rtf.py)):

**STFT configuration**

| Parameter | Value |
|:----------|:------|
| Window | Hann, **400 samples** (100 ms at 4 kHz) |
| Hop size | **10 samples** |
| FFT length | **2048** points |
| Frequency range | **50–1050 Hz** (cropped) |
| Frequency scale | **Linear** |
| Amplitude scale | `STFT`: **linear** PSD normalized to its maximum, $x = P/P_{max} \in [0, 1]$. `STFT_dB`: **decibels** relative to the maximum, with a floor of −70 dB (`EPS` = 1e-7), mapped linearly to $x \in [0, 1]$ |
| Gamma correction | `STFT_dB`: $x^{\gamma}$ with $\gamma$ = `GAMMA_DB` = **1.5** |
| Colormap | One channel of a **custom colormap** (`COLORMAP`, 64 colors, white → green → yellow → red → black), **1 = no energy** (see below) |
| Output size | **224 × 224** pixels (resized, vertically flipped) |

> The spectrogram is normalized to its own maximum (`spectrogram / spectrogram.max()`), so amplitude is expressed relative to each fragment's peak energy rather than on an absolute scale.

**Custom colormap (one channel).** The CNN receives one channel: the position along the colormap, measured as the CIELAB arc length $t \in [0, 1]$ from the first color (white) to the last one (black):

- **`STFT`** (`COLORMAP_1CH`): the 64 colors are equally spaced in $x$, and the channel is

$$\textbf{STFT:}\quad v = (1 - t(x))^3$$

  The cube is an implicit gamma correction that compresses the dynamic range of the linear amplitude (most pixels are far below the maximum): the channel spans roughly the top 20 dB.
- **`STFT_dB`** (custom colormap for dB): the same colors, each one placed at its arc length (**perceptually uniform**: the same CIELAB distance per dB), and without the implicit gamma, since the dB scale is already compressed. The channel is then

$$\textbf{STFT\_dB:}\quad v = 1 - x^{\gamma}$$

> The images are normalized per image (z-score) in [classification](../classification/README.md), so any affine change of the values (scale, offset, inversion) does not change the input of the CNN: only the floor, the gamma and the shape of the colormap do. The variants of the dB representation (floor, gamma and colormap) are compared in [visualization_db.ipynb](#visualization_dbipynb--db-representations-of-the-stft). 

**Run (one RTF at a time):**
```bash
python dataset/get_rtf.py -t STFT
python dataset/get_rtf.py -t STFT_no_denoise   # requires pre_process_fragments.py --no-denoise
python dataset/get_rtf.py -t STFT_dB
# python dataset/get_rtf.py -t SCALOGRAM   # once implemented
# python dataset/get_rtf.py -t WSST        # once implemented
```

**Generates:**
```
dataset/dataset/
├── spectrogram/              # STFT
│   └── {id}.tiff
├── spectrogram_no_denoise/   # STFT_no_denoise
│   └── {id}.tiff
├── spectrogram_dB/           # STFT_dB
│   └── {id}.tiff
├── scalogram/          # CWT (planned)
│   └── {id}.tiff
└── wsst/               # Wavelet Synchrosqueezed STFT (planned)
    └── {id}.tiff
```

> Fragments are processed in parallel with `multiprocessing` (one worker process per CPU core), since each fragment is independent and the cost is dominated by the RTF computation.

> The `-t` flag selects the representation.
> New RTFs can be added by implementing a `calculate_<name>(signal, fs)` function in `src/calculate_rtf.py` and registering it in the `CALCULATE_RTF` dict. In `get_rtf.py`, each type has its output folder (`PATHS`) and its input folder and function (`SOURCES`: e.g. `STFT_no_denoise` is the `STFT` function on `preprocessed_no_denoise/`).
> The rest of the pipeline (folder creation, `.tiff` export, resize) is handled generically.

---

### 7️⃣ Filter fragments by label and duration — [filter_dataset.py](filter_dataset.py)

Reads `fragments_metadata.csv` and writes a filtered copy, applying two filters in order:

**1. Label filter** — crackle-related fragments are removed:

- Drops `Fine Crackle` and `Coarse Crackle` fragments entirely.
- Collapses `Wheeze+Crackle` into `Wheeze` (keeps the wheeze component, discards the crackle component).
- Leaves all other labels unchanged.

**2. Duration filter** — only the fragments with `D_MIN <= duration <= D_MAX` (inclusive) are kept, with `D_MIN = 0.5 s` and `D_MAX = 3.0 s` (`duration_mask`; a threshold set to `None` is not applied).

> Only depends on step 4, so it can be run right after `get_fragments.py` — before `pre_process_fragments.py` and `get_rtf.py` (steps 5 and 6) — if you don't need the spectrograms yet.

Crackles are filtered out because they are **not relevant to this project**: EILO (Exercise-Induced Laryngeal Obstruction) is an upper-airway, inspiratory condition that presents acoustically as wheeze/stridor, not as the fine/coarse crackles typically associated with lower-airway pathology (e.g. fluid or fibrosis in the alveoli). Crackles are also **uncommon in the patient population this project will study**, so keeping them in the training data would bias models toward a class they are unlikely to encounter in practice.

**Label mapping:**

| Original label | Filtered label |
|:----------------|:----------------|
| `Fine Crackle` | *(dropped)* |
| `Coarse Crackle` | *(dropped)* |
| `Wheeze+Crackle` | `Wheeze` |
| Normal / Wheeze / Rhonchi / Stridor | unchanged |

**Generates:** `dataset/fragments_metadata_filtered.csv`

**Run:**
```bash
python dataset/filter_dataset.py
```

See [EDA_filtered.ipynb](#eda_filteredipynb--exploratory-data-analysis-crackle-filtered) for exploratory analysis of the resulting dataset.

---

## 📁 Final folder layout

After running the full pipeline, the relevant outputs are (compare with
[📂 Repository layout](#-repository-layout) to see what ships with the repo vs. what the pipeline produces):

```
dataset/
├── full_dataset/          ← step 1
│   ├── wav/                       
│   └── json/                        
├── good_quality/          ← step 3
│   ├── wav/                       
│   └── json/                        
├── poor_quality/          ← step 3
│   ├── wav/                       
│   └── json/                        
├── dataset/               ← steps 4, 5 & 6
│   ├── audio/             # filtered, resampled fragments
│   ├── preprocessed/      # pre-processed fragments (transient removal, 2 s, z-score)
│   ├── preprocessed_no_denoise/  # the same without the transient removal (--no-denoise)
│   ├── spectrogram/       # 224×224 STFT .tiff images
│   ├── spectrogram_no_denoise/   # 224×224 STFT_no_denoise .tiff images
│   ├── spectrogram_dB/    # 224×224 STFT_dB .tiff images
│   ├── scalogram/         # 224×224 CWT .tiff images (planned)
│   └── wsst/              # 224×224 WSST .tiff images (planned)
├── metadata.csv                    ← step 2
├── fragments_metadata.csv          ← step 4
└── fragments_metadata_filtered.csv ← step 7
```

---

## 📓 Notebooks

The dataset ships with five exploratory / visualization notebooks alongside the pipeline scripts (see [📂 Repository layout](#-repository-layout)). They are **read-only documentation and exploration** — running them does not modify the pipeline outputs. 

### ▶️ How to run

From the `dataset/` folder, launch Jupyter / VS Code and open the notebook of interest, then run all cells in order.

### [visualization_signal.ipynb](visualization_signal.ipynb) — Raw record + preprocessing

Visualizes one full record end-to-end: loads a `.wav` and its companion `.json` from `good_quality/`, applies the pipeline's preprocessing, and plots the time-domain signal (with event annotations) and the PSD before vs. after preprocessing. Useful for sanity-checking the filter and resampling steps on a single record.

### [visualization_fragment.ipynb](visualization_fragment.ipynb) — Single fragment + STFT

Visualizes a single fragment from `dataset/audio/` through the whole `pre_process` of step 5: plots the raw waveform, the [transient removal](#5️⃣-pre-process-the-fragments--pre_process_fragmentspy) (original vs. filtered signal, removed component and the band-by-band SWT decomposition with envelopes, thresholds and gains), the duration normalization (cyclic padding with its crossfades and a zoom on a junction: the two copies, their crossfade and the step that plain tiling would leave; or most-energetic window) and standardization, and finally the STFT spectrogram that the pipeline writes to `spectrogram/<id>.tiff`, both as an interactive heatmap and as the final 224×224 preview. It imports the code of the pipeline (`pre_process_fragments.py`, `src/remove_noise.py` and `src/calculate_rtf.py`) instead of copying it, and checks that its pre-processed signal is identical to the output of `pre_process`.

### [visualization_db.ipynb](visualization_db.ipynb) — dB representations of the STFT

Compares variants of the dB representation of the STFT of step 6, to choose the input of `STFT_dB`. It reads the pre-processed fragments (`dataset/preprocessed/`) of the training/validation folds of the classification only (`fold != -1` in `classification/splits/splits.csv`): the test set is not used to choose the input. A function builds every variant from the levels $L = 10\log_{10}(P/P_{max})$: linear or dB amplitude, floor of the dB scale (fixed, or per image as a percentile of its levels), gamma correction and colormap (none, the custom colormap of `STFT` or the custom colormap for dB), and it checks that it gives the same images as `get_rtf.py -t STFT` and `-t STFT_dB`. Sections:

- **Distribution of the levels**: histogram by label, percentiles per image, fraction of pixels below each floor and spectral profile.
- **Floor**, **gamma correction** (with the transfer curves level → intensity) and **colormap** (RGB and one channel): images of example fragments of each label.
- **Comparison of candidates** (`CANDIDATES`): images, statistics per image (fraction of empty and saturated pixels, standard deviation, entropy, separation between `Normal` and `Adventitious` of the spectral profile), histogram of the input of the CNN (z-score per image) and spectral profile by category.

### [EDA.ipynb](EDA.ipynb) — Exploratory Data Analysis

Exploratory analysis of the prepared fragment dataset using `fragments_metadata.csv`. The notebook examines the following aspects of the dataset:
- some **descriptiive parameters** of the dataset,
- the **distribution of respiratory-sound labels**,
- the **age patient distribution** (patient level, fragment level and label level),
- fragment **durations** (fragment level and label level),
- the **number of fragments** contributed by each **record**,
- the **number of records** contributed by each **patient**,
- the **number of fragments** contributed by each **patient**,
- the **number of distinct labels** observed per patient,
- and the **relationship between age and duration** (by label).

Each section includes visualizations and descriptive statistics to characterize the dataset and identify relevant patterns.

#### 📝 Results

- **Descriptive parameters**:
    - Number of records: 6567
    - Number of `Poor Quality` records: 230 (3.5%)
    - Number of segments: 24578
    - Number of patients: 958
    - Total recorded time: 20h 48 min 39.85 s
    - Corpus duration: 11 h 52 min 39.24 s (57.07%)
<br/><br/>

- **Label distribution:**
![Label distribution](assets/label_distribution.png)

|     Category     | Proportion | Relative fraction |
|:----------------:|:----------:|:----------:|
| **Normal**       |            |            |
|      Normal      |    76.4%   |    100%    |
| **Adventitious** |            |            |
|   Fine Crackle   |    14.4%   |    60.8%   |
|      Wheeze      |    6.1%    |    25.9%   |
|  Wheeze+Crackle  |    1.2%    |    5.22%   |
|      Rhonchi     |    0.9%    |    3.74%   |
|  Coarse Crackle  |    0.7%    |    3.05%   |
|      Stridor     |    0.3%    |    1.27%   |

- **Age distribution:**
![Age distribution](assets/age_patient_distribution.png)

| Metric | Age (years) |
|:------:|:-----------:|
|  Mean  |     5.54    |
|   std  |     3.60    |
|   min  |       0     |
|   Q1   |     3.4     |
| Median |     5       |
|   Q3   |     7.3     |
|   max  |      55     |

![Age distribution by fragment](assets/age_fragment_distribution.png)

| Metric | Age (years) |
|:------:|:-----------:|
|  Mean  |     5.04    |
|   std  |     3.08    |
|   min  |       0     |
|   Q1   |     3.1     |
| Median |     4.6     |
|   Q3   |     6.8     |
|   max  |      55     |

![Age distribution by label](assets/age_distribution_class.png)

| **Metric / Age (years)** | Normal | Fine Crackle | Wheeze | Wheeze+Crackle | Rhonchi | Coarse Crackle | Stridor |
|:------------------------:|:------:|:------------:|:------:|:--------------:|:-------:|:--------------:|:-------:|
|           Mean           |  5.37  |     4.53     |  3.12  |      2.69      |   3.72  |      3.76      |   1.47  |
|            std           |  3.09  |     2.70     |  2.98  |      2.00      |   2.20  |      2.60      |   1.71  |
|            min           |    0   |       0      |   0.2  |       0.3      |   0.5   |       0.2      |   0.2   |
|            Q1            |   3.4  |      2.3     |   0.9  |       1.3      |    2    |       1.5      |   0.5   |
|          Median          |    5   |      4.2     |   2.2  |       1.7      |   3.1   |       3.4      |   1.3   |
|            Q3            |    7   |      6.5     |   4.2  |       3.7      |   4.3   |        6       |   1.5   |
|            max           |   55   |     14.1     |  14.6  |      11.1      |   11.7  |      13.2      |   10.3  |

- **Fragment duration:**
![Fragment duration](assets/duration_distribution.png)

| Metric | Duration (s) |
|:------:|:------------:|
|  Mean  |     1.74     |
|   std  |     0.75     |
|   min  |     0.13     |
|   Q1   |     1.21     |
| Median |     1.68     |
|   Q3   |     2.18     |
|   max  |     9.27     |

![Fragment duration](assets/duration_distribution_class.png)

| **Metric / Duration (s)** | Normal | Fine Crackle | Wheeze | Wheeze+Crackle | Rhonchi | Coarse Crackle | Stridor |
|:-------------------------:|:------:|:------------:|:------:|:--------------:|:-------:|:--------------:|:-------:|
|            Mean           |  1.82  |     1.59     |  1.05  |      1.91      |   1.71  |      1.36      |   1.78  |
|            std            |  0.74  |     0.68     |  0.70  |      0.56      |   0.85  |      0.53      |   1.00  |
|            min            |  0.20  |     0.26     |  0.13  |      0.46      |   0.27  |      0.39      |   0.33  |
|             Q1            |  1.31  |     1.02     |  0.51  |      1.57      |   0.93  |      0.92      |   0.96  |
|           Median          |  1.74  |     1.58     |  0.78  |      1.99      |   1.67  |      1.40      |   1.55  |
|             Q3            |  2.25  |     2.03     |  1.50  |      2.22      |   2.30  |      1.67      |   2.39  |
|            max            |  9.27  |     7.17     |  6.12  |      4.62      |   4.38  |      3.02      |   5.71  |

- **Fragments per record:**
![Fragments per record](assets/fragments_record_distribution.png)

| Number of fragments per record | Count | Proportion (%) |
|:------------------------------:|:-----:|:--------------:|
|               1                |  764  |      12.06     |
|               2                |  1016 |      16.03     |
|               3                |  1315 |      20.75     |
|               4                |  1225 |      19.33     |
|               5                |   778 |      12.28     |
|               6                |   535 |      8.44      |
|               7                |   309 |      4.88      |
|               8                |   182 |      2.87      |
|               9                |   103 |      1.63      |
|               ≥10              |   110 |      1.74      |


| Metric | Fragments per record  |
|:------:|:---------------------:|
|  Mean  |          3.88         |
|   std  |          2.20         |
|   min  |           1           |
|   Q1   |           2           |
| Median |           4           |
|   Q3   |           5           |
|   max  |          24           |

- **Records per patient**
![Records per patient](assets/records_patient_distribution.png)

| Metric | Records per patient   |
|:------:|:---------------------:|
|  Mean  |          6.82         |
|   std  |          7.06         |
|   min  |           1           |
|   Q1   |           3           |
| Median |           5           |
|   Q3   |           8           |
|   max  |          83           |


- **Fragments per patient:** 
![Fragments per patient](assets/fragments_patient_distribution.png)

| Metric | Fragments per patient |
|:------:|:---------------------:|
|  Mean  |          25.7         |
|   std  |          30.1         |
|   min  |           1           |
|   Q1   |           8           |
| Median |           17          |
|   Q3   |           32          |
|   max  |          298          |

- **Labels per patient:**
![Labels per patient](assets/labels_patient_distribution.png)

| Number of labels per patient | Count | Proportion (%) |
|:----------------------------:|:-----:|:--------------:|
|               1              |  650  |      67.85     |
|               2              |  212  |      22.13     |
|               3              |   68  |      7.10      |
|               4              |   21  |      2.19      |
|               5              |   5   |      0.52      |
|               6              |   2   |      0.21      |

| Metric | Number of labels per patient |
|:------:|:----------------------------:|
|  Mean  |              1.4             |
|   std  |              0.8             |
|   min  |               1              |
|   Q1   |               1              |
| Median |               1              |
|   Q3   |               2              |
|   max  |               6              |


- **Age vs duration by label:**
![Age vs duration vs label](assets/age_vs_duration_vs_label.png)

Scatter of fragment duration against patient age, colored by label. The classes overlap substantially in this 2D space, so age and duration alone do not cleanly separate the labels.

### [EDA_filtered.ipynb](EDA_filtered.ipynb) — Exploratory Data Analysis (crackle-filtered)

Repeats the [EDA.ipynb](#edaipynb--exploratory-data-analysis) analysis on the filtered dataset produced by `filter_dataset.py`: `Fine Crackle` and `Coarse Crackle` fragments are removed, `Wheeze+Crackle` is collapsed into `Wheeze`, and only the fragments lasting between 0.5 and 3 s are kept. It also adds an **Examples** section that plots a grid of random spectrogram examples per label.

#### 📝 Results

- **Descriptive parameters**:
    - Number of segments: 19064 (77.57%)
    - Number of patients: 912 (95.20%)
    - Corpus duration: 8 h 59 min 7.51 s (75.65%)
<br/><br/>

- **Label distribution:**
![Label distribution](assets/filtered/label_distribution.png)

|     Category     | Proportion | Relative fraction |
|:----------------:|:----------:|:----------:|
| **Normal**       |            |            |
|      Normal      |    91.1%   |    100%    |
| **Adventitious** |            |            |
|      Wheeze      |    7.6%    |    84.9%   |
|      Rhonchi     |    1.0%    |    11.4%   |
|      Stridor     |    0.3%    |    3.77%   |

- **Age distribution:**
![Age distribution](assets/filtered/age_patient_distribution.png)

| Metric | Age (years) |
|:------:|:-----------:|
|  Mean  |     5.54    |
|   std  |     3.60    |
|   min  |       0     |
|   Q1   |     3.4     |
| Median |     5       |
|   Q3   |     7.3     |
|   max  |      55     |

![Age distribution by fragment](assets/filtered/age_fragment_distribution.png)

| Metric | Age (years) |
|:------:|:-----------:|
|  Mean  |     5.09    |
|   std  |     3.08    |
|   min  |       0.1   |
|   Q1   |     3.2     |
| Median |     4.6     |
|   Q3   |     6.8     |
|   max  |      55     |

![Age distribution by label](assets/filtered/age_distribution_class.png)

| **Metric / Age (years)** | Normal | Wheeze | Rhonchi | Stridor |
|:------------------------:|:------:|:------:|:-------:|:-------:|
|           Mean           |  5.27  |  3.16  |   3.71  |   1.49  |
|            std           |  3.04  |  2.81  |   2.28  |   1.83  |
|            min           |    0.1 |   0.2  |   0.5   |   0.2   |
|            Q1            |   3.4  |   1.3  |    2    |   0.5   |
|          Median          |    4.9 |   2.2  |   3.1   |   1     |
|            Q3            |    6.9 |   4.1  |   4.3   |   1.5   |
|            max           |   55   |  14.6  |   11.7  |   10.3  |

- **Fragment duration:**
![Fragment duration](assets/filtered/duration_distribution.png)

| Metric | Duration (s) |
|:------:|:------------:|
|  Mean  |     1.70     |
|   std  |     0.59     |
|   min  |     0.50     |
|   Q1   |     1.26     |
| Median |     1.68     |
|   Q3   |     2.13     |
|   max  |     3.00     |

![Fragment duration](assets/filtered/duration_distribution_class.png)

| **Metric / Duration (s)** | Normal | Wheeze | Rhonchi | Stridor |
|:-------------------------:|:------:|:------:|:-------:|:-------:|
|            Mean           |  1.73  |  1.34  |   1.63  |   1.57  |
|            std            |  0.57  |  0.65  |   0.70  |   0.67  |
|            min            |  0.50  |  0.50  |   0.50  |   0.61  |
|             Q1            |  1.29  |  0.73  |   0.95  |   0.95  |
|           Median          |  1.70  |  1.26  |   1.62  |   1.22  |
|             Q3            |  2.14  |  1.93  |   2.22  |   2.24  |
|            max            |  3.00  |  2.98  |   2.98  |   2.71  |

- **Fragments per record:**
![Fragments per record](assets/filtered/fragments_record_distribution.png)

| Number of fragments per record | Count | Proportion (%) |
|:------------------------------:|:-----:|:--------------:|
|               1                |  867  |      16.55     |
|               2                |  941  |      17.96     |
|               3                |  1036 |      19.78     |
|               4                |  901  |      17.20     |
|               5                |   522 |      9.97      |
|               6                |   425 |      8.11      |
|               7                |   250 |      4.77      |
|               8                |   147 |      2.81      |
|               9                |   75  |      1.43      |
|               ≥10              |   74  |      1.41      |


| Metric | Fragments per record  |
|:------:|:---------------------:|
|  Mean  |          3.64         |
|   std  |          2.18         |
|   min  |           1           |
|   Q1   |           2           |
| Median |           3           |
|   Q3   |           5           |
|   max  |          20           |

- **Records per patient**
![Records per patient](assets/filtered/records_patient_distribution.png)

| Metric | Records per patient   |
|:------:|:---------------------:|
|  Mean  |          6.83         |
|   std  |          7.06         |
|   min  |           1           |
|   Q1   |           3           |
| Median |           5           |
|   Q3   |           8           |
|   max  |          83           |


- **Fragments per patient:** 
![Fragments per patient](assets/filtered/fragments_patient_distribution.png)

| Metric | Fragments per patient |
|:------:|:---------------------:|
|  Mean  |          20.90        |
|   std  |          24.75        |
|   min  |           1           |
|   Q1   |           6           |
| Median |           14          |
|   Q3   |           27          |
|   max  |          277          |

- **Labels per patient:**
![Labels per patient](assets/filtered/labels_patient_distribution.png)

| Number of labels per patient | Count | Proportion (%) |
|:----------------------------:|:-----:|:--------------:|
|               1              |  770  |      84.43     |
|               2              |  128  |      14.04     |
|               3              |   14  |      1.54      |

| Metric | Number of labels per patient |
|:------:|:----------------------------:|
|  Mean  |              1.17            |
|   std  |              0.42            |
|   min  |               1              |
|   Q1   |               1              |
| Median |               1              |
|   Q3   |               1              |
|   max  |               3              |


- **Age vs duration by label:**
![Age vs duration vs label](assets/filtered/age_vs_duration_vs_label.png)

Scatter of fragment duration against patient age, colored by label. The classes overlap substantially in this 2D space, so age and duration alone do not cleanly separate the labels.

- **Spectrogram examples:**
![Spectrogram examples](assets/filtered/spectrogram_examples.png)
