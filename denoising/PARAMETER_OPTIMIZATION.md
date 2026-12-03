# 🎯 Denoising — Parameter optimization of the click removal algorithm

This document describes the **parameter optimization plan** of the transient (click) removal filter of [🧹 Denoising](README.md). Its goal is to replace the current thresholds, **selected by eye** (see [⚙️ Parameters](README.md#️-parameters)), with a phased optimization over mixtures of clean signals and artifacts, like those of [evaluation_denoise.ipynb](README.md#evaluation_denoiseipynb--evaluation-of-the-algorithm).

---

## Table of Contents

- [📐 Score definition](#-score-definition)
    - [Per-artifact quality](#per-artifact-quality)
    - [Global quality](#global-quality)
    - [Number of false positives](#number-of-false-positives)
    - [Score](#score)
    - [Diagnostics](#diagnostics)
- [🔁 Parameter optimization](#-parameter-optimization)
    - [0️⃣ Phase 0 — Preparation](#0️⃣-phase-0--preparation)
    - [1️⃣ Phase 1 — Candidate generation](#1️⃣-phase-1--candidate-generation)
    - [2️⃣ Phase 2 — Feature definition](#2️⃣-phase-2--feature-definition)
    - [3️⃣ Phase 3 — Rule selection](#3️⃣-phase-3--rule-selection)
    - [4️⃣ Phase 4 — Attenuation](#4️⃣-phase-4--attenuation)
    - [5️⃣ Phase 5 — Validation](#5️⃣-phase-5--validation)
- [📋 Status](#-status)

---

## 📐 Score definition

### Per-artifact quality

$$
q_i = \frac{\text{clip}(\text{SNR}_i^{\text{out}}, F, C) - F}{C-F}
$$

where $F=-30$ dB and $C=0$ dB.

### Global quality

$$
Q = \frac{1}{|\mathcal{S}|}\sum_{s\in\mathcal{S}} Q_s, \qquad
Q_s = \frac{1}{|\mathcal{A}| |\mathcal{C}|}\sum_{a\in\mathcal{A}}\sum_{c\in\mathcal{C}} \bar{q}_{s,a,c}
$$

where:

- $Q_s$ is the quality at SNR $s$.
- $\mathcal{S}$ is the set of SNR values.
- $\mathcal{A}$ is the set of artifacts.
- $\mathcal{C}$ is the set of clean signals (every artifact is inserted into every clean signal).
- $\bar{q}_{s,a,c}$ is the mean quality of artifact $a$, for clean signal $c$, at SNR $s$ (mean over the different positions of the artifact):

$$
\bar{q}_{s,a,c} = \frac{1}{N_{a,c}}\sum_{i=1}^{N_{a,c}} q_{s,a,c}^{(i)}
$$

where $N_{a,c}$ is the number of mixtures in which artifact $a$ is inserted into clean signal $c$.

> Each artifact and each clean signal weighs the same, whatever its number of positions $N_{a,c}$.

### Number of false positives

$$
FP = \frac{1}{|\mathcal{C}|}\sum_{c\in\mathcal{C}}\bar{n}_c^{\text{false}}
$$

where $\bar{n}_c^{\text{false}}$ is the mean number of false positives of the mixtures of clean signal $c$, averaged as $Q$ (first over the positions):

$$
\bar{n}_c^{\text{false}} = \frac{1}{|\mathcal{S}| |\mathcal{A}|}\sum_{s\in\mathcal{S}}\sum_{a\in\mathcal{A}} \bar{n}_{s,a,c}^{\text{false}}, \qquad
\bar{n}_{s,a,c}^{\text{false}} = \frac{1}{N_{a,c}}\sum_{i=1}^{N_{a,c}} n_{s,a,c}^{\text{false},(i)}
$$

Each artifact weighs the same, whatever its number of positions $N_{a,c}$.

### Score

$$
S = Q - \lambda\cdot FP
$$

where $\lambda$ is a parameter that penalizes the score according to the detected false positives (see [0.2](#02-penalty-lambda)):

| $\lambda$ | One false positive is worth… |
|:---------:|:-----------------------------|
| 1    | Missing a −30 dB artifact  |
| 0.5  | Missing a −15 dB artifact  |
| 0.25 | Missing a −7.5 dB artifact |

### Diagnostics

- Detection per SNR.
- SNR at 50 % detection.
- Conservation.
- False positives per label.
- Local RMS error of the detected artifacts.

---

## 🔁 Parameter optimization

The optimization is split into 6 phases. Each phase fixes its parameters before moving on to the next one:

| Phase | What it optimizes | Parameters | Metric | Output |
|:-----:|:------------------|:-----------|:-------|:-------|
| **0** | Preparation | — | Score, Q, FP | Tuning/test split, $\lambda$, baseline |
| **1** | Candidate generation | `WAVELET`, `K`, `ENV_SMOOTH`, `MASK_DILATION`, `REF_INNER`, `REF_OUTER` (`MAX_EVENT` fixed) | Candidate recall, load, overflow | C1 |
| **2** | Feature definition | `BG_FACTOR`, `WIDTH_FLOOR_DB`, `EXTEND`, `ISO_WIN`, `Z_WIN`, `AR_ORDER` | Standardized partial ROC-AUC | C2, candidate table and scores |
| **3** | Rule selection | Rule structure and thresholds | $\hat{S}$ (estimated score) | C3 (final rules and thresholds) |
| **4** | Attenuation | `G_FAC`, `GAIN_SMOOTH`, `LOCAL_BG` | $S$ (experiment 1) | C4 (P\*: final parameters) |
| **5** | Validation | — | S, Q, FP | Comparison and generalization |

---

### 0️⃣ Phase 0 — Preparation

#### 0.1. Tuning/test split

75 % tuning / 25 % test (first of 4 folds as test, [get_splits.py](get_splits.py)), grouped by signal and artifact:

- **Signals:** stratified by label.
- **Artifacts:** stratified by duration.

| Set | Tuning | Test | Total |
|:----|:------:|:----:|:-----:|
| **Signals**   | 29 | 9 | 38 |
| **Artifacts** | 23 | 9 | 32 |

Signal × artifact combinations of each set:

| Set | Signals | Artifacts | Combinations |
|:----|:-------:|:---------:|:------------:|
| **Tuning**        | 29 (tuning) | 23 (tuning) | 667 |
| **Test**          | 9 (test)   | 9 (test)   | 81 |
| **New signals**   | 9 (test)   | 23 (tuning) | 207 |
| **New artifacts** | 29 (tuning) | 9 (test)   | 261 |

#### 0.2. Penalty $\lambda$

It is set from an external criterion: **a missed artifact is acceptable if it does not mask the signal, and when in doubt the signal is kept**. So one false positive is worth missing an artifact right at the masking limit $s^*$.

**Masking SNR $s^*$:** the SNR at which an artifact starts to distort the input of the classifier.

- **Masking:** the artifact raises the global RMS peak (moving RMS, 30 ms) by more than 10 % (`err_rms_max_glob_mix` > 10 %).
- $s^*$ = SNR at which 50 % of the mixtures are masked (linear interpolation between the SNR of `SNR_LIST`).

**Cost of missing an artifact at $s^*$**, computed in two ways:

1. **Approximation (ideal elimination):** if the detection left $q = 1$, missing an artifact at SNR $s$ would cost $1 - q(s) = -s/30$ (with $F=-30$ dB and $C=0$ dB), so:

$$
\lambda \approx -\frac{s^*}{30}
$$

2. **Measured:** the detection does not leave $q = 1$ ($q^{\text{det}} < 1$), so the real cost of missing an artifact at SNR $s$ is:

$$
\Delta q_s = \bar{q}^{\text{det}}_s - \bar{q}^{\text{undet}}_s, \qquad \lambda = \Delta q_{s^*}
$$

where:

- $\bar{q}^{\text{det}}_s$ and $\bar{q}^{\text{undet}}_s$ are the mean $q$ of the detected and the undetected artifacts at SNR $s$, averaged as in $Q$ (weighted by the detection of each cell, see [Decomposition of the quality](#decomposition-of-the-quality) in 3.2).
- $\Delta q_{s^*}$ is interpolated linearly between the SNR of `SNR_LIST`.

If $\bar{q}^{\text{det}}_{s^*}$ is close to 1, both values of $\lambda$ are almost equal and the approximation can be kept.

#### 0.3. Baseline

Compute the Score, Q and FP on the tuning set, with the $\lambda$ of [0.2](#02-penalty-lambda).

---

### 1️⃣ Phase 1 — Candidate generation

- **Goal:** almost every artifact that matters should generate some candidate, without an excessive load on the clean signals and without overflowing the artifact. If an artifact does not become a candidate, no rule will be able to detect it later; if its span overflows the artifact, it merges with neighbouring sounds, which degrades its features ([Phase 2](#2️⃣-phase-2--feature-definition)).
- **Optimization of:** `WAVELET`, `K`, `ENV_SMOOTH`, `MASK_DILATION`, `REF_INNER`, `REF_OUTER`. `MAX_EVENT` is screened, but fixed at 140 ms (see the procedure).
- **Metrics:** missing a candidate and overflowing the artifact have very different costs (a missed artifact is lost for good; a wider span only degrades its features, which the rules of [Phase 3](#3️⃣-phase-3--rule-selection) can partly compensate), so they are measured apart and with priority:
    1. **Candidate recall:** recall at each SNR weighted by the cost of missing an artifact at that SNR, over every SNR.
    2. **Load:** candidates per control signal.
    3. **Overflow:** median of $w_i$ over the artifacts with SNR ≤ 0 dB that have some candidate.

**Candidate recall:**

$$
\text{Recall} = \frac{\sum\limits_{s\in\mathcal{S}} c_s\,\text{Recall}_s}{\sum\limits_{s\in\mathcal{S}} c_s}, \qquad c_s = 1 - q(s)
$$

where:

- $\text{Recall}_s$ is the proportion of artifacts with SNR $s$ that have some candidate in their zone $Z_i$ (artifact ± 25 ms).
- $c_s$ is the cost of missing an artifact at SNR $s$, with ideal elimination ([Penalty λ](#02-penalty-lambda)): $-s/30$ between $-30$ and $0$ dB, $0$ above. The measured $\Delta q_s$ can be used instead.

> Missing an artifact at SNR ≥ 0 dB costs nothing, and there most of the candidates in $Z_i$ are background candidates that touch it by chance (recall ≈ 0.54 at 20 dB in the baseline).

**Overflow:**

$$
w_i = \frac{|Z_i|}{|Z_i \cup \text{spans}_i|} = \frac{|Z_i|}{|Z_i| + \text{overflow}_i}
$$

where:

- $\text{spans}_i$ is the union of the candidate spans that touch $Z_i$.
- $\text{overflow}_i = |\text{spans}_i \setminus Z_i|$ is the time of those spans outside the zone.

> $w_i = 1$ if the spans do not leave the zone, $0.5$ if the overflow equals the length of the zone. A span shorter than the zone is not penalized. An isolated click already overflows the zone a little (time resolution of the low bands, `MASK_DILATION`), so $w_i < 1$ even in the best case; this bias is similar for every configuration.

- **Diagnostics:**
    - Median overflow (ms).
    - Weighted candidate recall ($\text{Recall}_w = \frac{1}{N}\sum_i w_i$ over the $N$ artifacts with SNR ≤ 0 dB, with $w_i = 0$ if there is no candidate).
    - Unweighted candidate recall: proportion of artifacts with SNR ≤ 0 dB that have some candidate in $Z_i$.
    - Candidate recall at every SNR, $\text{Recall}_s$, and of each artifact (cost-weighted and unweighted).
    - **Load in the mixtures:** candidates that do not touch $Z_i$ per mixture, averaged as $FP$ ([Number of false positives](#number-of-false-positives)). The false positives of [Phase 3](#3️⃣-phase-3--rule-selection) come from these candidates; a difference with the load shows that the artifact changes the candidates of the rest of the signal.

> `K` moves recall and overflow in opposite directions (a low `K` gives more candidates, but wider spans), and `MASK_DILATION` moves load and overflow in opposite directions (less widening gives more candidates, but narrower ones; the recall barely changes): a single combined number would hide these conflicts.

**Procedure:**

1. **Screening:** each parameter is varied alone. If the metrics do not change, it is fixed.
    - **`MAX_EVENT` is fixed at 140 ms**, although it changes the metrics: it is the limit of the protection of the adventitious sounds, which phase 1 does not measure, and it caps the width of the candidates (a long detection is removed only in its band, while the span of a candidate is the union over the bands), so a search would use it to lower the overflow. It is swept later with the Score.
2. **Search:** two Bayesian optimizations, one after the other, both subject to `REF_INNER` < `REF_OUTER` and `REF_OUTER` − `REF_INNER` ≥ `MAX_EVENT`:
    - **(a) Maximum recall:** maximize the candidate recall (cost-weighted) → recall<sub>max</sub> and its standard error $SE$ (bootstrap grouped by signal and by artifact).
    - **(b) Minimum load:** minimize the load subject to recall ≥ recall<sub>max</sub> − $SE$ and median $w_i$ ≥ median $w_i$ of the baseline.
    - **Safeguard:** if (b) finds no configuration that meets both constraints, recall<sub>max</sub> and $SE$ are recomputed from the configurations of (a) with median $w_i$ ≥ median $w_i$ of the baseline, and (b) is run again.
    - The recall, load and overflow of every evaluated configuration (of every search) are saved.
    - **Nested cross-validation:** the tuning clean signals and artifacts are split into 5 folds (grouped and stratified as the tuning/test split); in fold *k*, the searches and the choice use the signals and artifacts of the other folds, and the C1 of the fold is evaluated (with the baseline) on the signals and artifacts of fold *k* → 5 C1 (stability of the parameters) + 5 validation metrics (optimism). The final C1 comes from the same protocol on the whole tuning set.
3. **Choice:** among all the evaluated configurations (a, b and, with the safeguard, b2) that meet the constraints of (b), the one with the minimum load → **C1**. The load–overflow Pareto front of those configurations is used to check it (e.g. whether a little more load would give much less overflow).

> **Tolerance $SE$:** the recall of the baseline has $SE$ = 0.0041 (2000 resamples of signals and artifacts), so differences of recall smaller than $SE$ cannot be told apart from the sampling of signals and artifacts (1-SE rule, as in the [backward pruning](#34-backward-pruning)). In terms of the Score, giving up 0.004 of recall costs at most $0.004 \cdot \sum_s c_s / |\mathcal{S}| \approx 0.001$ of $Q$.
>
> **Overflow only in (b):** recall<sub>max</sub> is the maximum recall, whatever the overflow and the load, so the recall keeps its priority. If that maximum is only reached with wide spans, no configuration with little overflow comes close to it and (b) has no solution, hence the safeguard.
>
> **Range and constraints:** the search ranges are those of each parameter alone; the constraints apply to the whole configuration. A value that alone does not meet a constraint (e.g. `ENV_SMOOTH` = 2 ms: median $w_i$ = 0.849) can meet it together with other values, so it stays in the range.

**`REF_OUTER` − `REF_INNER` ≥ `MAX_EVENT`:** the reference is the median of two windows of `REF_OUTER` − `REF_INNER`, one at each side, so in an event longer than `REF_OUTER` the reference rises at the edges and only the center is detected (2·`REF_OUTER` − L for a flat event of length L < `REF_INNER` + `REF_OUTER`; longer events are not detected at all). With windows shorter than `MAX_EVENT`, that center can be shorter than `MAX_EVENT`: the event loses the protection of long events and becomes a short candidate.

**Outputs:**

- Screening plots.
- History of the searches of each run: recall, load and overflow of each configuration in the order of evaluation, with the best feasible configuration so far and the best recall of (a).
- Recall–load and load–overflow Pareto fronts, with the constraints of (b) and the chosen point.
- Nested cross-validation: C1 − baseline on the training and validation mixtures of each fold, optimism, and mean ± SD over the folds; stability of the parameters of C1 across the folds.
- C1.

**C1** (whole tuning set; search (b2), trial 289):

| Parameter | Baseline | C1 |
|:----------|:--------:|:--:|
| `WAVELET`       | db4    | db8      |
| `K`             | 5      | 5.50     |
| `ENV_SMOOTH`    | 4 ms   | 15.8 ms  |
| `MASK_DILATION` | 15 ms  | 8.8 ms   |
| `REF_INNER`     | 100 ms | 36.1 ms  |
| `REF_OUTER`     | 400 ms | 233.1 ms |
| `MAX_EVENT`     | 140 ms | 140 ms (fixed) |

| Metric | Baseline | C1 | Validation: C1 − baseline (mean ± SD over the 5 folds) |
|:-------|:--------:|:--:|:------------------------------------------------------:|
| Candidate recall                | 0.986   | 0.993   | +0.010 ± 0.011 |
| Load (candidates per control)   | 7.4     | 3.3     | −1.8 ± 2.7     |
| Median $w_i$                    | 0.860   | 0.876   | +0.005 ± 0.025 |
| Unweighted recall (SNR ≤ 0 dB)  | 0.943   | 0.962   | +0.025 ± 0.017 |
| Median overflow                 | 15.3 ms | 13.3 ms | −0.6 ± 2.8 ms  |

---

### 2️⃣ Phase 2 — Feature definition

- **Goal:** measure each feature so that it separates the artifacts from the rest as well as possible. The candidates are those of C1 and do not change.
- **Optimization of:**

| Feature | Parameters |
|:--------|:-----------|
| **Width** (`width_med`, `width_max`) | `BG_FACTOR`, `WIDTH_FLOOR_DB`, `EXTEND` |
| **Isolation** (`isolation`) | `ISO_WIN` |
| **Impulsiveness** (`z_max`) | `Z_WIN`, `AR_ORDER` |

- **Metric:** standardized partial ROC-AUC with a false positive rate ≤ 0.1, over all the candidates of the tuning mixtures, between:
    - **Artifacts (positives):** each artifact $i$ with some candidate in its zone $Z_i$ (artifact ± 25 ms). Its value is the most artifact-like among those candidates (the narrowest width, the highest isolation or $z_{\max}$): with a threshold, the artifact is detected if any of its candidates is.
    - **Rest (negatives):** the candidates of the mixtures that do not touch $Z_i$ (those that give the false positives of $FP$).

**Weights** (averaged as $Q$ and $FP$):

$$
v_i = \frac{c_s}{N_{a,c}} \ \text{(artifact)}, \qquad v_j = \frac{1}{N_{a,c}} \ \text{(rest)}, \qquad c_s = 1 - q(s)
$$

where $c_s$ is the cost of missing an artifact at SNR $s$, as in the candidate recall ([Phase 1](#1️⃣-phase-1--candidate-generation)): the artifacts with SNR ≥ 0 dB weigh 0.

**Weighted ROC curve:** for a threshold $t$ on the feature $x$ (with its sign: $-x$ for the widths):

$$
\text{TPR}(t) = \frac{\sum\limits_{i\in\mathcal{P}} v_i\,\mathbb{1}[x_i \geq t]}{\sum\limits_{i\in\mathcal{P}} v_i}, \qquad
\text{FPR}(t) = \frac{\sum\limits_{j\in\mathcal{N}} v_j\,\mathbb{1}[x_j \geq t]}{\sum\limits_{j\in\mathcal{N}} v_j}
$$

where $\mathcal{P}$ are the artifacts and $\mathcal{N}$ the rest.

**Region of the ROC curve** of each feature, according to its use in the click rules:

- **Selectors** (`isolation`, `z_max`; conditions ≥): low false positive rate, $\text{FPR} \leq \text{FPR}_{\max} = 0.1$ (how many artifacts are detected before the rest).
- **Vetoes** (`width_med`, `width_max`; conditions ≤): high sensitivity, $\text{TPR} \geq \text{TPR}_{\min} = 0.9$ (how much of the rest is removed while almost every artifact is kept).

**Standardized partial AUC** (McClish, 1989):

$$
\text{pAUC} = \int_0^{\text{FPR}_{\max}} \text{TPR}\; d\,\text{FPR}, \qquad
\text{sAUC} = \frac{1}{2}\left(1 + \frac{\text{pAUC} - \text{FPR}_{\max}^2/2}{\text{FPR}_{\max} - \text{FPR}_{\max}^2/2}\right)
$$

**High sensitivity** (Jiang et al., 1996): the same sAUC, with $1 - \text{TPR}_{\min}$ instead of $\text{FPR}_{\max}$ and the area

$$
\text{pAUC}_{\text{sens}} = \int_{\text{TPR}_{\min}}^{1} \left(1 - \text{FPR}\right) d\,\text{TPR}
$$

which is the pAUC with the classes swapped and the sign of $x$ changed.

sAUC = 0.5: no better than chance; sAUC = 1: perfect separation in the region. **Metric of each group:** mean sAUC of its features (width: `width_med` and `width_max`).

**Baselines:** the default parameters of the features, with the candidates of the baseline and with those of C1.

**Procedure:**

1. **Search:** a Bayesian optimization (Optuna TPE) of each group separately, maximizing its metric (the metric of a group only depends on its own parameters). The candidates are those of C1; the first configuration evaluated is the default one (baseline).

   | Group | Parameter | Default | Search range | Scale | Configurations |
   |:------|:----------|:-------:|:------------:|:-----:|:--------------:|
   | **Width**         | `BG_FACTOR`      | 2      | [1, 8]        | Log     | 60 |
   |                   | `WIDTH_FLOOR_DB` | 20 dB  | [6, 40] dB    | Linear  |    |
   |                   | `EXTEND`         | 2 FWHM | [0, 4] FWHM   | Linear  |    |
   | **Isolation**     | `ISO_WIN`        | 100 ms | [20, 500] ms  | Log     | 20 |
   | **Impulsiveness** | `Z_WIN`          | 100 ms | [20, 500] ms  | Log     | 40 |
   |                   | `AR_ORDER`       | 20     | [1, 40]       | Integer |    |

   - **Nested cross-validation:** the same 5 folds as in [Phase 1](#1️⃣-phase-1--candidate-generation); in fold *k*, the search uses the signals and artifacts of the other folds, and its best configuration is evaluated (with the baseline) on those of fold *k* → 5 C2' of each group (stability of the parameters) + 5 validation metrics (optimism). The final C2' comes from the same search on the whole tuning set.
2. **Choice:** the configuration with the best metric of each group → **C2'**. C1 together with C2' → **C2**.
3. **Full run:** run of the filter on the tuning set with C2.

**Outputs:**

- History of the search of each run: metric of each configuration in the order of evaluation.
- Metric vs value (for each parameter).
- Nested cross-validation: best − baseline on the training and validation mixtures of each fold, optimism, and mean ± SD over the folds; stability of the parameters of C2' across the folds.
- C2.
- Candidate table: features of every candidate.
- Scores: $q$, detection and false positives of every mixture, needed for $\hat{S}$ in [Phase 3](#3️⃣-phase-3--rule-selection).

**C2'** (whole tuning set, run `all` of each group):

| Group | Parameter | Default | C2' | Folds |
|:------|:----------|:-------:|:---:|:------|
| **Width**         | `BG_FACTOR`      | 2      | 1.02      | 1.02–1.03 |
|                   | `WIDTH_FLOOR_DB` | 20 dB  | 6.4 dB    | 6.4–6.6 dB |
|                   | `EXTEND`         | 2 FWHM | 3.98 FWHM | 3.98 FWHM |
| **Isolation**     | `ISO_WIN`        | 100 ms | 493.4 ms  | 493.4 ms |
| **Impulsiveness** | `Z_WIN`          | 100 ms | 108.5 ms          | 111–191 ms |
|                   | `AR_ORDER`       | 20     | 6                 | 1–7 |

| Group | Feature | Default | C2' | Validation: C2' − default (mean ± SD over the 5 folds) |
|:------|:--------|:-------:|:---:|:------------------------------------------------------:|
| **Width**         | `width_med` (sAUC) | 0.576 | 0.643 | |
|                   | `width_max` (sAUC) | 0.492 | 0.500 | |
|                   | Metric             | 0.534 | 0.572 | +0.037 ± 0.020 |
| **Isolation**     | `isolation` (sAUC) | 0.781 | 0.840 | +0.052 ± 0.072 |
| **Impulsiveness** | `z_max` (sAUC)     | 0.918 | 0.943 | +0.012 ± 0.054 |

- **Width:** the floor of C2' is the peak − 6 dB (a FWHM-like width without the tails), and with it `BG_FACTOR` has almost no effect: the floor $0.5 \cdot$ peak is above $\texttt{BG\_FACTOR} \cdot$ reference while `BG_FACTOR` ≲ `K`/2. `width_max` is at the level of chance (sAUC ≈ 0.50 in every configuration; full AUC 0.31 < 0.5: the artifacts have a larger `width_max`, as they are detected in more low bands).
- **Range limits:** the trends are monotonic but flatten close to the limits; the ranges were not extended.
- The searches of every fold evaluate the same configurations at the start (same seed), so equal C2' across the folds (width, isolation) do not prove stability.

**Full run** (tuning set, $\lambda = 0.21$): candidate table of C2 (104 408 candidates) and scores of every mixture with C2, compared with the baseline. The rules are still those of the current version (selected by eye), so the differences come from the candidates and the features:

| | Baseline | C2 | Δ |
|:--|:--:|:--:|:--:|
| $S$ | 0.8987 | 0.9089 | +0.0102 |
| $Q$ | 0.9176 | 0.9197 | +0.0021 |
| $FP$ | 0.090 | 0.052 | −0.038 |
| $1 - Q$: missed artifacts | 0.0335 | 0.0400 | +0.0065 |
| $1 - Q$: imperfect attenuation | 0.0489 | 0.0402 | −0.0086 |
| SNR at 50 % detection | −7.2 dB | −9.4 dB | −2.2 dB |
| NMSE of the controls (median) | −53.8 dB | −57.2 dB | −3.5 dB |

- **Check:** the detection and the false positives recomputed from the candidate table are those of the full run in 100 % of the mixtures and controls.
- **False positives:** fewer, mainly in Rhonchi (0.156 → 0 per mixture).
- **Detection:** lower at −10 and −5 dB (−0.13 and −0.14): 1905 mixtures lost vs 756 gained. The detected artifacts are better attenuated ($\bar{q}^{\text{det}}_s$ +0.05 at −30 dB).
- $\bar{q}^{\text{undet}}_s = q(s)$ exactly at every SNR: the filter does not touch the undetected artifacts (as assumed in the [imputation](#imputation)).
- **Scores of each cell** (inputs of $\hat{S}$): 5336 cells, 1289 always detected, 2667 never detected and 1380 partly detected.

---

### 3️⃣ Phase 3 — Rule selection

- **Goal:** define the rule matrix: 4 cases × 8 features (see [6️⃣ Click rules](README.md#6️⃣-click-rules)).
- **C2:** the current rules (v4, [6️⃣ Click rules](README.md#6️⃣-click-rules)) with the candidates and features of C2, those of the full run: $\hat{S} = S = 0.9089$.
- **T0:** best set of thresholds of the whole tuning set in the provisional optimization ([3.2](#32-provisional-optimization)), the rules from which [3.3](#33-importance-of-each-condition) and [3.4](#34-backward-pruning) start.
- **T\*** and **T1:** best step and step chosen (1-SE rule) by the backward pruning ([3.4](#34-backward-pruning)).
- **C3:** final rules and thresholds ([3.5](#35-final-thresholds)): C2 with the click rules of C3.

#### 3.0. Descriptive analysis

Features of the candidates of C2 (candidate table of the [full run](#2️⃣-phase-2--feature-definition)) in the tuning mixtures, in two classes (unweighted):

- **Artifacts:** the candidates that touch $Z_i$, in the mixtures with SNR < 0 dB (13 578). Those of SNR ≥ 0 dB are left out: missing them costs nothing ($q = 1$) and most of them are events of the clean signal.
- **Rest:** the candidates out of $Z_i$, at any SNR (80 644).

**Outputs:** statistics of each feature per class (`describe`, CV, skewness, kurtosis), distributions (histogram + kernel density), pairwise scatter plots and Spearman correlation matrix (artifacts, rest and all).

| Feature | Median (artifacts / rest) | Separation |
|:--------|:-------------------------:|:-----------|
| `z_max`     | 12.4 / 2.8   | Best: rest almost all in 2–4; `z_max` > 6 keeps 74 % of the artifacts and 2.4 % of the rest (> 30: 27 % / 0 %) |
| `isolation` | 7.4 / 1.6    | Good: ≥ 12 keeps 40 % / 0.7 % |
| `bands`     | 7 / 2        | Moderate: 63 % of the rest has 1–2 bands, but both tails overlap |
| `r_med`, `r_max` | 17.6 / 12.4, 59 / 41 | None by themselves: loud events of the clean signal are as strong as the artifacts |
| `width_med` | 15.6 / 19.5 ms | Veto: ≤ 25 ms keeps 89 % of the artifacts and 69 % of the rest |
| `width_max` | 32.4 / 23.7 ms | Inverted: the artifacts are wider (detected in more low bands); ≤ 35 ms keeps 58 % / 82 % |
| `misalign`  | 0.12 / 0     | Dominated by `bands`: 0 by definition with 1 band (66 % of the rest is 0) |

- **Pairs:** in `z_max` vs `r_med` / `r_max` the rest is a horizontal band (any intensity, low `z_max`) and the artifacts a diagonal: intensity only helps together with `z_max`.
- **Correlation:** within the artifacts, `bands`, `r_med`, `r_max`, `z_max` and `isolation` are correlated (0.65–0.76: all grow with the loudness of the artifact); in the rest, `z_max` is almost independent of the intensity, and `width_med`–`width_max` are correlated (0.80, few bands).
- **Hard artifacts:** low `z_max`, low `isolation` and few bands, overlapping the rest; mostly at −10 and −5 dB (`z_max` ≤ 5: 28 % and 46 % of their artifacts), the SNR where C2 detects less ([full run](#2️⃣-phase-2--feature-definition)).
- **Repetition:** the 80 644 candidates of the rest come from ~13 900 distinct spans (each event of a clean signal is repeated in every combination of artifact, position and SNR): the bootstrap must be grouped by signal and artifact.

#### 3.1. Univariate analysis

For each case:

**1. Filter with the main condition of the case:** among the candidates, keep only those that meet the main condition of each case (threshold of C2):

| Case | Main condition |
|:-----|:---------------|
| Broadband click | `bands` ≥ 6 |
| Impulsive click | `z_max` > 30 |
| Isolated transient | `isolation` ≥ 12 |
| Aligned transient | `misalign` ≤ 0.3 |

**2. Minimum condition:** there must be enough candidates of both classes to compute the AUC reliably. The standard error of the AUC is:

$$
SE = \sqrt{\frac{n_1 + n_0 + 1}{12n_1n_0}}
$$

So, to distinguish the AUC by 0.1 ($|AUC - 0.5|\geq 0.1$) at 99.7 %, it must hold that:

$$
3\cdot SE \leq 0.1 \Longrightarrow SE \leq \frac{0.1}{3} \approx 0.033 \approx 0.03
$$

- If $SE \leq 0.03$ is not met, relax the filter to cover one more percentile of the data (quantile of the main feature in all the candidates), and repeat, down to no filter (relaxation limit).

> **Analytic SE:** the formula assumes independent candidates, so it only checks how many candidates of each class there are. The candidates are not independent (each event of a clean signal is repeated in every combination of artifact, position and SNR), but the SE of the bootstrap grouped by signal and by artifact cannot be used here: with only 29 clean signals it is already 0.044 with all the candidates, so no filter could meet the criterion. The dependence is taken into account in the prefilter.

**3. Prefilter:** for each of the other 7 features, compute the AUC in the filter and its $SE_{\text{boot}}$ (bootstrap grouped by signal and by artifact: clean signals and artifacts resampled independently, 1000 replicates). The condition is added if:

$$
\textbf{Condition added:}\quad |AUC - 0.5| \geq \max(0.1,\ 3 \cdot SE_{\text{boot}})
$$

| AUC | Interpretation | Condition |
|:----|:---------------|:---------:|
| $> 0.5$ | Artifacts have higher values | ≥ |
| $< 0.5$ | Artifacts have lower values | ≤ |
| $\|AUC - 0.5\| < \max(0.1,\ 3 \cdot SE_{\text{boot}})$ | The distributions overlap and the feature does not help in this case | Not added |

At the relaxation limit, the conditions of C2 that do not reach the margin are kept (the pruning will decide whether they are redundant).

**Filters:**

| Case | Filter | Artifacts / Rest |
|:-----|:-------|:----------------:|
| Broadband click | `bands` ≥ 6 | 8645 / 9053 |
| Impulsive click | `z_max` ≥ 14.2 (relaxed 3 percentiles: with `z_max` > 30 there is no rest) | 6283 / 185 |
| Isolated transient | `isolation` ≥ 12 | 5440 / 562 |
| Aligned transient | `misalign` ≤ 0.3 | 12540 / 74383 |

**Directions of the thresholds** (AUC in brackets; **main**: main condition; —: not added):

| Case | `bands` | `r_med` | `r_max` | `z_max` | `isolation` | `width_med` | `width_max` | `misalign` |
|:-----|:-------:|:-------:|:-------:|:-------:|:-----------:|:-----------:|:-----------:|:----------:|
| Broadband click | **main** | ≥ (0.72) | — (0.38) | ≥ (0.96) | ≥ (0.82) | — (0.46) | — (0.51) | — (0.54) |
| Impulsive click | ≥ (0.68) | ≥ (0.78) | — (0.60) | **main** | ≤ (0.35) | ≤ (0.18) | ≤ (0.22) | ≤ (0.18) |
| Isolated transient | ≥ (0.72) | ≥ (0.83) | — (0.49) | ≥ (0.79) | **main** | ≤ (0.01) | ≤ (0.13) | ≤ (0.01) |
| Aligned transient | ≥ (0.85) | — (0.59) | — (0.61) | ≥ (0.94) | ≥ (0.85) | — (0.43) | ≥ (0.70) | **main** |

#### 3.2. Provisional optimization

- **Goal:** estimate the Score of a rule set from its detections on the candidate table, without running the filter. Same mean as $Q$ ([Global quality](#global-quality)), with the quality of each cell $k = (s, a, c)$ split into its detected and undetected parts:

$$
\hat{S} = \frac{1}{|\mathcal{S}| |\mathcal{A}| |\mathcal{C}|}\sum_{s\in\mathcal{S}}\sum_{a\in\mathcal{A}}\sum_{c\in\mathcal{C}}\left[\widehat{\text{Det}}_{s,a,c}\cdot \hat{q}^{\text{det}}_{s,a,c} + \left(1-\widehat{\text{Det}}_{s,a,c}\right)\cdot \hat{q}^{\text{undet}}_{s,a,c}\right] - \lambda \cdot \widehat{FP}
$$

where:

- $\widehat{\text{Det}}_{s,a,c}$ is the fraction of the $N_{a,c}$ positions of the cell detected by the rules.
- $\hat{q}^{\text{det}}_{s,a,c}$ and $\hat{q}^{\text{undet}}_{s,a,c}$ are the quality of the detected and the undetected positions of the cell used by $\hat{S}$: the values $\bar{q}_k^{\text{det}}$ and $\bar{q}_k^{\text{undet}}$ measured in the full run of [Phase 2](#2️⃣-phase-2--feature-definition) ([Decomposition of the quality](#decomposition-of-the-quality)), or imputed when missing ([Imputation](#imputation)). They do not depend on the rules: only $\widehat{\text{Det}}_{s,a,c}$ and $\widehat{FP}$ change.
- $\widehat{FP}$ is the number of false positives with the rules, averaged as $FP$.

##### Decomposition of the quality

$\hat{S}$ only uses the cell level; the aggregated means are used for $\lambda$ ([0.2](#02-penalty-lambda)) and the [imputation](#imputation).

**Cell:** if $p_k$ is the fraction of the positions of cell $k$ detected in the full run, and $\bar{q}_k^{\text{det}}$ and $\bar{q}_k^{\text{undet}}$ are the mean $q$ of its detected and undetected positions:

$$
\bar{q}_k = p_k\cdot \bar{q}_k^{\text{det}} + (1-p_k)\cdot \bar{q}_k^{\text{undet}}
$$

The term in brackets of $\hat{S}$ is this decomposition with $p_k$ replaced by $\widehat{\text{Det}}_{s,a,c}$, keeping $\bar{q}_k^{\text{det}}$ and $\bar{q}_k^{\text{undet}}$ from the full run. With the detections of the full run, $\hat{S} = S$ exactly. With other rules, $\hat{S}$ is an approximation: it assumes that only the fraction of detected positions changes, but the real $q$ of the cell can also change (e.g. the positions that become detected may be harder to attenuate than those already detected). The real $S$ is computed in the [full run](#36-full-run).

**Aggregated means** (per artifact $\bar{q}_{s,a}$, per SNR $\bar{q}_s$): weighted mean of the detected ($\mathcal{D}$) or undetected ($\mathcal{U}$) mixtures, each one with its weight in $Q$:

$$
w_i = \frac{1}{N_{a,c}}, \qquad
\bar{q}^{\text{det}} = \frac{\sum\limits_{i\in\mathcal{D}} w_i\, q_i}{\sum\limits_{i\in\mathcal{D}} w_i}, \qquad
\bar{q}^{\text{undet}} = \frac{\sum\limits_{i\in\mathcal{U}} w_i\, q_i}{\sum\limits_{i\in\mathcal{U}} w_i}
$$

With these weights, the decomposition also holds per SNR, with $\text{Det}_s$ the mean over $a, c$ of $p_k$:

$$
Q_s = \text{Det}_s\cdot \bar{q}^{\text{det}}_s + \left(1-\text{Det}_s\right)\cdot \bar{q}^{\text{undet}}_s
$$

##### Imputation

A value is missing when an artifact is never detected (or never missed) in a cell in the full run, but the new rules do detect (or miss) it. Each value used by $\hat{S}$ is taken from the closest level with data:

- **$\hat{q}^{\text{undet}}_{s,a,c}$:** $\bar{q}_k^{\text{undet}}$; if missing, the filter does not touch the zone of the artifact, so $\text{SNR}^{\text{out}} = s$ and $\hat{q}^{\text{undet}}_{s,a,c} = q(s)$ (checked in the full run of [Phase 2](#2️⃣-phase-2--feature-definition)).
- **$\hat{q}^{\text{det}}_{s,a,c}$:** $\bar{q}_k^{\text{det}}$; if missing, $\bar{q}^{\text{det}}_{s,a}$ (same artifact in the other clean signals); if the artifact is not detected in any clean signal at that SNR, $\bar{q}^{\text{det}}_s$.

> If the full run gives $q^{\text{det}}$ of every mixture (forcing the attenuation of its candidate), no imputation is needed.

**Procedure** ([search_thresholds.py](search_thresholds.py)):

1. **Structure:** the conditions that passed the prefilter ([3.1](#31-univariate-analysis)): 23 thresholds (4 + 7 + 7 + 5). Each one is searched in a range that includes the value that switches it off (met by every candidate):

   | Condition | Range | Condition | Range |
   |:----------|:------|:----------|:------|
   | `bands` ≥ | 1–10 (integer) | `width_med` ≤ | 5–110 ms |
   | `r_med` ≥ | 5.5–250 (log) | `width_max` ≤ | 5–130 ms |
   | `z_max` ≥ | 0.3–150 (log) | `width_max` ≥ | 1–90 ms |
   | `isolation` ≥ | 0.01–100 (log) | `misalign` ≤ | 0–5.5 |
   | `isolation` ≤ | 1–2000 (log) | | |

   The **border rule** (`z_max` > 20 closer than 10 ms to a border) is fixed: the artifacts are never inserted at a border (only 468 of the 49 636 border candidates touch $Z_i$), so $\hat{S}$ would only see its false positives. It must be tuned with artifacts at the borders.
2. **Search:** Bayesian optimization (Optuna TPE, multivariate) maximizing $\hat{S}$, 500 sets of thresholds per run (50 random). The first one is the **start set**: the thresholds of C2 for the conditions that C2 also has, the others switched off.
3. **Cross-validation:** 5-fold nested cross-validation (folds of phase 1) → 5 sets of thresholds + 5 values of $\hat{S}$ on validation; the run on the whole tuning set gives **T0**.

> **Check:** with the rules of C2, $\hat{S} = S$ of the full run exactly (whole tuning set and every fold).

**Results:**

| | $\hat{S}$ | $\hat{Q}$ | $\widehat{FP}$ | Detection |
|:--|:--:|:--:|:--:|:--:|
| **C2** | 0.9089 | 0.9197 | 0.052 | 0.361 |
| **Start set** | 0.9080 | 0.9236 | 0.074 | 0.395 |
| **T0** | 0.9163 | 0.9302 | 0.066 | 0.451 |

Nested cross-validation, best set of each fold − C2 (mean ± SD over the folds):

| | Training | Validation |
|:--|:--:|:--:|
| $\Delta\hat{S}$ | +0.010 ± 0.002 | −0.006 ± 0.013 |
| $\Delta\hat{Q}$ | +0.008 ± 0.003 | +0.009 ± 0.003 |
| $\Delta\widehat{FP}$ | −0.011 ± 0.020 | +0.072 ± 0.067 |

- **No validated gain:** worse than C2 on validation in 3 of the 5 folds (optimism +0.016 ± 0.014).
- **The quality generalizes, the false positives do not:** $\hat{Q}$ improves on validation in every fold, but $\widehat{FP}$ increases in folds 1, 2 and 5 (+0.09 to +0.14): with ~24 training clean signals, the thresholds learn which events of those signals must not be removed.
- **Unstable thresholds:** they change by orders of magnitude between folds, and several conditions are switched on or off depending on the fold; many sets reach $\hat{S}$ within ±0.01 of C2 (flat landscape).
- **The cases lose their identity:** T0 practically switches off (met by ≥ 99 % of the candidates) the main conditions of the isolated transient (`isolation` ≥ 0.046) and of the aligned transient (`misalign` ≤ 2.6), and 4 others.

#### 3.3. Importance of each condition

On T0; the ablations also on the validation mixtures of each fold, with its own best set:

| Measure | Definition |
|:--------|:-----------|
| **Unique rejections** | Number of candidates that this condition rejects and that no other rule catches (they become clicks when it is disabled): artifacts (in $Z_i$, SNR < 0 dB) and rest (false positives) |
| **Ablation** | $\Delta\hat{S}$ when it is disabled: $\hat{S}$ without the condition − $\hat{S}$ with it (> 0: removing it improves $\hat{S}$), and its parts $\Delta\hat{Q}$ and $\Delta\widehat{FP}$ |
| **Stability** | Variability of the threshold across folds: strictness of the threshold of each fold (position in its search range: 0 switched off, 1 strictest end), its SD and the number of folds where the condition is (almost) switched off |
| **Unique detections per case** | Number of artifacts (mixtures with SNR < 0 dB) detected by that case and by no other; also its false positives and $\Delta\hat{S}$ when the whole case is removed |

**Results (T0):**

| Case | Detections (only this case) | False positives (only this case) | $\Delta\hat{S}$ without the case |
|:-----|:--:|:--:|:--:|
| Broadband click | 1207 (0) | 0 (0) | 0.0000 |
| Impulsive click | 139 (41) | 2 (2) | −0.0002 |
| Isolated transient | 10 400 (8997) | 1766 (1766) | −0.1469 |
| Aligned transient | 128 (6) | 1 (1) | 0.0000 |

| Condition | $\Delta\hat{S}$ | $\Delta\hat{Q}$ | $\Delta\widehat{FP}$ | Unique rejections (artifacts / rest) |
|:----------|:--:|:--:|:--:|:--:|
| Isolated transient: `bands` ≥ 4 | −0.116 | +0.008 | +0.592 | 2060 / 15 791 |
| Impulsive click: `r_med` ≥ 18 | −0.016 | +0.003 | +0.090 | 452 / 2390 |
| Isolated transient: `misalign` ≤ 0.63 | −0.010 | +0.001 | +0.050 | 91 / 1335 |
| Aligned transient: `width_max` ≥ 62 ms | −0.003 | +0.000 | +0.015 | 31 / 403 |

- **One effective rule:** the isolated transient makes 86 % of the detections alone and all the false positives; broadband is redundant (all its detections are also made by the transient). The "isolated transient" of T0 is not isolated: it is a narrow, aligned transient in several bands (`bands` ≥ 4, `misalign` ≤ 0.63, `width_med` ≤ 39 ms).
- **The conditions that matter are vetoes of false positives:** the 4 above. Removing one gains little quality ($\Delta\hat{Q}$ ≤ 0.008) and adds many more false positives ($\lambda\cdot\Delta\widehat{FP}$ up to 0.12).
- **19 of the 23 conditions are redundant** ($\Delta\hat{S}$ ≈ 0): a rejected artifact does not change $\hat{S}$ if its mixture is already detected by another candidate. Two of them even improve $\hat{S}$ when removed (isolated transient `r_med` ≥ 6.45: +0.0005; impulsive `isolation` ≤ 3.1: +0.0002): T0 is not a local optimum.
- **Validation:** each fold relies on different conditions (means close to 0 with SD larger than the mean, e.g. aligned `bands` ≥: −0.033 ± 0.071), and the `bands` ≥ of the isolated transient, decisive in T0, does not matter in the folds (+0.0002). The solutions of the folds differ in structure, not only in thresholds.
- **Stability:** SD of the strictness 0.14–0.43 (≈ 0.29 for thresholds drawn at random): the thresholds are not determined by the data. Switched off in ≥ 3 folds: impulsive `isolation` ≤, `width_med` ≤, `width_max` ≤ and `misalign` ≤; isolated transient `width_max` ≤; aligned transient `misalign` ≤.
- **For the pruning:** many conditions can be removed without any change (the whole broadband case and most of the impulsive one), so the pruning curve starts flat and the ties ($\Delta\hat{S}$ = 0) need a tie-break rule.

#### 3.4. Backward pruning

Starting from the 23 conditions of [3.2](#32-provisional-optimization), each step ([prune_thresholds.py](prune_thresholds.py)):

1. **Optimization:** search of the thresholds of the current structure as in 3.2 (5 folds + all, 500 sets per run). The first set of each run is its best set of the previous step without the removed condition.
2. **Importance:** ablation of each condition ($\Delta\hat{S}$, [3.3](#33-importance-of-each-condition)) on the validation mixtures of each fold, with its own best set.
3. **Pruning:** remove the condition with the highest mean $\Delta\hat{S}$ over the folds (ties: $\Delta\hat{S}$ on the whole tuning set, then the threshold closest to switched off). The main condition of a case is only removable when it is the last condition of its case (then the case is removed).
4. **Repeat** until a single condition remains (23 steps).

**1-SE rule (paired):** every step is evaluated on the same validation mixtures, so each one is compared fold by fold with the best step, **T\*** (highest mean $\hat{S}$ on validation). This removes the different difficulty of the folds ($\hat{S}$ of C2 on validation: 0.88–0.92).

**Difference with T\*** in fold $k$:

$$
d_k = \hat{S}_k - \hat{S}_k^{T^*}
$$

**Within 1 SE of T\***, with $K = 5$ folds:

$$
\bar{d} + \frac{\text{SD}(d)}{\sqrt{K}} \geq 0
$$

**Choice:** the step within 1 SE of T\* with the fewest conditions, **T1**; its thresholds are the best set of its run all.

**Results** ($\hat{S}$ on validation: mean over the folds; differences fold by fold, mean ± SE):

| | Conditions | $\hat{S}$ (whole tuning set) | $\hat{S}$ (validation) | − C2 (validation) |
|:--|:--:|:--:|:--:|:--:|
| **C2** | 15 | 0.9089 | 0.9066 | — |
| **T0** (step 0) | 23 | 0.9163 | 0.9006 | −0.0060 ± 0.0059 |
| **T\*** (step 11) | 12 | 0.9180 | 0.9130 | +0.0064 ± 0.0060 |
| **T1** (step 14) | 9 | 0.9180 | 0.9066 | −0.0000 ± 0.0084 |

- **No structure improves C2 on validation:** T\* is only 1 SE above it (and it is the maximum of 23 noisy steps); T1 is equal.
- **Flat on the whole tuning set:** $\hat{S}$ of the run all stays at 0.914–0.919 from 23 down to 2 conditions; only the last step (aligned: `misalign` alone) collapses ($\widehat{FP}$ 1.10). On validation, $\hat{S}$ oscillates ±0.01 without a trend.
- **Rules of T1:** 4 of its 9 thresholds are (almost) switched off, among them the main conditions of the isolated and the aligned transient. The effective rules are broadband `bands` ≥ 3 and `r_med` ≥ 13, impulsive `z_max` ≥ 6.9, isolated transient `r_med` ≥ 173 and aligned transient `z_max` ≥ 42. The thresholds of the folds vary a lot (e.g. isolated transient `r_med` 9–173, aligned transient `z_max` 7–71).
- **Cases of T1:** the impulsive click makes 1923 detections that no other case makes and the broadband click 648; the isolated and the aligned transients detect nothing alone and have no false positives of their own.
- **Main conditions switched off:** they can only be removed last, so the cases lose their identity (as in T0), and the ablation of their other conditions leaves a case met by every candidate ($\Delta\hat{S}$ ≈ −0.2, e.g. aligned transient `z_max`), which is not their real importance.

#### 3.5. Final thresholds

**Structure:** T1 without its (almost) switched off conditions and without the isolated and aligned transients (they detect nothing alone; aligned `z_max` ≥ 42 is contained in impulsive `z_max` ≥ 6.9): 3 thresholds. On the whole tuning set, $\hat{S}$ does not change (0.9180).

| Case | Conditions |
|:-----|:-----------|
| Broadband click | `bands` ≥ $b$, `r_med` ≥ $r$ |
| Impulsive click | `z_max` ≥ $z$ |

The border rule is fixed (`z_max` > 20).

**Procedure** ([grid_thresholds.py](grid_thresholds.py)):

1. **Grid:** `bands` 1–10 × 100 values of `r_med` (5.5–250) × 100 values of `z_max` (0.3–150), both in log scale; $\hat{S}$ of every point. Nested cross-validation as in 3.2 (5 folds + all).
2. **Choice:** the best point $g^*$, the highest $\hat{S}$. On the whole tuning set it gives **C3**.
3. **Region within 1 SE of the best point** (diagnostic of the flatness of the optimum; paired, as in 3.4), with the SE of a bootstrap grouped by clean signal and by artifact (resampled independently, 500 replicates, the same for every point).

**Difference with the best point:**

$$
d(g) = \hat{S}(g) - \hat{S}(g^*)
$$

**Within 1 SE:**

$$
d(g) + SE\big(d(g)\big) \geq 0
$$

**Results:**

| | Thresholds (whole tuning set) | $\hat{S}$ (whole tuning set) | − C2 (validation) | − T1 (validation) |
|:--|:--|:--:|:--:|:--:|
| **C2** | 15 conditions | 0.9089 | — | — |
| **T1** | 9 conditions | 0.9180 | −0.0000 ± 0.0084 | — |
| **C3** | `bands` ≥ 3, `r_med` ≥ 12.8, `z_max` ≥ 6.92 | 0.9181 | +0.0040 ± 0.0072 | +0.0041 ± 0.0036 |

- **C3:** the same $\hat{S}$ as T1 (almost the same thresholds) with 3 conditions instead of 9.
- **Stable:** `z_max` ≥ 6.92 in every fold; `bands` ≥ 3 and `r_med` ≥ 12.8 in 4 of the 5 folds (fold 1: 2 and 11.4).
- **Profiles:** the best point is at a narrow peak of `z_max` and at the edge of a cliff of `r_med`: below ~11, the broadband rule adds many false positives ($\hat{S}$ about −0.008 at 10 and −0.025 at 8); above the peak, $\hat{S}$ decreases slowly. The region within 1 SE has 14–2999 points in the folds (24 on the whole tuning set).
- **Against C2 on validation:** +0.004 ± 0.007, not significant (fold 1: −0.020; fold 4: +0.025).
- **Choice:** a first version chose the deepest point of the region within 1 SE ("stable" point); it was worse than T1 on validation in every fold (−0.008 ± 0.003): the region is long along the directions where $\hat{S}$ barely changes, so its center is not where $\hat{S}$ is most stable.

**Importance of each condition of C3** (as [3.3](#33-importance-of-each-condition); validation: each fold with its best point):

| Condition | $\Delta\hat{S}$ | $\Delta\hat{S}$ (validation) | Unique rejections (artifacts / rest) |
|:----------|:--:|:--:|:--:|
| Broadband click: `r_med` ≥ | −0.046 | −0.053 ± 0.040 | 1819 / 7633 |
| Impulsive click: `z_max` ≥ (the whole case) | −0.017 | −0.016 ± 0.003 | — |
| Broadband click: `bands` ≥ | −0.007 | −0.005 ± 0.013 | 563 / 918 |

- **Every condition matters**, on the whole tuning set and on validation: none is redundant or switched off, unlike T1, and the thresholds of the folds are close to those of C3.
- **Both cases detect on their own:** the impulsive click 1939 mixtures that the broadband one does not (and 237 false positives of its own), the broadband click 627.

#### 3.6. Full run

Run of the filter on the tuning set with C3 ([run_experiment.py](run_experiment.py) `-e 1 -c C3`; the click rules are set by `RULES` of `remove_noise_legacy`): $S$, $Q$ and $FP$ of the baseline, C2 and C3, and check of $\hat{S}$ of C3 (0.9181) against its measured $S$.

| | $S$ | $Q$ | $FP$ | SNR at 50 % detection | NMSE of the controls (median) |
|:--|:--:|:--:|:--:|:--:|:--:|
| **Baseline** | 0.8987 | 0.9176 | 0.090 | −7.2 dB | −53.8 dB |
| **C2** | 0.9089 | 0.9197 | 0.052 | −9.4 dB | −57.2 dB |
| **C3** | 0.9151 | 0.9214 | 0.030 | −7.0 dB | −59.1 dB |

- **C3 improves C2:** $S$ +0.006 (+0.016 over the baseline), mostly through fewer false positives (0.052 → 0.030; Wheeze 0.083 → 0.003, Stridor stays at 0.136) and more detections between −10 and 10 dB (−5 dB: 0.23 → 0.42).
- **Check:** the candidate table of C2 classified with the rules of C3 gives the detection and the false positives of the full run in 100 % of the mixtures and controls, so $\widehat{FP} = FP$ and the detection of $\hat{S}$ are exact.
- **$\hat{S}$ vs $S$:** $S$ = 0.9151 < $\hat{S}$ = 0.9181 (−0.003), all in $Q$ (−0.018 at −10 dB, −0.011 at −5 dB): the mixtures that C3 detects and C2 did not are attenuated worse than the detected positions of their cell in C2 (those used by $\hat{S}$, see [Decomposition of the quality](#decomposition-of-the-quality)). Between 0 and 20 dB, $S$ is slightly above $\hat{S}$.
- **Transitions C2 → C3:** 2982 mixtures gained ($q$ 0.870 → 0.929) and 842 lost (0.929 → 0.773); the mixtures detected by both keep the same $q$.
- **Attenuation:** the local RMS error of the detected artifacts at −10 and −5 dB is higher with C3 (median 21.9 % and 15.6 %; C2: 5.3 % and ~0 %): many of the new detections are only partly attenuated ([Phase 4](#4️⃣-phase-4--attenuation)).

---

### 4️⃣ Phase 4 — Attenuation

- **Goal:** attenuate the detected artifacts as much as possible without removing the signal under them. In the [full run of C3](#36-full-run), many of the new detections are only partly attenuated (median local RMS error of the detected artifacts: 21.9 % at −10 dB and 15.6 % at −5 dB).
- **Optimization of:** `G_FAC`, `GAIN_SMOOTH`, `LOCAL_BG` (see [7️⃣ Attenuation and reconstruction](README.md#7️⃣-attenuation-and-reconstruction)); the rest of the parameters are those of C3.
- **Metric:** $S$ ($\lambda = 0.21$), measured: each configuration is a run of experiment 1 (`remove_noise` on every mixture), not an estimate as $\hat{S}$.

The attenuation changes neither the candidates, nor their features, nor the click rules: the detection and the false positives are those of C3 with every configuration ($FP$ is constant), so $S$ only changes through the quality $q$ of the detected artifacts.

| Parameter | C3 | Search range | Effect |
|:----------|:--:|:------------:|:-------|
| `G_FAC`       | 1.5   | [0, 5]       | Level (times the reference) to which the events of the clicks are brought down: 0 removes them, ~`K` (5.5) almost does not attenuate |
| `GAIN_SMOOTH` | 5 ms  | [0, 50] ms   | Moving average of the gain (0: no smoothing; an abrupt step leaves tics) |
| `LOCAL_BG`    | 50 ms | [0, 500] ms  | Window of the immediate background, reference of the attenuation inside the clicks (0: the reference of the detection) |

All three in linear scale.

> **Limits of $S$ for the attenuation:** $q = 1$ as soon as $\text{SNR}^{\text{out}} \geq 0$ dB, so removing the artifact together with the signal under it (a gap, e.g. `G_FAC` = 0) is not penalized while the gap is not much longer than the artifact; and the damage of the attenuation on the false positives is not in $S$ (only their number). Hence the diagnostics below.

**Procedure** ([search_attenuation.py](search_attenuation.py)):

1. **Search:** Bayesian optimization (Optuna TPE, multivariate) maximizing $S$, 100 configurations per run. The first one is the attenuation of C3; 10 configurations (C3 + 9 random) before TPE starts. Each configuration is a run of experiment 1 on the training mixtures of the run and their controls.
2. **Cross-validation:** 5-fold nested cross-validation (folds of phase 1) → 5 configurations + 5 values of $S$ on validation, compared with C3 (scores of its full run).
3. **Choice:** the configuration with the highest $S$; that of the run on the whole tuning set is **C4**.

> **Check:** the first configuration (C3) gives the $S$ of the full run of C3 (0.9151 on the whole tuning set): |Δ| ≤ 1e-16 in every run.

**Diagnostics** of each configuration:

- $Q_s$ at each SNR.
- Median local RMS error of the detected artifacts at each SNR (`err_rms_max_loc_out`: > 0 residue of the artifact, < 0 over-attenuation).
- Median NMSE out of the zone of the artifact of the mixtures with false positives, and of the controls (damage of the false positives).

**Outputs:**

- History of the search of each run.
- $S$ vs value of each parameter.
- Nested cross-validation: best − C3 on the training and validation mixtures of each fold, optimism, and mean ± SD over the folds; stability of the parameters across the folds.
- **C4:** C3 with the attenuation of C4. These are the final parameters, **P\***, validated in [Phase 5](#5️⃣-phase-5--validation).

**Results** (tuning set, $\lambda = 0.21$):

| | `G_FAC` | `GAIN_SMOOTH` | `LOCAL_BG` | $S$ | $Q$ | $FP$ |
|:--|:--:|:--:|:--:|:--:|:--:|:--:|
| **C3** | 1.5 | 5 ms | 50 ms | 0.9151 | 0.9214 | 0.030 |
| **C4** | 0.015 | 16.5 ms | 454 ms | 0.9259 | 0.9322 | 0.030 |
| **Folds** | 0.006–0.09 | 15.8–17.0 ms | 260–469 ms | | | |

| | −30 dB | −20 dB | −10 dB | −5 dB | 0 dB |
|:--|:--:|:--:|:--:|:--:|:--:|
| $Q_s$ (C3 → C4) | 0.832 → 0.881 | 0.859 → 0.893 | 0.807 → 0.812 | 0.876 → 0.877 | 0.998 → 0.998 |
| Local RMS error (median, C3 → C4) | 0.0 → −6.8 % | 0.3 → −2.0 % | 21.9 → 10.1 % | 15.6 → 10.3 % | 1.3 → 0.5 % |

Nested cross-validation, best configuration of each fold − C3 (mean ± SD over the folds):

| | Training | Validation | Optimism |
|:--|:--:|:--:|:--:|
| $\Delta S$ | +0.0108 ± 0.0007 | +0.0105 ± 0.0031 | +0.0004 ± 0.0038 |

- **C4 removes the clicks instead of attenuating them:** `G_FAC` is at the lower limit of its range in every run, so the bands are set almost to 0 inside the detections of the clicks. The best $S$ decreases monotonically with `G_FAC` (0.9259 below 0.1, 0.9237 at 0.5–1, 0.9196 at 1–1.5).
- **Gain:** $S$ +0.0108, all through $Q$, mostly at −30 and −20 dB ($Q_s$ +0.048 and +0.034); +0.006 at −10 dB, ~0 at −5 dB and slightly negative from 0 to 10 dB (≥ −0.0008).
- **Validated:** better than C3 on validation in the 5 folds, with no optimism (unlike the thresholds of [3.2](#32-provisional-optimization)).
- **`GAIN_SMOOTH`:** a clear optimum; the best $S$ is within 0.0002 of C4 between 10 and 22 ms, −0.001 below 10 ms and −0.002 between 22 and 30 ms.
- **`LOCAL_BG` is not determined:** with `G_FAC` ≈ 0 the gain $\min(1, \texttt{G\_FAC}\cdot\text{reference}/\text{envelope})$ is ≈ 0 whatever the reference: the best configurations span 220–450 ms with $S$ within 0.0001.
- **Residue at −10 and −5 dB:** the local RMS error falls to ~10 %, but not to 0 even when the detections are removed: the attenuation only acts inside the detections of each band.
- **Over-attenuation:** at −30 and −20 dB the detected artifacts are left below the clean signal (local RMS error −6.8 % and −2.0 %): the signal under the artifact is removed too, which $S$ does not penalize (see the limits of $S$ above).
- **False positives:** their damage increases a little (NMSE out of the zone of the mixtures with false positives −8.7 → −8.1 dB; it decreases as `G_FAC` increases). The NMSE of the controls does not change (−59.1 dB): only 1 of the 29 controls has a false positive.

---

### 5️⃣ Phase 5 — Validation

#### 5.1. Comparison

Paired comparison of the configurations with a full run of experiment 1 (the same mixtures with each one): **baseline** (current version), **C2**, **C3** and **C4** (P\*), on the four sets of [0.1](#01-tuningtest-split), with $\lambda = 0.21$. Comparisons: each phase with the previous one (C2 − baseline, C3 − C2, C4 − C3) and P\* with the current version (C4 − baseline).

**Score of each clean signal and of each artifact:** every artifact is inserted into every clean signal at every SNR, so $S$ is the mean over the pairs $(a, c)$ of

$$
\textbf{Pair:}\quad S_{a,c} = \frac{1}{|\mathcal{S}|}\sum_{s\in\mathcal{S}}\left(\bar{q}_{s,a,c} - \lambda\,\bar{n}^{\text{false}}_{s,a,c}\right)
$$

$$
\textbf{Clean signal:}\quad S_c = \frac{1}{|\mathcal{A}|}\sum_{a\in\mathcal{A}} S_{a,c}, \qquad
\textbf{Artifact:}\quad S_a = \frac{1}{|\mathcal{C}|}\sum_{c\in\mathcal{C}} S_{a,c}
$$

and $S = \frac{1}{|\mathcal{C}|}\sum_{c\in\mathcal{C}} S_c = \frac{1}{|\mathcal{A}|}\sum_{a\in\mathcal{A}} S_a$.

- **$\Delta S$, $\Delta Q$, $\Delta FP$** (new − reference) with their **95 % CI**: bootstrap grouped by clean signal and by artifact (both resampled independently, 2000 replicates, percentile interval).
- **Clean signals that improve:** number of signals with $\Delta S_c > 0$ and $< 0$, and Wilcoxon signed-rank test of the $\Delta S_c$ (two-sided; signals without change dropped). The same with the artifacts ($\Delta S_a$).
- **Multiple comparisons:** Holm adjustment over all the comparisons and sets (separately for signals and artifacts).
- **Diagnostics:** detection, $Q_s$ and local RMS error of the detected artifacts per SNR, SNR at 50 % detection, false positives per label and NMSE of the controls.

> Each test is conditional on the other factor: the test over the clean signals holds the artifacts of the set fixed, and vice versa. The false positives depend on the clean signal, so a change of $FP$ shifts every $\Delta S_a$ by about the same amount. The bootstrap CI includes both sources of variability.

**Results:**

| $S$ | Tuning | Test | New signals | New artifacts |
|:--|:--:|:--:|:--:|:--:|
| **Baseline** | 0.8987 | 0.8918 | 0.8942 | 0.9003 |
| **C2** | 0.9089 | 0.9066 | 0.9067 | 0.9107 |
| **C3** | 0.9151 | 0.9076 | 0.9059 | 0.9154 |
| **C4** | 0.9259 | 0.9165 | 0.9156 | 0.9263 |

| $\Delta S$ [95 % CI] | Tuning | Test | New signals | New artifacts |
|:--|:--:|:--:|:--:|:--:|
| **C2 − baseline** | +0.010 [−0.008, +0.031] | +0.015 [−0.020, +0.053] | +0.013 [−0.020, +0.054] | +0.010 [−0.009, +0.032] |
| **C3 − C2** | +0.006 [−0.001, +0.018] | +0.001 [−0.004, +0.006] | −0.001 [−0.006, +0.005] | +0.005 [−0.005, +0.017] |
| **C4 − C3** | +0.011 [+0.009, +0.013] | +0.009 [+0.004, +0.013] | +0.010 [+0.006, +0.013] | +0.011 [+0.009, +0.013] |
| **C4 − baseline** | +0.027 [+0.008, +0.048] | +0.025 [−0.009, +0.061] | +0.021 [−0.012, +0.063] | +0.026 [+0.007, +0.047] |

- **P\* vs the current version:** +0.021 to +0.027 on every set; the CI excludes 0 with the 29 tuning clean signals (tuning, new artifacts), not with the 9 test ones. The clean signals that improve / worsen are 17/12, 6/3, 4/5 and 16/13 (Wilcoxon not significant): the gain of the mean comes from a few signals whose false positives disappear (Rhonchi in tuning 0.156 → 0.004, Normal in test 0.228 → 0).
- **Phase 4 is the robust part:** C4 − C3 is the only comparison whose CI excludes 0 on every set, with 28 of 29 clean signals improving on tuning and new artifacts (Holm p 3e-7) and 8 of 9 on test and new signals ($\Delta FP = 0$: all quality at −30 and −20 dB).
- **Phases 2 and 3 are noisy:** C2 − baseline lowers $FP$ with $\Delta Q$ ≈ 0, and more clean signals worsen than improve (11/18 on tuning: less detection at −10 and −5 dB). C3 − C2 improves tuning and new artifacts, but not the new clean signals (test +0.001, new signals −0.001).
- **Stridor:** with C2–C4 the false positives of the Stridor test signals triple (test 0.058 → 0.189, new signals 0.073 → 0.223), while those of Normal disappear.
- **Per SNR (vs the baseline):** C4 trades −10 dB (detection 0.66 → 0.62 on tuning and 0.64 → 0.54 on test; $Q_s$ 0.85 → 0.81 and 0.84 → 0.80) for −30 and −20 dB ($Q_s$ at −30 dB 0.78 → 0.88 and 0.73 → 0.86).
- **Not seen by $S$:** over-attenuation of the strong artifacts (local RMS error −7/−8 % at −30 dB), and at 5–20 dB, when C3/C4 detect in the zone of a weak artifact, a median local RMS error of −75/−80 % on test (baseline −20/−40 %): most of the signal of the zone is removed (probably a loud event of the clean signal next to the artifact), which is neither a false positive nor penalized by the saturated $q$.
- **Significance:** with 9 clean signals the smallest exact Wilcoxon p is 0.0039, so after Holm the tests over the signals of test and new signals can hardly reach 0.05 (lack of power). The tests over the artifacts are significant in most comparisons through the common shift of $FP$; only in C4 − C3 ($\Delta FP = 0$) do they measure the quality.

#### 5.2. Generalization

Optimism of each comparison of [5.1](#51-comparison) on each test set: how much less it improves on new data than on the tuning set.

$$
\textbf{Optimism:}\quad O_T = \Delta S_{\text{tune}} - \Delta S_T, \qquad T \in \{\text{test}, \text{new signals}, \text{new artifacts}\}
$$

- $O_T > 0$: smaller improvement on $T$; $O_T \approx 0$: it generalizes. The same for the parts of $S$, with the improvement of $FP$ as $-\Delta FP$, so that $O_T^{S} = O_T^{Q} + \lambda\, O_T^{-FP}$.
- **95 % CI:** the four sets are blocks of the same matrix of the full run (clean signal × artifact), so one bootstrap resamples all the clean signals and all the artifacts, each one within its part of the split (tune / test, independently), and the same replicate gives $\Delta S_{\text{tune}}$ and $\Delta S_T$ (2000 replicates, percentile interval).

**Results** (optimism of $\Delta S$ [95 % CI]):

| | Test | New signals | New artifacts |
|:--|:--:|:--:|:--:|
| **C2 − baseline** | −0.005 [−0.046, +0.036] | −0.002 [−0.046, +0.036] | −0.000 [−0.009, +0.008] |
| **C3 − C2** | +0.005 [−0.004, +0.017] | +0.007 [−0.001, +0.019] | +0.002 [−0.005, +0.009] |
| **C4 − C3** | +0.002 [−0.003, +0.007] | +0.001 [−0.003, +0.005] | −0.000 [−0.002, +0.002] |
| **C4 − baseline** | +0.002 [−0.038, +0.042] | +0.006 [−0.040, +0.045] | +0.001 [−0.007, +0.011] |

- **No significant optimism of $S$:** P\* improves the new data about as much as the tuning set, but with the 9 test clean signals the CI is about ±0.04, as large as the gain: the generalization to new clean signals cannot be confirmed with these data.
- **Phase 3 has the largest optimism** (C3 − C2: +0.005 on test, +0.007 on new signals), all through the false positives ($-\Delta FP$ +0.024 and +0.025): the rules learned which events of the tuning clean signals must not be removed, as the [nested cross-validation](#32-provisional-optimization) showed.
- **Phase 4 generalizes:** optimism ≤ 0.002 with narrow CI on every set.
- **New artifacts:** optimism ≈ 0 for every comparison, with narrow CI. Only $-\Delta FP$ of C4 − baseline excludes 0 (+0.025 [+0.001, +0.062]), compensated by a larger $\Delta Q$.
- **Limiting factor:** the 9 clean signals of the test set; the uncertainty comes from their false positives, which depend on a few signals.

#### 5.3. Evaluation experiments

Experiments 1 and 2 of [evaluation_denoise.ipynb](README.md#evaluation_denoiseipynb--evaluation-of-the-algorithm) with C4 (`run_experiment.py -e {1,2} -c C4`, `save_figures.py -e {1,2} -c C4` → `results/figures/C4/`), compared with the figures of the baseline. All the clean signals and artifacts (the four sets together).

**Experiment 1** (baseline → C4; detected artifacts: median):

| | −30 dB | −20 dB | −10 dB | −5 dB | 0 dB | 5 dB | 10 dB | 20 dB |
|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Detection | 0.99 → 1.00 | 0.94 → 0.95 | 0.65 → 0.61 | 0.36 → 0.41 | 0.15 → 0.25 | 0.06 → 0.15 | 0.03 → 0.09 | 0.03 → 0.03 |
| ΔSNR (dB) | 26.6 → 27.7 | 18.0 → 18.7 | 9.3 → 7.7 | 5.4 → 3.4 | 2.4 → 1.2 | −0.8 → 0.1 | −7.0 → 0.0 | −18.0 → −15.9 |
| Max local RMS error | −2.6 → −7.5 % | −0.9 → −2.7 % | 0.0 → 6.1 % | −0.2 → 8.5 % | −3.3 → 0.0 % | −14.9 → 0.0 % | −33.2 → 0.0 % | −42.4 → −27.7 % |
| Mean local RMS error | −2.5 → −33.4 % | −1.5 → −19.7 % | 0.8 → 11.2 % | −1.3 → 13.5 % | −5.9 → 5.9 % | −15.3 → 1.4 % | −25.8 → −1.5 % | −30.4 → −24.9 % |

- **Detection:** SNR at 50 % detection −7.4 [−8.2, −6.6] → −7.2 [−8.8, −5.7] dB, but much more spread over the artifacts: the weak impulsive artifacts 5, 18 and 4 are detected up to 10 dB (SNR at 50 % detection +12, +7 and +4 dB; baseline about −2 dB), the least detectable ones at −14 dB (baseline −12 dB). `Normal` loses most at −10 dB (0.69 → 0.47).
- **Removal:** the signal under the strong artifacts is removed too (mean local RMS error −33 % at −30 dB and −20 % at −20 dB): gaps.
- **Detections without effect:** |ΔSNR| < 0.5 dB in 12 % of the detections at −5 dB and 24–28 % at 0–10 dB (baseline 2 % and 10–13 %), and residue at −10 and −5 dB (max local RMS error +6 % and +8 %): the attenuation only acts inside the detections of each band ([Phase 4](#4️⃣-phase-4--attenuation)).
- **Weak artifacts:** when they are detected, they damage the signal less (median ΔSNR 0 dB at 5–10 dB; baseline −0.8 and −7.0 dB).
- **False positives:** fewer mixtures with false positives (4356 → 1716; `Normal` 988 → 0, `Rhonchi` 1542 → 75, `Wheeze` 582 → 36, `Stridor` 1244 → 1605) and controls (5 → 2 of 38), but each one removes more: median NMSE out of the zone of the `Stridor` mixtures with false positives −19.9 → −7.7 dB.

**Experiment 2:**

- **Several artifacts:** as with the baseline, a neighbour lowers the detection of an artifact by ≤ 0.03 (own detection ≤ 0.06, at −10 dB). The masking is largest at gaps of 50–100 ms (baseline 25–100 ms), with the neighbour inside the new reference ring (`REF_INNER` 36 ms – `REF_OUTER` 233 ms); at 25 ms more weak artifacts are detected, merged with their neighbour (merged proportion of the triplets 0.25 → 0.34).
- **Conservation:** median NMSE out of the zones at 20 dB −53 → −70 dB; false positives per mixture 0.06–0.10 → 0.02–0.04.
- **Idempotence:** C4 is not idempotent. Mixtures with clicks in the second pass (*equal* condition; out of the zones in brackets):

| | Control | 1 artifact | 2 artifacts | 3 artifacts |
|:--|:--:|:--:|:--:|:--:|
| **Baseline** | 0 % | 3.1 % (0.4 %) | 5.9 % (0.5 %) | 8.5 % (0.7 %) |
| **C4** | 5.3 % (5.3 %) | 19.8 % (3.8 %) | 27.6 % (3.2 %) | 32.4 % (2.6 %) |

- **Idempotence per SNR:** at −30 dB 45 %, 62 % and 75 % of the mixtures with 1, 2 and 3 artifacts (baseline 12 %, 21 % and 27 %), and still 4.5 % at 20 dB; the median NMSE between both passes of the triplets at −30 dB rises from −38 to −25 dB (unchanged from 0 dB on, −57 dB). The extra attenuation of the second pass is < 0.03 dB (median): it detects residues of the removal, not the artifacts.

- **Not seen by $S$:** the gaps under the removed artifacts, the larger damage of each false positive and the lack of idempotence: the output of C4 has new click-like events, mostly in the zones of the removed artifacts. All three probably come from `G_FAC` ≈ 0 (Phase 4; not checked); with `G_FAC` ≥ 0.5 the best $S$ of the search was 0.9237 (C4: 0.9259). C4 is kept for now: it is the filter [src/algorithm/remove_noise.py](src/algorithm/remove_noise.py) (its constants fixed, only the features of the rules of C3; same output as `remove_noise_legacy.py` with `-c C4`).

---

## 📋 Status

- [x] **Phase 0** — Preparation
- [x] **Phase 1** — Candidate generation
- [x] **Phase 2** — Feature definition
- [x] **Phase 3** — Rule selection
- [x] **Phase 4** — Attenuation
- [x] **Phase 5** — Validation
