"""
remove_noise.py

Transient (click) removal of respiratory sound fragments: removes clicks and other short broadband transients without
damaging the respiratory, adventitious or heart sounds (see README.md).

Optimized version of the filter: the constants are those of the configuration C4 of the parameter optimization
(PARAMETER_OPTIMIZATION.md), and only the features used by its click rules are computed. Same output as
remove_noise_legacy.py (v4, every feature and rule, used by the optimization and the evaluation) with the
configuration C4 (src/optimization/configs.py):
    - SWT (db8) until the approximation is below ~15 Hz, levels 3-5 split into 2 half-bands -> 10 bands, each one
      reconstructed as a time-domain signal (MRA)
    - Per band: envelope vs. local reference (median of the envelope 36-233 ms at each side) -> detections
    - Long events (> MAX_EVENT) protected; the remaining candidates are classified with 2 click rules (broadband and
      impulsive) + border rule
    - Only the clicks are attenuated (removed: G_FAC ~ 0.015 times the immediate background); the < 15 Hz component
      is removed

The parameters are module constants: to change one, set it on the module (e.g. remove_noise.K = 6).
"""

import operator

import numpy as np
import pywt
import scipy.ndimage as ndi
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import hilbert, lfilter


# Constants of C4 (PARAMETER_OPTIMIZATION.md): the optimized values are kept with all their digits, so that the output
# is the same as remove_noise_legacy.py with the configuration C4
# Decomposition (phase 1, C1)
WAVELET = "db8"
F_APPROX = 15  # Hz. Decomposition levels until the approximation is below F_APPROX
SPLIT_LEVELS = [3, 4, 5]  # Levels split into 2 half-bands (stationary wavelet packet): 62-500 Hz -> 10 bands
# Detection (phase 1, C1)
K = 5.504425857988739  # Detection threshold = K * reference
REF_INNER = 0.036126057617285996  # s. Reference window: [REF_INNER, REF_OUTER] s at each side of the sample
REF_OUTER = 0.23312049491860187  # s  (the central zone is excluded so the event itself is not used as reference)
ENV_SMOOTH = 0.01584656963366273  # s. Envelope smoothing
MASK_DILATION = 0.008770240414651367  # s. Mask widening (total, half at each side)
REF_STEP = 0.005  # s. The reference is computed every REF_STEP and interpolated (None -> every sample, exact)
BLOCK_SIZE = 4096  # Samples per block when computing the reference
# Protection of the respiratory and adventitious sounds (phase 1, C1)
MAX_EVENT = 0.14  # s. Detected events longer than this (in a band) are protected in that band
# Impulsiveness score z = |AR prediction error| / local scale (see impulsiveness; phase 2, C2)
AR_ORDER = 6  # Order of the AR model of the signal
Z_WIN = 0.10849091631002444  # s. Window of the local scale of the prediction error
Z_STEP = 0.005  # s. The local scale is computed every Z_STEP and interpolated
HUBER_C = 1.345  # Huber constant of the robust AR estimation
HUBER_ITER = 10  # IRLS iterations
Z_TOLERANCE = 0.01  # s. z_max of a span: maximum of z in the span widened Z_TOLERANCE at each side
# Click rules (phase 3, C3; see find_click_events)
MIN_BANDS = 3  # Broadband click: bands with a detection >= MIN_BANDS ...
R_MED = 12.844381751256511  # ... and median over the detected bands of the max envelope / reference >= R_MED
Z_CLICK = 6.922092819520025  # Impulsive click: max impulsiveness score >= Z_CLICK
EDGE_CLICK = 0.01  # s. Spans closer than this to a border ...
Z_EDGE = Z_CLICK  # ... are only clicks if also z_max > Z_EDGE (their real duration is unknown)
# Attenuation (phase 4, C4; see attenuate)
G_FAC = 0.01455183608217564  # Level (times the reference) to which the clicks are brought down (~0: removed)
GAIN_SMOOTH = 0.016458997433088637  # s. Gain smoothing (ramps at the edges of the attenuated zones)
LOCAL_BG = 0.45393004758406746  # s. Inside a click the reference is the median envelope in the LOCAL_BG s around it
EPS = np.finfo(float).eps
COMPARE = {">": operator.gt, ">=": operator.ge}  # Operators of the click rules

FEATURE_NAMES = ("bands", "r_med", "z_max", "at_border")


def local_reference(env: np.ndarray, lb: int, ub: int, step: int = 1) -> np.ndarray:
    """
    Computes, for each sample j, the median of the envelope in [j-ub, j-lb] U [j+lb, j+ub].
    Samples outside the signal are padded with NaN and ignored by the median. Computed by blocks to
    avoid a sample-by-sample loop. NaN only appear in the windows of the first/last ub samples, so
    the (slow) nanmedian is only used there and the (fast) median elsewhere.
    The reference varies slowly, so it is only computed every `step` samples and linearly interpolated in between
    (step = 1 -> exact computation at every sample).

    Parameters
    ----------
    env: np.ndarray
        Envelope of a band
    lb: int
        Inner limit of the reference window (samples)
    ub: int
        Outer limit of the reference window (samples)
    step: int
        Samples between consecutive computed medians

    Returns
    -------
    ref: np.ndarray
        Reference level for each sample
    """
    n_tot = len(env)
    lw = ub - lb + 1
    padded = np.concatenate((np.full(ub, np.nan), env, np.full(ub, np.nan)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, lw)

    grid = np.unique(np.r_[np.arange(0, n_tot, step), n_tot - 1])  # Samples where the median is computed
    ref_grid = np.empty(len(grid))
    for a in range(0, len(grid), BLOCK_SIZE):
        k = np.arange(a, min(a + BLOCK_SIZE, len(grid)))
        j = grid[k]
        left = windows[j]  # Starts at j-ub
        right = windows[j + ub + lb]  # Starts at j+lb
        values = np.hstack((left, right))

        # Windows fully inside the signal (ub <= j < n_tot - ub) -> no NaN
        inside = (j >= ub) & (j < n_tot - ub)
        ref_grid[k[inside]] = np.median(values[inside], axis=1)
        ref_grid[k[~inside]] = np.nanmedian(values[~inside], axis=1)

    if step == 1:
        return ref_grid

    return np.interp(np.arange(n_tot), grid, ref_grid)


def iswt_details(details: np.ndarray) -> np.ndarray:
    """
    Inverse SWT [1] using only the detail coefficients (approximation set to 0).

    Parameters
    ----------
    details: np.ndarray
        Detail coefficients (levels x samples). Row 0 = level 1

    Returns
    -------
    signal: np.ndarray
        Reconstructed signal

    References
    ----------
    .. [1] Nason, G. P., & Silverman, B. W. (1995). The stationary wavelet transform and some statistical
           applications. In Wavelets and Statistics, Lecture Notes in Statistics 103 (pp. 281-299). Springer.
    """
    n_levels = details.shape[0]
    zeros = np.zeros_like(details[0])
    coeffs = [(zeros, details[k]) for k in range(n_levels - 1, -1, -1)]  # pywt: coarsest level first

    return pywt.iswt(coeffs, WAVELET)


def protect_long_events(mask: np.ndarray, max_event: float, fs: float) -> np.ndarray:
    """
    Removes from the detection mask of each band the events longer than max_event: they are respiratory or adventitious
    sounds, not transients (clicks and S1/S2 are shorter). Each band is protected alone (a long event only protects
    its own band: in the low bands the long SWT filters merge close short impulses into one long event).

    Parameters
    ----------
    mask: np.ndarray
        Detection mask (bands x samples, padded)
    max_event: float
        Maximum duration (s) of a transient event (longer -> protected)
    fs: float
        Sample frequency

    Returns
    -------
    mask: np.ndarray
        Mask without the long events
    """
    mask = mask.copy()
    max_len = round(max_event*fs)
    for i in range(mask.shape[0]):
        lab, n_events = ndi.label(mask[i])
        if n_events == 0:
            continue
        long_ids = np.where(np.bincount(lab.ravel()) > max_len)[0][1:]  # [1:] -> skip background (0)
        mask[i] &= ~np.isin(lab, long_ids)

    return mask


def split_level(detail: np.ndarray, level: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Splits the detail coefficients of a SWT level into 2 half-bands (one more SWT step with the
    filters dilated to that level, as in the stationary wavelet packet transform [1, 2]). The level
    [fs/2^(level+1), fs/2^level] is split at its center frequency.
    The low-pass branch of a detail contains its UPPER half and the high-pass branch its LOWER half
    (frequency order of the wavelet packets). norm=True -> tight frame (see merge_level).

    Parameters
    ----------
    detail: np.ndarray
        Detail coefficients of the level
    level: int
        SWT level (1..n) of the detail

    Returns
    -------
    upper: np.ndarray
        Coefficients of the upper half-band
    lower: np.ndarray
        Coefficients of the lower half-band

    References
    ----------
    .. [1] Nason, G. P., & Silverman, B. W. (1995). The stationary wavelet transform and some statistical
           applications. In Wavelets and Statistics, Lecture Notes in Statistics 103 (pp. 281-299). Springer.
    .. [2] Coifman, R. R., & Wickerhauser, M. V. (1992). Entropy-based algorithms for best basis selection.
           IEEE Trans. Information Theory, 38(2), 713-718.
    """
    (upper, lower), = pywt.swt(detail, WAVELET, level=1, start_level=level, norm=True)
    return upper, lower


def merge_level(upper: np.ndarray, lower: np.ndarray, level: int) -> np.ndarray:
    """
    Inverse of split_level (pywt.iswt does not accept start_level). The split is a tight frame of
    circular filters, so its inverse is its adjoint: circular correlation with the impulse response
    of each branch (computed with the FFT).

    Parameters
    ----------
    upper: np.ndarray
        Coefficients of the upper half-band
    lower: np.ndarray
        Coefficients of the lower half-band
    level: int
        SWT level (1..n) of the detail

    Returns
    -------
    detail: np.ndarray
        Detail coefficients of the level
    """
    impulse = np.zeros(len(upper))
    impulse[0] = 1
    h_upper, h_lower = split_level(impulse, level)
    detail = (np.conj(np.fft.fft(h_upper))*np.fft.fft(upper)
              + np.conj(np.fft.fft(h_lower))*np.fft.fft(lower))

    return np.real(np.fft.ifft(detail))


def split_bands(detail: np.ndarray, fs: float, split_levels) -> tuple[np.ndarray, list[dict]]:
    """
    Builds the bands to process: the SWT levels, with the levels in split_levels split into 2
    half-bands. Bands ordered from high to low frequency (as the levels).

    Parameters
    ----------
    detail: np.ndarray
        Detail coefficients (levels x samples). Row 0 = level 1
    fs: float
        Sample frequency
    split_levels: iterable of int
        Levels (1..n) to split

    Returns
    -------
    bands: np.ndarray
        Coefficients of each band (bands x samples)
    info: list of dict
        For each band: level, part ("full", "upper" or "lower") and frequency range (f_low, f_high)
    """
    split_levels = set(split_levels)
    bands, info = [], []
    for level in range(1, detail.shape[0] + 1):
        f_low, f_high = fs/2**(level + 1), fs/2**level
        if level in split_levels:
            upper, lower = split_level(detail[level - 1], level)
            f_mid = (f_low + f_high) / 2
            bands += [upper, lower]
            info += [dict(level=level, part="upper", f_low=f_mid, f_high=f_high),
                     dict(level=level, part="lower", f_low=f_low, f_high=f_mid)]
        else:
            bands.append(detail[level - 1])
            info.append(dict(level=level, part="full", f_low=f_low, f_high=f_high))

    return np.array(bands), info


def merge_bands(bands: np.ndarray, info: list[dict]) -> np.ndarray:
    """
    Inverse of split_bands: detail coefficients of each SWT level from the bands.

    Parameters
    ----------
    bands: np.ndarray
        Coefficients of each band (bands x samples)
    info: list of dict
        Band information (see split_bands)

    Returns
    -------
    detail: np.ndarray
        Detail coefficients (levels x samples). Row 0 = level 1
    """
    n_levels = info[-1]["level"]
    detail = np.zeros((n_levels, bands.shape[1]))
    for b, band in enumerate(info):
        if band["part"] == "full":
            detail[band["level"] - 1] = bands[b]
        elif band["part"] == "upper":  # Always followed by its lower half
            detail[band["level"] - 1] = merge_level(bands[b], bands[b + 1], band["level"])

    return detail


def band_signals(detail: np.ndarray, info: list[dict]) -> np.ndarray:
    """
    Multiresolution analysis (MRA) of the bands [1]: time-domain signal of each band, obtained by
    reconstructing with only that band's coefficients (the rest set to 0). By linearity, the sum
    of all the band signals equals iswt_details(merge_bands(detail, info)) exactly, so a gain
    applied to them only modifies the signal where the gain differs from 1. Each band signal is the output of
    a zero-phase filter (analysis followed by its adjoint [1]): events are not delayed between bands.

    Parameters
    ----------
    detail: np.ndarray
        Coefficients of each band (bands x samples)
    info: list of dict
        Band information (see split_bands)

    Returns
    -------
    signals: np.ndarray
        Time-domain signal of each band (bands x samples)

    References
    ----------
    .. [1] Percival, D. B., & Walden, A. T. (2000). Wavelet Methods for Time Series Analysis. Cambridge
           University Press.
    """
    signals = np.zeros_like(detail)
    for i in range(detail.shape[0]):
        solo = np.zeros_like(detail)
        solo[i] = detail[i]
        signals[i] = iswt_details(merge_bands(solo, info))

    return signals


def robust_ar(x: np.ndarray, p: int) -> tuple[np.ndarray, float, np.ndarray]:
    """
    Robust least squares estimation of an AR(p) model: M-estimator with Huber's psi-function, solved by
    iteratively re-weighted least squares (large prediction errors, e.g. clicks, are down-weighted) [1].
    Robust AR estimation for click detection: [2].

    Parameters
    ----------
    x: np.ndarray
        The signal
    p: int
        Order of the model

    Returns
    -------
    a: np.ndarray
        AR coefficients: x[n] = sum_i a[i-1] x[n-i] + e[n]
    sigma: float
        Robust standard deviation (MAD) of the excitation e[n]
    w: np.ndarray
        Huber weights of the last iteration (one per predicted sample, from x[p] on)

    References
    ----------
    .. [1] Huber, P. J., & Ronchetti, E. M. (2009). Robust Statistics (2nd ed.). Wiley.
    .. [2] Godsill, S. J., & Rayner, P. J. W. (1998). Digital Audio Restoration: A Statistical Model Based
           Approach. Springer.
    """
    X = np.lib.stride_tricks.sliding_window_view(x, p + 1)[:, ::-1]  # Row j: x[j+p], x[j+p-1], ..., x[j]
    y, Z = X[:, 0], X[:, 1:]
    w = np.ones(len(y))
    for _ in range(HUBER_ITER):
        sw = np.sqrt(w)
        a = np.linalg.lstsq(Z*sw[:, None], y*sw, rcond=None)[0]
        r = y - Z @ a
        sigma = 1.4826*np.median(np.abs(r - np.median(r))) + EPS
        u = np.abs(r) / (HUBER_C*sigma)
        w = np.where(u <= 1, 1, 1 / np.maximum(u, EPS))  # Huber weights

    return a, sigma, w


def running_median(v: np.ndarray, half: int, step: int) -> np.ndarray:
    """
    Running median: median of v in [j-half, j+half] for each sample j, computed every step samples and
    linearly interpolated in between.

    Parameters
    ----------
    v: np.ndarray
        The signal
    half: int
        Half-width of the window (samples)
    step: int
        Samples between consecutive computed medians

    Returns
    -------
    med: np.ndarray
        Running median (same length as v)
    """
    grid = np.arange(0, len(v), step)
    med = np.array([np.median(v[max(0, j - half):j + half + 1]) for j in grid])

    return np.interp(np.arange(len(v)), grid, med)


def impulsiveness(signal: np.ndarray, fs: float) -> tuple[np.ndarray, ...]:
    """
    Impulsiveness score of each sample: |AR prediction error| / local robust scale of the prediction error
    (AR model-based click detection [1, 2], sec. 3.2.1 of [1]). Respiratory sounds,
    heart sounds and tonal adventitious sounds are predictable (low score); the onset of a click is not.
    The local scale (robust std in Z_WIN) keeps the pulses of stridor/rhonchi from being taken as clicks.
    Saturated samples (clipping) are not treated apart: the AR model is not valid there and they can get a high score.

    Parameters
    ----------
    signal: np.ndarray
        The respiratory sound
    fs: float
        Sample frequency

    Returns
    -------
    z: np.ndarray
        Impulsiveness score of each sample (0 if the signal is too short to fit the AR model)
    ed: np.ndarray
        Prediction error (signal normalized to unit std; NaN in the first AR_ORDER samples)
    scale: np.ndarray
        Local scale of the prediction error (max of the local robust std and the global one)
    a: np.ndarray
        AR coefficients (see robust_ar)
    w: np.ndarray
        Huber weights (see robust_ar)

    References
    ----------
    .. [1] Godsill, S. J., Rayner, P. J. W., & Cappe, O. (1998). Digital audio restoration. In M. Kahrs &
           K. Brandenburg (Eds.), Applications of Digital Signal Processing to Audio and Acoustics. Kluwer.
    .. [2] Godsill, S. J., & Rayner, P. J. W. (1998). Digital Audio Restoration: A Statistical Model Based
           Approach. Springer.
    """
    x = signal / (signal.std() + EPS)
    if len(x) <= 10*(AR_ORDER + 1):  # Too short to fit the AR model
        n = len(x)
        return np.zeros(n), np.zeros(n), np.ones(n), np.zeros(AR_ORDER), np.ones(max(0, n - AR_ORDER))
    a, sigma, w = robust_ar(x, AR_ORDER)
    ed = lfilter(np.r_[1, -a], 1, x)  # Prediction error
    ed[:AR_ORDER] = 0  # Transient of the filter
    scale = running_median(np.abs(ed), round(Z_WIN*fs/2), max(1, round(Z_STEP*fs)))
    scale = np.maximum(1.4826*scale, sigma)

    z = np.abs(ed) / scale

    ed[:AR_ORDER] = np.nan
    return z, ed, scale, a, w


def impulsiveness_near(z: np.ndarray, n: int, fs: float) -> np.ndarray:
    """
    Maximum impulsiveness score within +- Z_TOLERANCE of each sample (z_max of a span is its maximum in the span).

    Parameters
    ----------
    z: np.ndarray
        Impulsiveness score (unpadded signal, see impulsiveness)
    n: int
        Length of the output (>= len(z)): z is padded with zeros (e.g. to the length of the SWT)
    fs: float
        Sample frequency

    Returns
    -------
    z_near: np.ndarray
        Maximum of z in [j - Z_TOLERANCE, j + Z_TOLERANCE] for each sample j
    """
    return maximum_filter1d(np.r_[z, np.zeros(n - len(z))], 2*round(Z_TOLERANCE*fs) + 1)


def candidate_features(mask: np.ndarray, ratio: np.ndarray, z: np.ndarray, N: int, fs: float) -> list[dict]:
    """
    Features of the candidates: the time spans where some band has a detection (after the long-event protection).
    They are the inputs of the click rules of find_click_events:
    - bands: number of bands with a detection in the span
    - r_med: median over the detected bands of the max envelope / reference in the span
    - z_max: max impulsiveness score in the span (+- Z_TOLERANCE)
    - at_border: the span is closer than EDGE_CLICK to a border of the fragment

    Parameters
    ----------
    mask: np.ndarray
        Detection mask after the long-event protection (bands x samples, padded)
    ratio: np.ndarray
        Envelope / reference (bands x samples, padded)
    z: np.ndarray
        Impulsiveness score (unpadded signal)
    N: int
        Length of the unpadded signal
    fs: float
        Sample frequency

    Returns
    -------
    candidates: list of dict
        For each candidate span (in time order; spans only in the padding are skipped):
        - a, b: first and last + 1 sample of the span (b can be in the padding)
        - features: bands, r_med, z_max and at_border (bands and r_med only on the samples of the signal, a to
          min(b, N))
    """
    z_near = impulsiveness_near(z, mask.shape[1], fs)
    edge = round(EDGE_CLICK*fs)
    candidates = []
    spans, n_spans = ndi.label(mask.any(axis=0))
    for k in range(1, n_spans + 1):
        idx = np.where(spans == k)[0]
        a, b = idx[0], idx[-1] + 1
        if a >= N:  # Only in the padding
            continue
        # bands and r_med only on the samples of the signal: the SWT is circular, so the padding wraps around to the
        # start of the signal and can have detections that are not in the signal (e.g. a loud start)
        b_signal = min(b, N)
        detected = [i for i in range(mask.shape[0]) if mask[i, a:b_signal].any()]
        features = dict(bands=len(detected),
                        r_med=np.median(ratio[detected, a:b_signal].max(axis=1)),  # Only the bands with a detection
                        z_max=z_near[a:b].max(),
                        at_border=a < edge or b > N - edge)
        candidates.append(dict(a=a, b=b, features=features))

    return candidates


def find_click_events(mask: np.ndarray, envelope: np.ndarray, ratio: np.ndarray, z: np.ndarray, N: int, fs: float,
                      features: list[dict] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    """
    Classifies the candidates (time spans where some band has a detection, after the long-event protection) and keeps
    only those that are clicks. A span is a click if any of (features: see candidate_features):
    - Broadband click: bands >= MIN_BANDS and r_med >= R_MED (strong in the bands where it is detected)
    - Impulsive click: z_max >= Z_CLICK (the AR model does not predict it)
    Spans touching the fragment borders (EDGE_CLICK) are only clicks if also z_max > Z_EDGE: their real duration is
    unknown (e.g. an adventitious sound cut by the annotation).
    Inside a click span, only the detections of each band (mask after the long-event protection) are attenuated, so a
    protected long event (adventitious sound) is never attenuated, not even under a click. The reference for that
    attenuation is the immediate background (median envelope in the LOCAL_BG s around, if lower).

    Parameters
    ----------
    mask: np.ndarray
        Detection mask after the long-event protection (bands x samples, padded)
    envelope: np.ndarray
        Envelope of each band (bands x samples, padded)
    ratio: np.ndarray
        Envelope / reference (bands x samples, padded)
    z: np.ndarray
        Impulsiveness score (unpadded signal)
    N: int
        Length of the unpadded signal
    fs: float
        Sample frequency
    features: list of dict or None
        Features of the candidates (output of candidate_features with the same arguments, e.g. from
        generate_features). None -> computed here

    Returns
    -------
    mask: np.ndarray
        Mask with only the events of the clicks (subset of the input mask)
    click_span: np.ndarray
        Samples where a click is present
    click_reference: np.ndarray
        Reference for the attenuation inside the clicks (bands x samples; NaN outside the clicks)
    candidates: list of dict
        For each candidate span (for visualization, see summary_plots.plot_click_criteria): start, end (s), conditions
        of each rule (rule -> list of (metric, value, operator, threshold)), passed (rule -> bool), is_click and
        features. The "border" rule only has conditions for the spans at the borders
    """
    n_tot = mask.shape[1]
    if features is None:
        features = candidate_features(mask, ratio, z, N, fs)

    reference = envelope / np.where(np.isnan(ratio), np.inf, np.maximum(ratio, EPS))
    click_span = np.zeros(n_tot, dtype=bool)
    candidates = []
    for cand in features:
        a, b, f = cand["a"], cand["b"], cand["features"]

        # Conditions of each rule: (metric, value, operator, threshold). A rule is met if all its conditions are
        conditions = {
            "broadband": [("bands", f["bands"], ">=", MIN_BANDS), ("r_med", f["r_med"], ">=", R_MED)],
            "impulsive": [("z_max", f["z_max"], ">=", Z_CLICK)],
            "border": [("z_max", f["z_max"], ">", Z_EDGE)] if f["at_border"] else [],  # Not at a border -> met
        }
        passed = {rule: all(COMPARE[op](value, threshold) for _, value, op, threshold in conds)
                  for rule, conds in conditions.items()}
        is_click = (passed["broadband"] or passed["impulsive"]) and passed["border"]
        if is_click:
            click_span[a:b] = True
        candidates.append(dict(start=a / fs, end=min(b, N) / fs, conditions=conditions, passed=passed,
                               is_click=is_click, features=dict(f)))

    # Reference for the attenuation of the clicks: the immediate background (median envelope in the LOCAL_BG s before
    # and after the click, if lower than the reference). The reference can include a loud adventitious sound that
    # hides the click in its band.
    click_reference = np.full(mask.shape, np.nan)
    lbg = round(LOCAL_BG*fs)
    click_labels, n_clicks = ndi.label(click_span)
    for k in range(1, n_clicks + 1):
        idx = np.where(click_labels == k)[0]
        a, b = idx[0], idx[-1] + 1
        for i in range(mask.shape[0]):
            around = np.r_[envelope[i, max(0, a - lbg):a], envelope[i, b:min(n_tot, b + lbg)]]
            local = np.median(around) if len(around) else np.inf
            click_reference[i, a:b] = np.fmin(reference[i, a:b], local)

    # Inside the clicks, only the detections of each band are attenuated
    keep = mask & click_span
    keep &= ~np.isnan(ratio)  # No reference -> no attenuation

    return keep, click_span, click_reference, candidates


def prepare_signal(signal: np.ndarray) -> np.ndarray:
    """Signal processed by the algorithm: first channel (if multichannel), as float, with its mean removed"""
    signal = np.asarray(signal, dtype=float)
    if signal.ndim > 1:
        signal = signal[:, 0]  # Multichannel -> first channel
    return signal - signal.mean()


def generate_candidates(signal: np.ndarray, fs: float) -> dict:
    """
    Candidate generation of remove_noise (everything before the features of the candidates, see generate_features):
    - Decomposition: SWT (WAVELET) until the approximation is below ~F_APPROX Hz, SPLIT_LEVELS split into 2
      half-bands, and time-domain signal of each band (MRA, see band_signals)
    - Detection: in each band, envelope > K times the reference (median of the envelope REF_INNER-REF_OUTER s at
      each side), widened MASK_DILATION
    - Protection: events longer than MAX_EVENT are removed from their band (see protect_long_events)
    The candidates are the connected time spans of the union over the bands of the protected mask.

    Parameters
    ----------
    signal: np.ndarray
        The respiratory sound (if multichannel, only the first channel is used)
    fs: float
        Sample frequency

    Returns
    -------
    stages: dict
        - signal, N: the signal (first channel, mean removed) and its length
        - n_levels: SWT levels; l_env: envelope smoothing (samples)
        - levels: bands (1..n_bands); bands: band information (see split_bands); n_bands
        - detail, band_sig: coefficients and time-domain signal (MRA) of each band
        - envelope, reference: envelope and reference of each band
        - mask_reference, mask_protected: detection mask and mask after the protection
          (detail ... mask_protected: bands x samples, padded to the length of the SWT)
        - candidate_span: samples covered by some candidate (unpadded, length N)
    """
    signal = prepare_signal(signal)
    N = len(signal)

    # Parameters (in samples)
    n_levels = round(np.log2(fs/F_APPROX)) - 1
    lb = round(REF_INNER*fs)
    ub = round(REF_OUTER*fs)
    l_env = round(ENV_SMOOTH*fs)
    l_dil = round(MASK_DILATION*fs)
    ref_step = 1 if REF_STEP is None else max(1, round(REF_STEP*fs))

    # SWT needs a length multiple of 2^n_levels (2^(n_levels+1) to split the levels) -> symmetric padding
    n_pow = n_levels + 1 if SPLIT_LEVELS else n_levels
    n_tot = int(np.ceil(N / 2**n_pow)) * 2**n_pow
    n_pad = n_tot - N
    padded = np.concatenate((signal, signal[N - n_pad:][::-1]))

    # SWT decomposition. pywt returns [(cAn, cDn), ..., (cA1, cD1)] -> reversed (row 0 = level 1)
    coeffs = pywt.swt(padded, WAVELET, level=n_levels)
    detail = np.array([cD for _, cD in coeffs[::-1]])

    # Bands to process: the levels, some of them split into 2 half-bands
    detail, band_info = split_bands(detail, fs, SPLIT_LEVELS)
    band_sig = band_signals(detail, band_info)
    n_bands = len(band_info)

    envelope = np.zeros((n_bands, n_tot))
    reference = np.full((n_bands, n_tot), np.nan)
    mask_reference = np.zeros((n_bands, n_tot), dtype=bool)

    # Envelope, reference and detection mask (dilated) of each band
    for i in range(n_bands):
        envelope[i] = uniform_filter1d(np.abs(hilbert(band_sig[i])), max(1, l_env))
        reference[i] = local_reference(envelope[i], lb, ub, ref_step)
        m = envelope[i] > K*reference[i]
        mask_reference[i] = np.convolve(m.astype(float), np.ones(l_dil), "same") > 0.5 if l_dil > 0 else m
        mask_reference[i] &= ~np.isnan(reference[i])  # No reference (very short fragments) -> no detection

    # Protection of long events (respiratory and adventitious sounds)
    mask_protected = protect_long_events(mask_reference, MAX_EVENT, fs)

    return {
        "signal": signal,
        "N": N,
        "n_levels": n_levels,
        "l_env": l_env,
        "levels": list(range(1, n_bands + 1)),
        "bands": band_info,
        "n_bands": n_bands,
        "detail": detail,
        "band_sig": band_sig,
        "envelope": envelope,
        "reference": reference,
        "mask_reference": mask_reference,
        "mask_protected": mask_protected,
        "candidate_span": mask_protected.any(axis=0)[:N],
    }


def generate_features(signal: np.ndarray, fs: float) -> dict:
    """
    Candidates of remove_noise and their features (everything before the click rules of find_click_events):
    - Candidate generation (see generate_candidates)
    - Inputs of the features: impulsiveness score (see impulsiveness) and envelope / reference of each band
    - Features of each candidate (see candidate_features)

    Parameters
    ----------
    signal: np.ndarray
        The respiratory sound (if multichannel, only the first channel is used)
    fs: float
        Sample frequency

    Returns
    -------
    stages: dict
        The stages of generate_candidates and:
        - z, ed, scale, ar_coefficients, ar_weights: impulsiveness score, prediction error, local scale, AR
          coefficients and Huber weights (see impulsiveness)
        - ratio: envelope / reference of each band (bands x samples, padded; inf where there is no reference)
        - features: features of each candidate (see candidate_features)
    """
    stages = generate_candidates(signal, fs)
    envelope, reference = stages["envelope"], stages["reference"]

    ratio = envelope / np.where(np.isnan(reference), np.inf, np.maximum(reference, EPS))
    z, ed, scale, a, w = impulsiveness(stages["signal"], fs)
    features = candidate_features(stages["mask_protected"], ratio, z, stages["N"], fs)

    stages.update(z=z, ed=ed, scale=scale, ar_coefficients=a, ar_weights=w, ratio=ratio, features=features)
    return stages


def attenuate(stages: dict, mask_clicks: np.ndarray, click_reference: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Attenuation of the clicks and reconstruction of remove_noise (everything after the click rules of
    find_click_events):
    - Gain: in each band, inside the events of the clicks (mask_clicks), the envelope is brought down to G_FAC times
      the reference of the attenuation: min(1, G_FAC * reference / envelope). Inside a click, the reference is the
      immediate background (click_reference, see LOCAL_BG in find_click_events); elsewhere, that of the detection.
      With G_FAC ~ 0.015 the clicks are removed (not left at the background level)
    - The gain is smoothed with a moving average of GAIN_SMOOTH s (an abrupt gain step leaves tics)
    - Reconstruction in the MRA domain: sum of the band signals multiplied by their gains, so the signal is only
      modified where some gain is < 1 (no spreading by the synthesis filters)

    Parameters
    ----------
    stages: dict
        Output of generate_features (or generate_candidates): N, band_sig, envelope and reference
    mask_clicks: np.ndarray
        Events of the clicks (bands x samples, padded; output of find_click_events)
    click_reference: np.ndarray
        Reference for the attenuation inside the clicks (bands x samples, padded; NaN outside the clicks; output of
        find_click_events)
    fs: float
        Sample frequency

    Returns
    -------
    clean: np.ndarray
        The denoised signal (unpadded, length N)
    gain: np.ndarray
        Gain of each band (bands x samples, padded)
    """
    band_sig, envelope, reference = stages["band_sig"], stages["envelope"], stages["reference"]
    n_bands, n_tot = envelope.shape
    l_gain = round(GAIN_SMOOTH*fs)
    reference_att = np.where(np.isnan(click_reference), reference, click_reference)  # Reference for the attenuation

    gain = np.ones((n_bands, n_tot))
    for i in range(n_bands):
        m = mask_clicks[i]

        # Gain: envelope -> min(envelope, G_FAC*reference) inside the mask
        g = np.ones(n_tot)
        g[m] = np.minimum(1, G_FAC*reference_att[i, m] / np.maximum(envelope[i, m], EPS))
        gain[i] = uniform_filter1d(g, l_gain) if l_gain > 0 else g

    # Reconstruction in the MRA domain: the gain acts on the time-domain band signals,
    # so the signal is only modified where gain < 1 (no spreading by the synthesis filters)
    removed_all = (1 - gain)*band_sig            # bands x n_tot
    clean = (band_sig.sum(axis=0) - removed_all.sum(axis=0))[:stages["N"]]
    return clean, gain


def remove_noise(signal: np.ndarray, fs: float, return_details: bool = False):
    """
    Removes noise (clicks and other short broadband transients) from a respiratory sound signal, keeping the
    respiratory, adventitious and heart sounds. Based on soundwaveletSWT.m (originally an attenuator of heart sounds),
    with the constants of C4 (see the module docstring):
    - Decomposition: SWT (db8) [1] until the approximation is below ~15 Hz; levels 3-5 split into 2 half-bands
      (stationary wavelet packet [2]) -> 10 bands, each one reconstructed as a time-domain signal (MRA)
    - Detection: in each band, the envelope is compared with a reference level (median of the envelope between
      REF_INNER and REF_OUTER s at each side of the sample). Where the envelope exceeds K times the reference, an
      event is detected
    - Protection: events longer than MAX_EVENT are kept (in their band): they are respiratory/adventitious sounds
    - Classification: only the time spans of clicks are attenuated (broadband and strong in the detected bands, or
      impulsive: not predicted by an AR model; see find_click_events)
    - Attenuation (see attenuate): inside the events, the envelope of each band is brought down to G_FAC times the
      background (inside a click, the immediate background if lower than the reference)
    - Reconstruction: sum of the band signals (MRA, see band_signals) multiplied by their gains -> the signal
      only changes where some gain is < 1, and the < 15 Hz component (approximation) is removed

    Parameters
    ----------
    signal: np.ndarray
        The respiratory sound (if multichannel, only the first channel is used)
    fs: float
        Sample frequency
    return_details: bool
        If True, also returns a dict with the intermediate results (for visualization, see summary_plots)

    Returns
    -------
    clean: np.ndarray
        The denoised signal (same length as signal, without the < 15 Hz component)
    details: dict, optional
        Only if return_details. Intermediate results (rows = bands, from high to low frequency)

    References
    ----------
    .. [1] Nason, G. P., & Silverman, B. W. (1995). The stationary wavelet transform and some statistical
           applications. In Wavelets and Statistics, Lecture Notes in Statistics 103 (pp. 281-299). Springer.
    .. [2] Coifman, R. R., & Wickerhauser, M. V. (1992). Entropy-based algorithms for best basis selection.
           IEEE Trans. Information Theory, 38(2), 713-718.
    """
    # Candidate generation (decomposition, detection and protection of the long events) and features of the
    # candidates (see generate_features)
    stages = generate_features(signal, fs)
    signal, N = stages["signal"], stages["N"]
    detail, band_sig, band_info = stages["detail"], stages["band_sig"], stages["bands"]
    envelope, reference = stages["envelope"], stages["reference"]
    mask_reference, mask_protected = stages["mask_reference"], stages["mask_protected"]
    z, ed, scale, a, w = stages["z"], stages["ed"], stages["scale"], stages["ar_coefficients"], stages["ar_weights"]

    # Only the events of clicks are kept (classification of the candidates with the click rules)
    mask_clicks, click_span, click_reference, candidates = find_click_events(
        mask_protected, envelope, stages["ratio"], z, N, fs, features=stages["features"])

    # Attenuation of the events of the clicks and reconstruction (see attenuate)
    clean, gain = attenuate(stages, mask_clicks, click_reference, fs)

    if not return_details:
        return clean

    details = {
        "n_bands": stages["n_bands"],
        "levels": stages["levels"],                                    # Bands (1..n_bands)
        "bands": band_info,
        "candidates": candidates,                                      # Click candidates with the conditions of each rule

        "original": iswt_details(merge_bands(detail, band_info))[:N],  # Original signal (> 15 Hz)
        "detail": band_sig[:, :N],                                     # Signal decomposition
        "envelope": envelope[:, :N],                                   # Envelope
        "reference": reference[:, :N],                                 # Reference
        "threshold": K*reference[:, :N],                               # Threshold: K*reference
        "mask_reference": mask_reference[:, :N],                       # Mask x > threshold
        "mask_protected": mask_protected[:, :N],                       # Mask after the long-event protection
        "mask_clicks": mask_clicks[:, :N],                             # Mask of selected clicks
        "gain": gain[:, :N],                                           # Gain

        "click_span_reference": mask_reference.any(axis=0)[:N],        # Union of detected masks
        "click_span_preselected": mask_protected.any(axis=0)[:N],      # Union of masks (candidates)
        "click_span": click_span[:N],                                  # Union of masks of selected clicks

        "prediction_ar": signal - ed*signal.std(),                     # Predicted signal by AR model
        "prediction_error_ar": ed*signal.std(),                        # Prediction error of AR model
        "local_scale_ar": scale*signal.std(),                          # Local scale (std of prediction error max(local, global))
        "sample_weights_ar": np.r_[np.full(AR_ORDER, np.nan), w],      # Sample weights (Robust AR -> Huber)
        "impulsiveness": z[:N],                                        # Impulsiveness
        "coefficients_ar": a,                                          # AR coefficients

        "clean": clean,                                                # Signal filtered
        "detail_filtered": (band_sig*gain)[:, :N],                     # Signal decomposition filtered
        "removed_per_level": ((1 - gain)*band_sig)[:, :N],             # Signal residual
    }

    return clean, details
