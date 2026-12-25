"""
calculate_rtf.py

Functions to calculate and preprocess the Time-Frequency Representations (RTF) from audio 
fragments.
"""


import numpy as np
from scipy.signal import ShortTimeFFT
from scipy.signal.windows import hann
from scipy.interpolate import interp1d
from skimage.color import rgb2lab
from skimage.transform import resize


EPS = 1e-7
GAMMA_DB = 1.5  # Gamma correction of the dB spectrogram (calculate_stft_db)

FMIN = 50
FMAX = 1050

# Espectrograma - STFT
N = 400  # Samples/window for STFT
HOP = 10  # Hop size (samples) for STFT
NFFT = 2048  # output samples/winndow for FFT

# Imagen de salida
IMG_SIZE = 224

# Custom colormap (64 colors, RGB in [0, 1])
COLORMAP = np.array([
    [0.945098042488098, 0.968627452850342, 0.949019610881805],
    [0.810084044933319, 0.915966391563416, 0.842016816139221],
    [0.675070047378540, 0.863305330276489, 0.735014021396637],
    [0.540056049823761, 0.810644268989563, 0.628011226654053],
    [0.405042022466660, 0.757983207702637, 0.521008431911469],
    [0.270028024911881, 0.705322146415710, 0.414005607366562],
    [0.135014012455940, 0.652661085128784, 0.307002812623978],
    [0, 0.600000023841858, 0.200000002980232],
    [0.0416666679084301, 0.616666674613953, 0.191666662693024],
    [0.0833333358168602, 0.633333325386047, 0.183333337306976],
    [0.125000000000000, 0.650000035762787, 0.174999997019768],
    [0.166666671633720, 0.666666686534882, 0.166666671633720],
    [0.208333328366280, 0.683333337306976, 0.158333331346512],
    [0.250000000000000, 0.700000047683716, 0.150000005960464],
    [0.291666656732559, 0.716666698455811, 0.141666665673256],
    [0.333333343267441, 0.733333349227905, 0.133333340287209],
    [0.375000000000000, 0.750000000000000, 0.125000000000000],
    [0.416666656732559, 0.766666650772095, 0.116666667163372],
    [0.458333343267441, 0.783333361148834, 0.108333334326744],
    [0.500000000000000, 0.800000011920929, 0.100000001490116],
    [0.541666686534882, 0.816666662693024, 0.0916666686534882],
    [0.583333313465118, 0.833333373069763, 0.0833333358168602],
    [0.625000000000000, 0.850000023841858, 0.0750000029802322],
    [0.666666686534882, 0.866666674613953, 0.0666666701436043],
    [0.708333313465118, 0.883333325386047, 0.0583333335816860],
    [0.750000000000000, 0.899999976158142, 0.0500000007450581],
    [0.791666686534882, 0.916666686534882, 0.0416666679084301],
    [0.833333313465118, 0.933333337306976, 0.0333333350718021],
    [0.875000000000000, 0.949999988079071, 0.0250000003725290],
    [0.916666686534882, 0.966666698455811, 0.0166666675359011],
    [0.958333313465118, 0.983333349227905, 0.00833333376795054],
    [1, 1, 0],
    [1, 0.977777779102325, 0.0111111113801599],
    [1, 0.955555558204651, 0.0222222227603197],
    [1, 0.933333337306976, 0.0333333350718021],
    [1, 0.911111116409302, 0.0444444455206394],
    [1, 0.888888895511627, 0.0555555559694767],
    [1, 0.866666674613953, 0.0666666701436043],
    [1, 0.844444453716278, 0.0777777805924416],
    [1, 0.822222232818604, 0.0888888910412788],
    [1, 0.800000011920929, 0.100000001490116],
    [1, 0.777777791023254, 0.111111111938953],
    [1, 0.755555570125580, 0.122222222387791],
    [1, 0.733333349227905, 0.133333340287209],
    [1, 0.711111128330231, 0.144444450736046],
    [1, 0.688888907432556, 0.155555561184883],
    [1, 0.666666686534882, 0.166666671633720],
    [1, 0.644444465637207, 0.177777782082558],
    [1, 0.622222244739533, 0.188888892531395],
    [1, 0.600000023841858, 0.200000002980232],
    [1, 0.450000017881393, 0.150000005960464],
    [1, 0.300000011920929, 0.100000001490116],
    [1, 0.150000005960464, 0.0500000007450581],
    [1, 0, 0],
    [0.899999976158142, 0, 0],
    [0.800000011920929, 0, 0],
    [0.699999988079071, 0, 0],
    [0.600000023841858, 0, 0],
    [0.500000000000000, 0, 0],
    [0.400000005960465, 0, 0],
    [0.300000011920929, 0, 0],
    [0.200000002980232, 0, 0],
    [0.100000001490116, 0, 0],
    [0, 0, 0],
])


def one_channel(cmap: np.ndarray) -> np.ndarray:
    lab = rgb2lab(cmap)
    t = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(lab, axis=0), axis=1))])  # CIELAB arc length

    return (1 - t/t[-1])**3


COLORMAP_1CH = one_channel(COLORMAP)


def calculate_stft(signal: np.ndarray, fs: float) -> np.ndarray:
    """
    Calculates the Short-Time Fourier Transform and computes the spectrogram, in log-frequency and
    dB:
    - Calculates the STFT (Hann window - 400 samples; hop - 10 samples; 2048 samples FFT)
    - Converts absolute scale to dB
    - STFT normalization (max = 0 dB)
    - Crop frequencies [50 - 1050] Hz
    - Log frequency
    
    Parameters
    ----------
    signal: np.ndarray
        The respiratory sound
    fs: float
        Sample frequency
    
    Returns
    -------
    S_log: np.ndarray
        The spectogram
    """
    # STFT calculation and spectrogram
    stft = ShortTimeFFT(hann(N), HOP, fs, mfft=NFFT, scale_to="psd")
    spectrogram = stft.spectrogram(signal)
    f = stft.f
    
    # Crop frequencies
    mask = (f >= FMIN) & (f <= FMAX)
    f_masked = f[mask]
    spectrogram_masked = spectrogram[mask]

    # spectrogram_dB = 10*np.log10(spectrogram_masked/spectrogram_masked.max() + EPS)  # Convertir a dB
    
    # log frequency
    # f_log = np.geomspace(f_masked.min(), f_masked.max(), len(f_masked))
    # S_log = interp1d(f_masked, spectrogram_masked/spectrogram_masked.max(), axis=0, kind="linear")(f_log)
    
    # Custom colormap (one channel), continuous over the normalized linear amplitude
    S = spectrogram_masked/spectrogram_masked.max()
    S_cmap = np.interp(S, np.linspace(0, 1, len(COLORMAP_1CH)), COLORMAP_1CH)

    return S_cmap


def calculate_stft_db(signal: np.ndarray, fs: float) -> np.ndarray:
    """
    Same as calculate_stft, but with the amplitude in dB (log amplitude) instead of linear:
    - Calculates the STFT (Hann window - 400 samples; hop - 10 samples; 2048 samples FFT)
    - Crop frequencies [50 - 1050] Hz
    - STFT normalization (max = 0 dB) and conversion to dB, with a floor of 10·log10(EPS) = -70 dB
    - Linear mapping of [-70, 0] dB to [0, 1] and gamma correction (GAMMA_DB)
    - One channel of the custom colormap for dB: the colors of COLORMAP placed at their CIELAB arc
      length (perceptually uniform) and without the implicit gamma of COLORMAP_1CH, i.e. 1 - x
      (1 = no energy, as COLORMAP_1CH)

    Parameters
    ----------
    signal: np.ndarray
        The respiratory sound
    fs: float
        Sample frequency

    Returns
    -------
    S_cmap: np.ndarray
        The spectogram
    """
    # STFT calculation and spectrogram
    stft = ShortTimeFFT(hann(N), HOP, fs, mfft=NFFT, scale_to="psd")
    spectrogram = stft.spectrogram(signal)
    f = stft.f

    # Crop frequencies
    mask = (f >= FMIN) & (f <= FMAX)
    spectrogram_masked = spectrogram[mask]

    # dB relative to the maximum, in [10·log10(EPS), 0] dB
    S_dB = 10*np.log10(spectrogram_masked/spectrogram_masked.max() + EPS)
    db_floor = 10*np.log10(EPS)

    # [-70, 0] dB -> [0, 1] and gamma correction
    S = np.clip((S_dB - db_floor)/(-db_floor), 0, 1)**GAMMA_DB

    # Custom colormap for dB (one channel, perceptually uniform: 1 - x)
    S_cmap = 1 - S

    return S_cmap


CALCULATE_RTF = {"STFT": calculate_stft, "STFT_dB": calculate_stft_db}


def calculate_rtf(rtf_type: str, signal: np.ndarray, fs: float) -> np.ndarray:
    """
    Calculates and computes the given RTF and resizes it to a constant image size (224 x 224).
    
    Parameters
    ----------
    rtf_type: str
        The desired RTF to compute
    signal: np.ndarray
        The respiratory sound
    fs: float
        Sample frequency
        
    Returns
    -------
    np.ndarray
        The desired RTF
    """
    rtf_fn = CALCULATE_RTF[rtf_type]
    rtf = rtf_fn(signal, fs)  # Calculate RTF
    rtf_resized = np.flipud(resize(rtf, (IMG_SIZE, IMG_SIZE)))  # reshape
    
    return rtf_resized.astype(np.float32)
