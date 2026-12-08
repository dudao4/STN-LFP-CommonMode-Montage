"""
Shared analysis parameters — corresponds to Section 1 of compare_mono_vs_bipolar.m.

All hardcoded paths (./project_root\\...) are gathered here so relocation only
requires editing this file.
"""

from pathlib import Path

from scipy.signal import butter

# ---------------------------------------------------------------------------
# Paths (update PROJECT_ROOT if the repo moves)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(r"./project_root")
DIR_MONO_OFF = PROJECT_ROOT / "单极分析" / "off" / "Processed_Step1_AutoCleaned"
DIR_MONO_ON  = PROJECT_ROOT / "单极分析" / "on"  / "Processed_Step1_AutoCleaned"
DIR_BIP_OFF  = PROJECT_ROOT / "双极分析" / "off" / "Processed_Step1_AutoCleaned"
DIR_BIP_ON   = PROJECT_ROOT / "双极分析" / "on"  / "Processed_Step1_AutoCleaned"

# Raw (unprocessed) data directories — used by preprocessing.py
DIR_RAW_BIP_ON  = PROJECT_ROOT / "双极分析" / "on"
DIR_RAW_BIP_OFF = PROJECT_ROOT / "双极分析" / "off"
DIR_RAW_MONO_ON = PROJECT_ROOT / "单极分析" / "on"
DIR_RAW_MONO_OFF = PROJECT_ROOT / "单极分析" / "off"

# ---------------------------------------------------------------------------
# Signal parameters
# ---------------------------------------------------------------------------
SRATE    = 250          # Hz
WIN_LEN  = 2 * SRATE    # samples (2 s)
OVERLAP  = round(WIN_LEN * 0.5)
N_CHANS  = 8

# ---------------------------------------------------------------------------
# Frequency bands
# ---------------------------------------------------------------------------
BANDS = {
    "Theta": (4, 8),
    "Alpha": (8, 12),
    "Beta":  (13, 30),
    "Gamma": (50, 100),
}
BAND_NAMES    = list(BANDS.keys())
N_BANDS       = len(BAND_NAMES)
FIT_RANGE     = (2, 45)          # 1/f fitting range (Hz)
FEATURE_LABELS = BAND_NAMES + ["1/f_Slope"]
N_FEATURES     = len(FEATURE_LABELS)

# ---------------------------------------------------------------------------
# Time-domain feature labels (D5)
# ---------------------------------------------------------------------------
TIME_LABELS = ["Kurtosis", "Skewness", "TransientRate", "ZeroCrossRate"]
N_TIME      = len(TIME_LABELS)

# ICC feature labels (D6 = spectral + time)
ALL_FEAT_LABELS_ICC = FEATURE_LABELS + TIME_LABELS
N_FEAT_ICC          = len(ALL_FEAT_LABELS_ICC)

# ---------------------------------------------------------------------------
# Filter
# ---------------------------------------------------------------------------
HP_CUTOFF = 2.0           # 2 Hz highpass before feature extraction
HP_ORDER  = 4


def design_hp_filter():
    """Return (b, a) coefficients for the 4th-order 2-Hz Butterworth highpass."""
    return butter(HP_ORDER, HP_CUTOFF / (SRATE / 2), "high")

# ---------------------------------------------------------------------------
# FDR threshold
# ---------------------------------------------------------------------------
FDR_Q = 0.05

# ---------------------------------------------------------------------------
# Preprocessing parameters (correspond to 预处理代码.m)
# ---------------------------------------------------------------------------
PREPROC_CROP_SEC    = 5        # seconds to trim from start
PREPROC_WINSOR_UV   = 5000     # µV clipping threshold
PREPROC_HP_FREQ     = 1.0      # highpass cutoff (Hz)
PREPROC_LP_FREQ     = 95.0     # anti-aliasing lowpass (Hz)
PREPROC_LP_ORDER    = 6
PREPROC_HP_ORDER    = 4
PREPROC_LINE_FREQS  = [50, 100]  # Hz — China mains + 1st harmonic
PREPROC_NOTCH_Q     = 30
PREPROC_FALLBACK_SRATE = 1000

# ---------------------------------------------------------------------------
# Channel labels
# ---------------------------------------------------------------------------
CH_LABELS_ALL     = [f"Ch {i}" for i in range(1, N_CHANS + 1)]
CH_LABELS_R3      = ["1+3-", "2+4-", "3+2-", "4+1-"]
CH_LABELS_L3      = ["5+7-", "6+8-", "7+6-", "8+5-"]
CH_LABELS_R_SNR   = ["Right (1+3-)", "Right (2+4-)", "Right (3+2-)", "Right (4+1-)"]
CH_LABELS_L_SNR   = ["Left (5+7-)",  "Left (6+8-)",  "Left (7+6-)",  "Left (8+5-)"]
DIRECTION_LABELS  = ["Dorsal", "Dorso-Mid", "Ventro-Mid", "Ventral"]

# Monopolar depth labels (D3: depth gradient via monopolar channels)
CH_LABELS_R_DEPTH = ["C1 (deepest)", "C2", "C3", "C4 (shallowest)"]
CH_LABELS_L_DEPTH = ["C5 (deepest)", "C6", "C7", "C8 (shallowest)"]
