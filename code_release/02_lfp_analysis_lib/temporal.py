"""
Time-domain feature extraction -- corresponds to extract_time_features and
extractTimeDomainMatrix in the MATLAB code.

Four features per channel:
  1. Kurtosis        -- tailedness of the amplitude distribution
  2. Skewness        -- asymmetry of the amplitude distribution
  3. Transient rate  -- proportion of samples exceeding +/-2 SD
  4. Zero-cross rate -- rate of sign changes (surrogate for dominant frequency)
"""

import numpy as np
from scipy.signal import filtfilt
from scipy.stats import kurtosis as sp_kurtosis, skew as sp_skewness

from . import config

# Shared filter (same as spectral module)
_b_hp, _a_hp = config.design_hp_filter()


def extract_time_features(signal: np.ndarray) -> dict[str, float]:
    """
    Extract 4 time-domain features from a 1-D signal.

    Returns dict with keys kurtosis, skewness, transient_rate, zero_cross_rate.
    All NaN if fewer than 10 valid samples.
    """
    signal = signal[~np.isnan(signal)]
    if len(signal) < 10:
        return {"kurtosis": np.nan, "skewness": np.nan,
                "transient_rate": np.nan, "zero_cross_rate": np.nan}

    s = signal - np.mean(signal)

    return {
        "kurtosis": float(sp_kurtosis(s, fisher=True)),
        "skewness": float(sp_skewness(s)),
        "transient_rate": float(np.sum(np.abs(s) > 2 * np.std(s)) / len(s)),
        "zero_cross_rate": float(
            np.sum(np.diff(np.sign(s)) != 0) / (len(s) - 1)
        ),
    }


def extract_time_domain_matrix(
    dir_mono,
    dir_bip,
    mono_files: list[str],
    bip_files: list[str],
    mono_idx: np.ndarray,
    bip_idx: np.ndarray,
    d1_pairs: list,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Load matched patients' raw time series, extract time-domain features.

    Returns mono_t, bip_t: (nPatients x nPairs x 4) float arrays.
    """
    from . import io_utils

    n_d1   = len(d1_pairs)
    n_time = 4
    n_p    = len(mono_idx)
    mono_t = np.full((n_p, n_d1, n_time), np.nan)
    bip_t  = np.full((n_p, n_d1, n_time), np.nan)
    keys   = ["kurtosis", "skewness", "transient_rate", "zero_cross_rate"]

    for pi in range(n_p):
        try:
            sig_m = io_utils._load_signal(dir_mono / mono_files[mono_idx[pi]])
            sig_b = io_utils._load_signal(dir_bip / bip_files[bip_idx[pi]])
        except (KeyError, OSError):
            continue

        for d in range(n_d1):
            bip_ch  = d1_pairs[d]["bip_ch"]
            mono_ch = d1_pairs[d]["mono_ch"]
            if bip_ch < sig_b.shape[0] and mono_ch < sig_m.shape[0]:
                ms = filtfilt(_b_hp, _a_hp, sig_m[mono_ch, :])
                bs = filtfilt(_b_hp, _a_hp, sig_b[bip_ch, :])
                fm = extract_time_features(ms)
                fb = extract_time_features(bs)
                for ki, k in enumerate(keys):
                    mono_t[pi, d, ki] = fm[k]
                    bip_t[pi, d, ki]  = fb[k]
    return mono_t, bip_t
