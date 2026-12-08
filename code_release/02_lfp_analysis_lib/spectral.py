"""
Spectral feature extraction -- corresponds to extract_feature_matrix and
extractFeaturesFromSig in the MATLAB code.

Every channel signal is segmented into valid (non-NaN) windows of length WIN_LEN,
4th-order 2-Hz highpass filtered, Welch PSD computed, then:

- Band power = integral of PSD(f) df over each band (rectangle rule: sum x df)
- 1/f slope = linear fit to log10(f) vs log10(PSD) over FIT_RANGE (2-45 Hz)
"""

import numpy as np
from scipy.signal import filtfilt, welch

from . import config


# Module-level filter (computed once, as in the MATLAB code)
_b_hp, _a_hp = config.design_hp_filter()


def _compute_psd(signal: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
    """
    Segment *signal* into valid windows, filter each, average Welch PSDs.

    Returns (f_axis, mean_psd) or (None, None) if no valid windows.
    """
    is_valid = ~np.isnan(signal)
    dm = np.diff(np.concatenate([[0], is_valid.astype(int), [0]]))
    starts = np.where(dm == 1)[0]
    ends   = np.where(dm == -1)[0] - 1

    psd_segments = []
    for s, e in zip(starts, ends):
        seg = signal[s:e + 1]
        if len(seg) >= config.WIN_LEN:
            seg_f = filtfilt(_b_hp, _a_hp, seg)
            nfft = 2 ** int(np.ceil(np.log2(config.WIN_LEN)))
            f, p = welch(seg_f, fs=config.SRATE, nperseg=config.WIN_LEN,
                         noverlap=config.OVERLAP, nfft=nfft)
            psd_segments.append(p)

    if not psd_segments:
        return None, None
    return f, np.mean(psd_segments, axis=0)


def extract_features_from_signal(signal: np.ndarray) -> np.ndarray:
    """
    Extract feature vector (n_bands band powers + 1/f slope) from a
    single-channel time series.

    Returns (n_bands + 1,) array or all NaN on failure.
    """
    n_feat = config.N_BANDS + 1
    f_axis, psd = _compute_psd(signal)
    if f_axis is None:
        return np.full(n_feat, np.nan)

    df = f_axis[1] - f_axis[0]
    feat = np.empty(n_feat)

    # Band power
    for b, name in enumerate(config.BAND_NAMES):
        lo, hi = config.BANDS[name]
        mask = (f_axis >= lo) & (f_axis <= hi)
        feat[b] = np.sum(psd[mask]) * df

    # 1/f slope — filter NaN/Inf before polyfit (matching snr.py)
    lo, hi = config.FIT_RANGE
    mask = (f_axis >= lo) & (f_axis <= hi)
    if np.sum(mask) >= 2:
        log_f_fit = np.log10(f_axis[mask])
        log_p_fit = np.log10(psd[mask])
        ok = ~np.isnan(log_p_fit) & ~np.isinf(log_p_fit)
        if ok.sum() >= 2:
            coeffs = np.polyfit(log_f_fit[ok], log_p_fit[ok], 1)
            feat[n_feat - 1] = coeffs[0]
        else:
            feat[n_feat - 1] = np.nan
    else:
        feat[n_feat - 1] = np.nan
    return feat


def rel_beta(signal: np.ndarray) -> float:
    """
    Relative beta power = beta_abs(13-30 Hz) / total_power(2-100 Hz).

    Returns NaN if no valid segments exist. Delegates PSD computation to
    _compute_psd() and integrates the beta (13-30 Hz) and total (2-100 Hz)
    bands from the averaged PSD.
    """
    f, psd = _compute_psd(signal)
    if f is None:
        return np.nan
    df = f[1] - f[0]
    beta = np.sum(psd[(f >= 13) & (f <= 30)]) * df
    total = np.sum(psd[(f >= 2) & (f <= 100)]) * df
    return beta / total if total > 0 else np.nan


def abs_band_log_power(signal: np.ndarray, band: tuple[float, float]) -> float:
    """
    Absolute log-band-power in dB (ref 1 uV^2/Hz), matching Fleeting et al. 2026.

    Returns log10 of the integrated PSD over *band*, or NaN if no valid segments.
    """
    f, psd = _compute_psd(signal)
    if f is None:
        return np.nan
    df = f[1] - f[0]
    lo, hi = band
    band_power = np.sum(psd[(f >= lo) & (f <= hi)]) * df
    return np.log10(band_power) if band_power > 0 else np.nan


def extract_feature_matrix(directory) -> tuple[np.ndarray, list[str]]:
    """
    Load all .mat files in *directory*, extract features per channel.

    Returns:
        results  : (n_files x N_CHANS x (n_bands+1)) float array
        filenames: list of filenames in matching order
    """
    from . import io_utils

    filenames = io_utils.list_mat_files(directory)
    n_files   = len(filenames)
    n_feat    = config.N_BANDS + 1
    results   = np.full((n_files, config.N_CHANS, n_feat), np.nan)

    for m, fname in enumerate(filenames):
        try:
            sig = io_utils._load_signal(directory / fname)
        except (KeyError, OSError):
            continue
        n_ch = min(sig.shape[0], config.N_CHANS)
        for ch in range(n_ch):
            results[m, ch, :] = extract_features_from_signal(sig[ch, :])

    return results, filenames
