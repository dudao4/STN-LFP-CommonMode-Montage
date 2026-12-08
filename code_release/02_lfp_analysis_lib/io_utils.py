"""
Data loading and patient matching.

MATLAB .mat files: cell array {1,1}=signal matrix (channels x samples),
{1,5}=sample rate string.  Signal field checked in order:
data_ica -> data_new -> data.
"""

import re
from pathlib import Path

import numpy as np
import scipy.io as sio


def _load_signal(filepath: Path) -> np.ndarray:
    """
    Load a single .mat file, returning the signal matrix (channels x samples).

    Tries field names in order: data_ica -> data_new -> data.
    Transposes to (channels x samples) if needed.
    """
    mat = sio.loadmat(str(filepath))
    ds = None
    for key in ("data_ica", "data_new", "data"):
        if key in mat:
            ds = mat[key]
            break
    if ds is None:
        raise KeyError(f"No recognised signal field in {filepath}")

    sig = np.asarray(ds[0, 0], dtype=np.float64)
    if sig.shape[0] > sig.shape[1]:
        sig = sig.T
    return sig


def list_mat_files(directory: Path) -> list[str]:
    """Return sorted list of .mat filenames in *directory*."""
    return sorted(p.name for p in directory.glob("*.mat"))


# ---------------------------------------------------------------------------
# Known filename typos — normalise before matching
# (disk filenames have inconsistent Pinyin; these are the same patients)
# ---------------------------------------------------------------------------
_ALIAS_MAP = {
    "P02":   "P02",    # bip file has "P02n" (extra 'n')
    "P02n":  "P02",
    "P11": "P11", # bip file has "nixuelaing" (swapped 'i'/'a')
    "nixuelaing": "P11",
}


def get_patient_id(filename: str) -> str:
    """
    Strip recording-type prefix (1=mono, 2=bip), DBS-state suffix
    (off/on), and .mat extension, then normalise known Pinyin typos
    via _ALIAS_MAP so the same patient matches across mono/bipolar.

    Examples: "zhangsan1off.mat" -> "zhangsan"
              "lisi2on.mat"     -> "lisi"
              "P02n2off.mat" -> "P02"  (alias normalised)
    """
    base = re.sub(r"\d+(on|off)\.mat$", "", filename, flags=re.IGNORECASE)
    return _ALIAS_MAP.get(base, base)


def match_patients(mono_files: list[str], bip_files: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """
    Return (mono_indices, bip_indices) of matched patients.

    Uses the filename base (patient ID) stripped of medication-state suffix.
    """
    mono_bases = [get_patient_id(f) for f in mono_files]
    bip_bases  = [get_patient_id(f) for f in bip_files]

    # Find intersection preserving order of mono_files
    common = set(mono_bases) & set(bip_bases)
    mono_idx = np.array([i for i, b in enumerate(mono_bases) if b in common])
    bip_idx  = np.array([bip_bases.index(mono_bases[i]) for i in mono_idx])
    return mono_idx, bip_idx
