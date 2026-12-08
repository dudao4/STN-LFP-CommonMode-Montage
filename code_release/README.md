# Analysis Code Release — Monopolar vs. Bipolar STN-LFP Common-Mode Study

This repository contains the de-identified MATLAB and Python analysis scripts accompanying the manuscript:
**"Common-mode contamination, not electrode geometry, explains spectral differences between monopolar and bipolar in vivo subthalamic nucleus (STN) LFP recordings"** (*Journal of Neural Engineering*).

> **Data Privacy Notice:** No raw intracranial LFP waveforms, clinical scores, or patient identifiers are included in this repository. All file paths are configured as relative placeholders (`./data`, `./results`). Requests for de-identified data access may be directed via email to the corresponding author, subject to institutional ethics committee approval.

## Repository Structure

| Directory | Scripts | Purpose |
|---|---|---|
| `01_preprocessing/` | `preprocess_lfp_cleanline.m` | MATLAB/EEGLAB unified preprocessing (NaN interpolation, 1 Hz 4th-order zero-phase Butterworth HP, $\pm 5{,}000\ \mu\text{V}$ winsorising, 95 Hz 6th-order anti-aliasing LP, 250 Hz resampling, CleanLine 50 Hz removal). |
| `02_lfp_analysis_lib/` | `config.py`, `io_utils.py`, `spectral.py`, `temporal.py`, `statistics.py` | Reusable Python modules for `.mat` loading, Welch PSD & 1/f aperiodic fitting, 6 full-length temporal-ordering metrics (Hjorth mobility/complexity, crest factor, autocorrelation $\tau_{1/e}$, zero-crossing interval CV, normalised permutation entropy), and paired nonparametric/TOST statistics. |
| `03_core_statistics/` | `01_feature_matrix.py` – `04_temporal_ordering_tests.py` | Primary 11-feature matrix extraction, patient-level paired Wilcoxon + BH-FDR, paired $t$-TOST equivalence ($|d| < 0.5$), repeated-measures Bland–Altman, and full-length temporal-ordering tests. |
| `04_mechanisms/` | `01_cmrr_and_coherence.py` – `04_adbs_subband_interhemi.py` | Signal-level CMRR, within-STN and inter-hemispheric coherence, monopolar PC1 SVD spatial load, 2/4/6 mm inter-contact spacing, beta-burst quantification, Low- vs High-Beta sub-band dissociation, and 200 ms single-threshold open-loop aDBS simulation. |
| `05_algorithms_and_adc/` | `01_twelve_algo_benchmark.py` – `05_raw_m3_and_controls.py` | Unified benchmark of 12 monopolar-to-bipolar conversion algorithms (M3, CAL, FCAL, OPT, PCA1, CAR, LAP, M2sub, MREF, QMAP, STFTH, AGATE), shared-seed patient-level bootstrap ($B = 5{,}000$), raw 24-bit ADC quantisation/excursion audit, and pre-filter `raw_M3` control. |
| `06_clinical_inference/` | `01_cluster_perm_and_blom_lmm.py`, `02_clinical_correlations.py` | Contralateral MDS-UPDRS-III rigidity–bradykinesia correlations, appendicular sensitivity, exact $2^{19}$ patient-cluster sign-flip permutation, patient-block bootstrap, and Blom inverse-normal-transformed random-intercept LMM (LRT). |
| `07_figures/` | `fig1_schematic.py` – `figS2_temporal_tost.py` | Vector PDF figure generation scripts for main Figures 1–8 and Supplementary Figures S1–S2. |

## Environment
- **MATLAB** (R2021a+ with Signal Processing Toolbox and EEGLAB / CleanLine plugin) for `01_preprocessing/`.
- **Python 3.10+** (`pip install -r requirements.txt`) for `02_lfp_analysis_lib/` through `07_figures/`.
