# Complete Project Audit Report

**Date:** July 5, 2026
**Scope:** Complete repository audit of the HCI Mini-Project EEG Pipeline.

## 1. Dataset Structure
- **File:** `datasets/emotions.csv`
- **Structure:** Pre-computed statistical features (mean, std, min, max, etc.) and FFT magnitudes for 4 specific EEG channels across temporal windows, culminating in an affective label.

## 2. Meaning of Every Column
- Columns 1-2548 represent pre-computed descriptors derived from a raw Muse EEG signal (channels TP9, AF7, AF8, TP10). Examples include `mean_0_a` (statistical) and `fft_749_b` (frequency-domain).
- Column 2549 is the `label` column containing affective states: `POSITIVE`, `NEGATIVE`, `NEUTRAL`.
- **Note:** These are not raw continuous time-series voltage samples.

## 3. Dimensions
- **Rows:** 2,132
- **Columns:** 2,549

## 4. Missing Values
- **Count:** 0 (Clean dataset).

## 5. Duplicate Columns
- **Count:** 0

## 6. Duplicate Rows
- **Count:** 0

## 7. Class Distribution (Original Labels)
- `NEUTRAL`: 716
- `NEGATIVE`: 708
- `POSITIVE`: 708

## 8. Data Preprocessing Flow
- **Current Flow:** The script `preprocess.py` iterates over every row of `emotions.csv`, extracts the 2,548 numerical features, and treats this feature vector as a continuous time-domain signal array. It then applies `scipy.signal.welch` to this array to estimate power spectral density.
- **Flaw:** This is mathematically executable but scientifically invalid. Welch's method requires uniform time-series data, not a sorted array of previously extracted statistical and FFT features.

## 9. Feature Extraction Flow
- **Current Flow:** From the invalid PSD calculation, 5 "bandpowers" (Delta, Theta, Alpha, Beta, Gamma) and 4 statistical features (f1, f2, f3, f4) are saved into `features_epoched.csv`.

## 10. Label Generation Flow
- **Current Flow:** `train.py` reads the 9 pseudo-features. It creates 5 engineered indices (Beta/Alpha, Gamma power, Theta/Alpha, Stress, Engagement).
- It compares each index to its population mean to create 5 binary flags (`is_focus`, `is_memory`, etc.).
- It sums these flags into a `score`. If `score >= 3`, the final binary `label` is 1 (Active), else 0 (Inactive).

## 11. Training Pipeline
- **Current Flow:** The script drops the string `label` but **fails to drop the binary flags and the score**.
- **Flaw:** Massive Target Leakage. The model is trained on a feature matrix `X` that contains the exact components used to deterministically calculate `y`.

## 12. Evaluation Pipeline
- **Current Flow:** Uses standard `train_test_split` and metrics like `classification_report` and `accuracy_score`.
- **Flaw:** Because of target leakage, the reported accuracy (~99%+) is artificially inflated by the model simply reading the flags/score columns.

## 13. GUI Inference Pipeline
- **Current Flow:** `upgraded_gui.py` simulates real-time data by randomly sampling from `features_epoched.csv` or generating random inputs. It runs inference using `model.pkl`. It uses a `deque` of size 5 to smooth the probability outputs before triggering the UI bulb state.
- **Strength:** The smoothing queue and Tkinter `.after()` loop structure are valid and functional for an HCI prototype.

## 14. Saved Model Compatibility
- **Status:** The existing `model.pkl` expects 20 columns (9 base + 5 indices + 5 flags + 1 score). It is incompatible with a strictly clean (leakage-free) continuous feature vector.

## 15. Potential Target Leakage
- **Status:** CONFIRMED. The 5 binary flags and the `score` are present in the training set `X`.

## 16. Train/Test Contamination
- **Status:** The train/test split itself is standard, but the target leakage invalidates the separation. Furthermore, no stratified scaling or rigorous cross-validation is used across the codebase uniformly.

## 17. Incorrect or Unsupported Scientific Claims
- **Claim:** "Epoched into 1-second windows." -> **Unsupported**. The original data was epoched by the dataset creators, but `preprocess.py` does not perform temporal epoching.
- **Claim:** "Welch PSD extraction." -> **Unsupported**. The calculation is performed across feature columns, not time.
- **Claim:** "Real-time BCI." -> **Unsupported**. It is an offline simulation.

## 18. Duplicate Engineered Features
- **Status:** `gamma_power` is generated as an exact duplicate of the `gamma` bandpower in `train.py`.

## 19. Inconsistencies Between Training and GUI Inference
- **Status:** The GUI simulates 9 inputs, passes them through a feature builder (`compute_features_array`), and feeds 20 inputs to the model. While mathematically consistent with the leaked model, it is scientifically inconsistent with real physiological inference.

## 20. Reproducibility Issues
- Historical accuracies (78%, 94.7%, 99%) lack clear documentation of random seeds, leakage states, or datasets used. Different scripts (`test_new_dataset.py`, `check_accuracy.py`) point to fragmented experimental paths.
