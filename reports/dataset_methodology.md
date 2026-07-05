# Dataset & Preprocessing Methodology

**Date:** July 5, 2026
**Scope:** Verification of `emotions.csv` and scientific validation of the preprocessing pipeline.

## 1. Dataset Verification
- **Dataset Source:** J.J. Bird's EEG Emotions dataset from Kaggle.
- **Row Representation:** Each row represents exactly one second of EEG activity recorded from a subject.
- **Column Representation:** The columns do **not** represent raw temporal samples. The 2,548 numerical columns represent *pre-computed* statistical features (e.g., `mean_0_a`, `std_1_b`) and Fast Fourier Transform (FFT) magnitudes (e.g., `fft_0_b`) extracted by the original authors.
- **Hardware Verified:** The data was recorded using a Muse headband, which implies 4 channels (TP9, AF7, AF8, TP10) and a 256 Hz sampling rate, but the dataset itself is already processed into higher-order features rather than raw multi-channel voltage time series.

## 2. Preprocessing Analysis (The Welch PSD Issue)
- **Original Claim:** "Continuous EEG recordings were epoched into 1-second windows, and Welch's Power Spectral Density (PSD) was applied."
- **Scientific Reality:** The original script (`preprocess.py`) iterates over the 2,548 pre-computed statistical/FFT columns and incorrectly applies `scipy.signal.welch` across the feature vector as if it were a 2,548-sample temporal signal. 
- **Conclusion:** Welch's method requires uniform, time-domain signal data. Applying it across a heterogeneous feature vector is mathematically executable but scientifically invalid. The resulting 9 features (pseudo-bandpowers and stats) essentially act as pseudo-random projections of the original dataset.

## 3. Paper Claims & Limitations
To ensure the scientific integrity of the IEEE paper, the following guidelines **MUST** be adhered to:

### Claims That Cannot Be Made:
1. **Do not claim** that the project performs physiological, temporal EEG signal processing via Welch's method.
2. **Do not claim** that the output bands (Delta, Theta, Alpha, Beta, Gamma) in `features_epoched.csv` represent genuine biological brainwave oscillations derived from this specific pipeline.

### Claims That Can Be Defended (The HCI Pivot):
1. **The HCI Data Generator:** The dataset (`emotions.csv`) and the flawed preprocessing script should be described collectively as a **synthetic feature generator**. This generator provides high-dimensional, continuous simulated input to the HCI system.
2. **The Machine Learning Proxy:** The paper must frame the Random Forest model not as a clinical diagnostic tool, but as a sub-millisecond, non-linear function approximator that successfully learns to navigate a heuristic threshold space to drive a real-time responsive graphical interface.
