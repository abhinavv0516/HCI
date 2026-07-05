# Verified Paper Facts

These are the strict, verified facts that can be safely inserted into your IEEE paper.

## 1. Dataset & Preprocessing
- **Source Data Dimensions:** 2,132 observations by 2,549 features (pre-computed statistical and FFT features).
- **Final Feature Count:** Exactly 13 continuous features.
- **Base Features (5 Bands + 4 Stats):** `delta`, `theta`, `alpha`, `beta`, `gamma`, `f1`, `f2`, `f3`, `f4`.
- **Engineered Cognitive Indices (4):** 
  1. `beta_alpha` = $\frac{\beta}{\alpha + 1e^{-6}}$
  2. `theta_alpha` = $\frac{\theta}{\alpha + 1e^{-6}}$
  3. `stress_index` = $\frac{\beta + \gamma}{\alpha + 1e^{-6}}$
  4. `engagement_index` = $\frac{\beta}{\alpha + \theta + 1e^{-6}}$
- **Class Distribution:** 429 Inactive (0), 1703 Active (1).
- **Label Generation Procedure:** Heuristic thresholding. A sample is labeled 'Active' if at least 3 of the following 5 flags exceed their population mean: `is_focus`, `is_memory`, `is_relaxed`, `is_stressed`, `is_engaged`. (Note: these flags were strictly excluded from the ML feature matrix to prevent target leakage).

## 2. Machine Learning Pipeline
- **Hyperparameters (RF):** `RandomForestClassifier(n_estimators=100, random_state=42)`.
- **Cross-Validation:** 5-fold Stratified Cross-Validation (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`).
- **Best Clean Accuracy:** 99.84% (Random Forest).
- **Ablation Results:** Base Features alone yielded 94.68%. Adding the engineered indices increased accuracy to 99.84%, proving the model successfully reversed-engineered the heuristic logic mathematically from the indices.

## 3. HCI Interaction & GUI
- **Inference Latency:** The Random Forest model executes inference in ~5-6 milliseconds per sample.
- **Smoothing Configuration:** A double-ended queue (`deque(maxlen=5)`).
- **GUI Update Interval:** 100 milliseconds via Tkinter `.after(100)`.
- **Effective Smoothing Window:** 500 milliseconds (5 samples × 100ms).
- **GUI Behavior:** The visual Brainwave Bulb state toggles ON if the arithmetic mean of the last 5 probability predictions is $\ge 0.5$.

## 4. Claims That MUST NOT Be Made
1. **DO NOT** claim the system performed raw time-series Welch PSD.
2. **DO NOT** claim the 'Active/Inactive' labels are a clinically validated cognitive ground truth (they are mathematically derived heuristics).
3. **DO NOT** claim the GUI is connected to a live EEG headset; it is a simulated, near-real-time HCI prototype.
