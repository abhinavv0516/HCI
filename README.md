# Brainwave Bulb: HCI Interactive Prototype

An EEG-derived Human-Computer Interaction (HCI) prototype that maps multi-dimensional cognitive simulations into real-time visual environmental control.

## Project Overview
This repository contains a reproducible research framework bridging signal-derived features, non-linear machine learning heuristics, and real-time interaction design. By employing a 13-dimensional continuous feature space, the system utilizes a sub-millisecond Random Forest classifier to navigate cognitive thresholds. The output is stabilized via a double-ended queue (deque) smoothing buffer, offering highly responsive, flicker-free control over a virtual "Brainwave Bulb".

*Note: This system is a research-grade HCI proof-of-concept and UI interaction simulation. It is not intended for clinical medical diagnostics.*

## Features
- **Strictly Leakage-Free ML Pipeline**: Engineered strictly on 13 continuous dimensions without binary target contamination.
- **Microsecond Inference**: Native Python `time.perf_counter_ns()` benchmarking confirms sub-5ms inference latency.
- **HCI Visual Smoothing**: A 500ms effective smoothing window ensures stable binary state transitions, mitigating transient physiological noise.
- **Interactive GUI**: A Tkinter-based dashboard featuring live activation history, a gradient focus meter, and deterministic demo modes for publication-ready screenshot capture.

## Project Structure
```text
project/
├── data/                  # Raw and processed CSV feature sets
├── src/                   
│   ├── preprocessing/     # Clean, target-leakage-free data pipelines
│   ├── models/            # Legacy and current training scripts
│   ├── evaluation/        # Benchmarking and metric generation
│   └── gui/               # Tkinter interaction dashboard
├── models/                # Serialized .pkl ML models
├── results/               # CV metrics and latency benchmarks
├── paper_assets/          # 300 DPI publication-quality figures
├── reports/               # Scientific methodologies and dataset audits
├── tests/                 # Automated pytest anti-leakage suite
```

## Installation & Setup
1. **Clone the repository:**
   ```bash
   git clone https://github.com/abhinavv0516/HCI.git
   cd HCI
   ```
2. **Set up the virtual environment:**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```
3. **Install dependencies:**
   *(Ensure you have `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `pytest`, `joblib`)*
   ```bash
   pip install -r requirements.txt
   ```

## Usage
- **Run the GUI (HCI Dashboard):**
  ```bash
  python run_gui.py
  ```
- **Run the Clean Training Pipeline:**
  ```bash
  python run_training.py
  ```
- **Run Model Comparison & Latency Benchmarks:**
  ```bash
  python run_evaluation.py
  ```
- **Run Automated Tests (Anti-Leakage):**
  ```bash
  pytest tests/test_pipeline.py
  ```

## Scientific Scope & Limitations
- The current pre-processed dataset (`data/raw/emotions.csv`) provides 2,548 pre-calculated statistical and frequency-domain features per observation. The preprocessing pipeline acts as a **synthetic feature generator** rather than performing raw temporal signal acquisition. 
- The resulting machine learning models act as mathematically rigorous non-linear approximators of heuristic cognitive thresholds, validating the HCI response architecture rather than establishing new neurophysiological baselines.
