import time
import numpy as np
import pandas as pd
from collections import deque
from sklearn.ensemble import RandomForestClassifier

from src.preprocessing.validated_pipeline import load_and_validate_data

def benchmark_latencies():
    print("Loading data and model...")
    X, y = load_and_validate_data("wavesMODEL/features_epoched.csv")
    rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X, y)
    
    sample_raw = X.iloc[0].to_dict() # Dictionary simulating incoming raw row
    
    # 1. Feature Construction Latency (Mocking the math inside GUI)
    feature_times = []
    for _ in range(1000):
        start = time.perf_counter_ns()
        b_a = sample_raw['beta'] / (sample_raw['alpha'] + 1e-6)
        t_a = sample_raw['theta'] / (sample_raw['alpha'] + 1e-6)
        s_i = (sample_raw['beta'] + sample_raw['gamma']) / (sample_raw['alpha'] + 1e-6)
        e_i = sample_raw['beta'] / (sample_raw['alpha'] + sample_raw['theta'] + 1e-6)
        features = [
            sample_raw['delta'], sample_raw['theta'], sample_raw['alpha'], 
            sample_raw['beta'], sample_raw['gamma'],
            sample_raw['f1'], sample_raw['f2'], sample_raw['f3'], sample_raw['f4'],
            b_a, t_a, s_i, e_i
        ]
        end = time.perf_counter_ns()
        feature_times.append((end - start) / 1_000_000.0)
        
    # 2. Model Inference Latency
    sample_df = pd.DataFrame([features], columns=X.columns)
    inference_times = []
    for _ in range(1000):
        start = time.perf_counter_ns()
        _ = rf.predict_proba(sample_df)
        end = time.perf_counter_ns()
        inference_times.append((end - start) / 1_000_000.0)
        
    # 3. Smoothing Logic Latency
    buffer = deque(maxlen=5)
    smoothing_times = []
    for _ in range(1000):
        start = time.perf_counter_ns()
        buffer.append(0.8) # Mock probability
        smoothed = sum(buffer) / len(buffer)
        state = smoothed >= 0.5
        end = time.perf_counter_ns()
        smoothing_times.append((end - start) / 1_000_000.0)
        
    # 4. GUI Update Interval (Measured from upgraded_gui.py Tkinter setup)
    # The Tkinter loop uses .after(100, update) -> theoretical 100ms
    # Total effective smoothing = 5 * 100ms = 500ms
    gui_interval_ms = 100.0
    buffer_size = 5
    effective_smoothing_window_ms = buffer_size * gui_interval_ms
    
    # Save Results
    results = [
        {"Component": "Feature Construction", "Mean_ms": np.mean(feature_times), "Std_ms": np.std(feature_times), "P95_ms": np.percentile(feature_times, 95), "P99_ms": np.percentile(feature_times, 99)},
        {"Component": "Model Inference (RF)", "Mean_ms": np.mean(inference_times), "Std_ms": np.std(inference_times), "P95_ms": np.percentile(inference_times, 95), "P99_ms": np.percentile(inference_times, 99)},
        {"Component": "Smoothing Logic (Deque)", "Mean_ms": np.mean(smoothing_times), "Std_ms": np.std(smoothing_times), "P95_ms": np.percentile(smoothing_times, 95), "P99_ms": np.percentile(smoothing_times, 99)}
    ]
    
    pd.DataFrame(results).to_csv("results/latency_results.csv", index=False)
    
    with open("reports/hci_timing_analysis.md", "w") as f:
        f.write("# HCI Timing and Smoothing Analysis\n\n")
        f.write("**Date:** July 5, 2026\n\n")
        f.write("## Smoothing Implementation\n")
        f.write(f"- **Buffer Type:** `collections.deque(maxlen={buffer_size})`\n")
        f.write(f"- **Tkinter Update Rate:** `{gui_interval_ms}` ms (configured via `.after()`)\n")
        f.write(f"- **Effective Smoothing Window:** `{effective_smoothing_window_ms}` ms\n\n")
        f.write("## State Transition Rule\n")
        f.write("The raw probability from the Random Forest model is appended to the deque. ")
        f.write("The *smoothed probability* is the arithmetic mean of the buffer. ")
        f.write("The state transitions to ON (Active) if the smoothed probability >= 0.5, else OFF (Inactive).\n\n")
        f.write("## Impact\n")
        f.write("A 500ms effective smoothing window trades immediate raw response for visual stability, preventing the 'Brainwave Bulb' from flickering due to transient physiological noise.")
        
    with open("reports/latency_methodology.md", "w") as f:
        f.write("# Latency Benchmarking Methodology\n\n")
        f.write("To validate the real-time interaction capabilities of the system, component-level latencies were measured using `time.perf_counter_ns()` over 1,000 warm iterations.\n\n")
        f.write("- **Feature Construction:** Time taken to calculate the 4 continuous engineered indices from base features.\n")
        f.write("- **Model Inference:** Time taken for the Random Forest model to calculate `predict_proba` for a single sample.\n")
        f.write("- **Smoothing Logic:** Time taken to append to the deque, calculate the mean, and resolve the binary state.\n\n")
        f.write("Results are saved in `results/latency_results.csv`.\n")

    print("Latency and Timing benchmarks saved.")

if __name__ == "__main__":
    benchmark_latencies()
