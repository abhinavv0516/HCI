# Latency Benchmarking Methodology

To validate the real-time interaction capabilities of the system, component-level latencies were measured using `time.perf_counter_ns()` over 1,000 warm iterations.

- **Feature Construction:** Time taken to calculate the 4 continuous engineered indices from base features.
- **Model Inference:** Time taken for the Random Forest model to calculate `predict_proba` for a single sample.
- **Smoothing Logic:** Time taken to append to the deque, calculate the mean, and resolve the binary state.

Results are saved in `results/latency_results.csv`.
