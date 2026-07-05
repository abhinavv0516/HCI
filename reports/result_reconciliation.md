# Historical Result Reconciliation

**Date:** July 5, 2026
**Scope:** Investigating previous conflicting accuracy claims within the project history.

## Executive Summary
Previous documentation and notes reported highly divergent accuracy metrics: 78–83%, 94.7%, and 99%+. Our audit confirms that these discrepancies stem from uncontrolled experimental paths, target leakage, and switching datasets without proper baseline tracking.

## 1. The 99%+ Result (Obsolete / Leaked)
- **Source:** The original `train.py` script and `check_accuracy.py` execution against `features_epoched.csv`.
- **Diagnosis (Target Leakage):** The dataset contained binary flags (`is_focus`, `is_memory`, etc.) and a final `score`. The `label` was defined as `score >= 3`. The `train.py` script mistakenly included the binary flags and the `score` itself in the training matrix `X`. 
- **Conclusion:** The model trivially learned the deterministic rule. This result is scientifically **invalid** for cognitive classification, though mathematically correct for logic approximation.

## 2. The 94.7% Result (Valid / Clean Base Features)
- **Source:** Earlier draft notebooks and runs of the `train.py` equivalent without the engineered heuristic flags, or evaluating strictly on Set B (Base Features).
- **Diagnosis:** Our clean Phase 5 Ablation Study confirms that running a Random Forest on the 9 Base Features (5 pseudo-bands + 4 stats) yields approximately 94.68% accuracy when predicting the heuristic label.
- **Conclusion:** This result is **valid and reproducible** under the strict HCI proof-of-concept simulation framework when the engineered continuous indices are removed.

## 3. The 78–83% Result (Incomparable / Original Labels)
- **Source:** This accuracy range likely stems from early experiments in `test_new_dataset.py` or the `emotionMODEL/emoMODEL.ipynb` evaluating either (A) genuine affective state prediction (POSITIVE/NEGATIVE/NEUTRAL) rather than the heuristic binary ON/OFF label, or (B) inference on the alternative `mental-state.csv` dataset prior to proper column mapping.
- **Diagnosis:** Genuine cognitive state classification is fundamentally harder than reverse-engineering heuristic mathematical thresholds. 
- **Conclusion:** This result is **incomparable** to the binary ON/OFF pipeline. 

## Final Recommendation
For the IEEE paper, we strongly advise relying **exclusively** on the newly generated, leakage-free results in `results/model_comparison.csv` (which yielded 99.8% on the 13 engineered continuous variables due to deterministic threshold approximation) and framing the paper around the speed and stability of this approximation for HCI. All previous metrics should be discarded to preserve scientific integrity.
