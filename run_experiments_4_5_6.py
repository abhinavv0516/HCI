import pandas as pd
import numpy as np
import time
import os
import sys

# Ensure src module can be found
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score
)

from src.preprocessing.validated_pipeline import load_and_validate_data

def evaluate_model_cv(model, X, y):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        'acc': 'accuracy',
        'bal_acc': 'balanced_accuracy',
        'prec': 'precision',
        'rec': 'recall',
        'f1': 'f1',
        'f1_macro': 'f1_macro',
        'f1_weighted': 'f1_weighted',
        'roc_auc': 'roc_auc'
    }
    
    # Train time via cross_validate
    cv_results = cross_validate(model, X, y, cv=cv, scoring=scoring, return_train_score=False, n_jobs=-1)
    
    # Inference Latency (Single samples, 1000 iterations for stable stats)
    # Fit once on full set to benchmark inference
    model.fit(X, y)
    sample_df = X.iloc[[0]]
    
    # Warmup
    for _ in range(10): model.predict(sample_df)
    
    latencies_ns = []
    for _ in range(1000):
        start = time.perf_counter_ns()
        model.predict(sample_df)
        end = time.perf_counter_ns()
        latencies_ns.append(end - start)
        
    latencies_ms = np.array(latencies_ns) / 1_000_000.0
    
    return {
        'Accuracy_mean': np.mean(cv_results['test_acc']),
        'Balanced_Acc_mean': np.mean(cv_results['test_bal_acc']),
        'Precision_mean': np.mean(cv_results['test_prec']),
        'Recall_mean': np.mean(cv_results['test_rec']),
        'F1_mean': np.mean(cv_results['test_f1']),
        'Macro_F1_mean': np.mean(cv_results['test_f1_macro']),
        'Weighted_F1_mean': np.mean(cv_results['test_f1_weighted']),
        'ROC_AUC_mean': np.mean(cv_results['test_roc_auc']),
        'CV_Acc_std': np.std(cv_results['test_acc']),
        'Train_Time_sec_mean': np.mean(cv_results['fit_time']),
        'Inference_Latency_ms_mean': np.mean(latencies_ms),
        'Inference_Latency_ms_std': np.std(latencies_ms)
    }

def run_experiments():
    print("Loading data via validated pipeline...")
    file_path = os.path.join("wavesMODEL", "features_epoched.csv")
    X, y = load_and_validate_data(file_path)
    
    # Define Feature Sets
    features_A = ['delta', 'theta', 'alpha', 'beta', 'gamma']
    features_B = features_A + ['f1', 'f2', 'f3', 'f4']
    features_C = features_B + ['beta_alpha', 'theta_alpha', 'stress_index', 'engagement_index']
    
    X_A = X[features_A]
    X_B = X[features_B]
    X_C = X[features_C]
    
    print("\n--- PHASE 5: ABLATION STUDY ---")
    ablation_results = []
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    
    for set_name, X_set in [("A: Spectral Bands", X_A), ("B: Base Features", X_B), ("C: Engineered Continuous", X_C)]:
        print(f"Evaluating {set_name}...")
        res = evaluate_model_cv(rf, X_set, y)
        res['Feature_Set'] = set_name
        ablation_results.append(res)
        
    df_ablation = pd.DataFrame(ablation_results)
    # Move Feature_Set to front
    cols = ['Feature_Set'] + [c for c in df_ablation.columns if c != 'Feature_Set']
    df_ablation = df_ablation[cols]
    df_ablation.to_csv("results/ablation_results.csv", index=False)
    print("Saved ablation_results.csv")
    
    print("\n--- PHASE 6: MODEL COMPARISON ---")
    models = {
        "Logistic Regression": Pipeline([('scaler', StandardScaler()), ('clf', LogisticRegression(max_iter=1000, random_state=42))]),
        "k-Nearest Neighbors": Pipeline([('scaler', StandardScaler()), ('clf', KNeighborsClassifier(n_neighbors=5))]),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "SVM (RBF)": Pipeline([('scaler', StandardScaler()), ('clf', SVC(probability=True, random_state=42))]),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
    }
    
    comp_results = []
    for name, model in models.items():
        print(f"Evaluating {name}...")
        res = evaluate_model_cv(model, X_C, y)
        res['Model'] = name
        comp_results.append(res)
        
    df_comp = pd.DataFrame(comp_results)
    cols = ['Model'] + [c for c in df_comp.columns if c != 'Model']
    df_comp = df_comp[cols]
    df_comp.to_csv("results/model_comparison.csv", index=False)
    print("Saved model_comparison.csv")
    print("\nExperiments Complete.")

if __name__ == "__main__":
    run_experiments()
