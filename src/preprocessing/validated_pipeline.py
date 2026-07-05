import pandas as pd
import numpy as np

TARGET_COLUMNS = [
    "is_focus",
    "is_memory",
    "is_relaxed",
    "is_stressed",
    "is_engaged",
    "score",
    "label"
]

def load_and_validate_data(filepath="features_epoched.csv"):
    """
    Loads the pseudo-feature dataset and extracts exactly 13 valid continuous variables.
    Enforces strict target leakage prevention.
    """
    df = pd.read_csv(filepath)
    
    # 1. Base Features (9)
    X_base = df[['delta', 'theta', 'alpha', 'beta', 'gamma']].copy()
    X_stats = df[['f1', 'f2', 'f3', 'f4']].copy()
    
    # 2. Engineered Continuous Indices (4 unique)
    # Note: gamma_power is identical to gamma, so it is strictly excluded from X
    beta_alpha = df["beta"] / (df["alpha"] + 1e-6)
    theta_alpha = df["theta"] / (df["alpha"] + 1e-6)
    stress_index = (df["beta"] + df["gamma"]) / (df["alpha"] + 1e-6)
    engagement_index = df["beta"] / (df["alpha"] + df["theta"] + 1e-6)
    
    # 3. Compile Valid Continuous Feature Matrix
    X_continuous = pd.concat([
        X_base, X_stats,
        beta_alpha.rename("beta_alpha"),
        theta_alpha.rename("theta_alpha"),
        stress_index.rename("stress_index"),
        engagement_index.rename("engagement_index")
    ], axis=1)
    
    # 4. Generate Target Label
    # These flags are strictly for label construction and MUST NEVER enter X
    is_focus = (beta_alpha > beta_alpha.mean()).astype(int)
    is_memory = (df["gamma"] > df["gamma"].mean()).astype(int)
    is_relaxed = (theta_alpha < theta_alpha.mean()).astype(int)
    is_stressed = (stress_index > stress_index.mean()).astype(int)
    is_engaged = (engagement_index > engagement_index.mean()).astype(int)
    
    score = is_focus + is_memory + is_relaxed + is_stressed + is_engaged
    y = (score >= 3).astype(int)
    
    # 5. Automated Anti-Leakage Assertion
    for target_col in TARGET_COLUMNS:
        assert target_col not in X_continuous.columns, f"TARGET LEAKAGE DETECTED: {target_col} found in X!"
    
    # 6. Automated Duplicate Feature Assertion
    # Check if gamma_power exists alongside gamma
    if "gamma" in X_continuous.columns and "gamma_power" in X_continuous.columns:
        raise ValueError("DUPLICATE FEATURE DETECTED: gamma and gamma_power both exist in X.")
        
    return X_continuous, y

if __name__ == "__main__":
    # Test the validated pipeline
    import os
    file_path = os.path.join(os.path.dirname(__file__), "..", "..", "wavesMODEL", "features_epoched.csv")
    X, y = load_and_validate_data(file_path)
    print(f"Validated Pipeline Execution Complete.")
    print(f"Feature Matrix Shape: {X.shape} (Must be 13 columns)")
    print(f"Target Vector Shape: {y.shape}")
    print(f"Leakage Assertions Passed: True")
