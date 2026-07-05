import pandas as pd
import os
import sys
import joblib
from sklearn.ensemble import RandomForestClassifier

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from src.preprocessing.validated_pipeline import load_and_validate_data

def train_final_model():
    print("Loading validated data...")
    file_path = os.path.join("data", "processed", "features_epoched.csv")
    X, y = load_and_validate_data(file_path)
    
    print(f"Training Final Random Forest Model on {X.shape[1]} clean continuous features...")
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X, y)
    
    model_path = os.path.join("models", "clean_model.pkl")
    joblib.dump(rf, model_path)
    print(f"Model saved securely to {model_path}")

if __name__ == "__main__":
    train_final_model()
