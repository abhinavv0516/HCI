import pytest
import pandas as pd
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.preprocessing.validated_pipeline import load_and_validate_data, TARGET_COLUMNS

@pytest.fixture
def data_path():
    return os.path.join(os.path.dirname(__file__), "..", "data", "processed", "features_epoched.csv")

def test_dataset_shape(data_path):
    X, y = load_and_validate_data(data_path)
    assert X.shape[0] == 2132, f"Expected 2132 rows, got {X.shape[0]}"
    assert X.shape[1] == 13, f"Expected exactly 13 continuous features, got {X.shape[1]}"

def test_no_target_leakage(data_path):
    X, y = load_and_validate_data(data_path)
    for col in TARGET_COLUMNS:
        assert col not in X.columns, f"TARGET LEAKAGE DETECTED: {col} is in the training matrix!"

def test_no_duplicate_features(data_path):
    X, y = load_and_validate_data(data_path)
    assert not ("gamma" in X.columns and "gamma_power" in X.columns), "Duplicate feature 'gamma_power' exists alongside 'gamma'."

def test_missing_values(data_path):
    X, y = load_and_validate_data(data_path)
    assert X.isna().sum().sum() == 0, "Missing values found in feature matrix."
    assert y.isna().sum() == 0, "Missing values found in target vector."
