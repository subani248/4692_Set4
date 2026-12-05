
# SET 4 - TASK D: CI/CD TESTING
import os
import sys

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
)

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
)
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

from src.task_c import (
    data_loading,
    preprocessing,
    model_training
)

# Test 1: Data Loading
def test_data_loading():
    df = data_loading()

    assert not df.empty
    assert "air_quality" in df.columns
    assert df.isnull().sum().sum() == 0

# Test 2: Data Preprocessing
def test_preprocessing():
    df = data_loading()

    X_train, X_test, y_train, y_test, preprocessor = preprocessing(df)

    assert len(X_train) > 0
    assert len(X_test) > 0
    assert len(X_train) + len(X_test) == len(df)

# Test 3: Model Training
def test_model_training():
    df = data_loading()

    X_train, X_test, y_train, y_test, preprocessor = preprocessing(df)

    model = model_training(X_train, y_train, preprocessor)

    assert model is not None
    assert os.path.exists("models/orchestrated_model.pkl")

# Test 4: Model Performance
def test_model_performance():
    df = data_loading()

    X = df.drop("air_quality", axis=1)
    y = df["air_quality"]

    X_train, X_test, y_train, y_test, preprocessor = preprocessing(df)

    model = model_training(X_train, y_train, preprocessor)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, average="macro")

    print("Accuracy:", accuracy)
    print("Macro F1:", f1)

    assert accuracy >= 0.50
    assert f1 >= 0.40
