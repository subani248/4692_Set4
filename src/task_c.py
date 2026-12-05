
# SET 4 - TASK C: ML WORKFLOW ORCHESTRATION

import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

# Component 1: Data Loading
def data_loading():
    print("\nSTEP 1: DATA LOADING")

    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    DATA_PATH = os.path.join(
        BASE_DIR,
        "dataset",
        "set4_air_quality.csv"
    )

    df = pd.read_csv(DATA_PATH)

    print("Dataset Shape:", df.shape)

    return df

# Component 2: Data Preprocessing
def preprocessing(df):
    print("\nSTEP 2: DATA PREPROCESSING")

    X = df.drop("air_quality", axis=1)
    y = df["air_quality"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    numeric_features = X.select_dtypes(
        include="number"
    ).columns

    preprocessor = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numeric_features)
    ])

    print("Preprocessing completed")
    return X_train, X_test, y_train, y_test, preprocessor

# Component 3: Model Training
def model_training(X_train, y_train, preprocessor):
    print("\nSTEP 3: MODEL TRAINING")

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/orchestrated_model.pkl")

    print("Model training completed")
    return model

# Component 4: Model Evaluation
def model_evaluation(model, X_test, y_test):
    print("\nSTEP 4: MODEL EVALUATION")

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(
        y_test, predictions,
        average="macro"
    )

    print("Accuracy:", accuracy)
    print("Macro F1-Score:", f1)

    os.makedirs("results", exist_ok=True)

    with open("results/orchestration_results.txt", "w") as f:
        f.write(f"Accuracy: {accuracy}\n")
        f.write(f"Macro F1-Score: {f1}\n")

    print("Evaluation completed")

# Main Orchestration Pipeline
def run_pipeline():
    print("\nAIR QUALITY MLOPS PIPELINE STARTED")

    df = data_loading()

    X_train, X_test, y_train, y_test, preprocessor = preprocessing(df)

    model = model_training(
        X_train, y_train, preprocessor
    )

    model_evaluation(
        model, X_test, y_test
    )

    print("\nALL PIPELINE COMPONENTS EXECUTED SUCCESSFULLY")

if __name__ == "__main__":
    run_pipeline()

