
# SET 4 - TASK B: MLFLOW EXPERIMENT TRACKING

import os
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score,
    recall_score, f1_score
)

# 1. Load dataset
df = pd.read_csv("dataset/set4_air_quality.csv")
df = df.drop_duplicates()

X = df.drop("air_quality", axis=1)
y = df["air_quality"]

# 2. Preprocessing
preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), X.columns)
])

# 3. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2,
    random_state=42, stratify=y
)

# 4. Configure MLflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Air_Quality_Classification")

models = {
    "Logistic_Regression": LogisticRegression(max_iter=1000),
    "Random_Forest": RandomForestClassifier(
        n_estimators=100, random_state=42
    )
}

best_f1 = -1
best_model_name = None

# 5. Train and track experiments
for name, classifier in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    with mlflow.start_run(run_name=name):

        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(
            y_test, predictions, average="macro"
        )
        recall = recall_score(
            y_test, predictions, average="macro"
        )
        f1 = f1_score(
            y_test, predictions, average="macro"
        )

        # Log parameters
        mlflow.log_param("model_name", name)
        mlflow.log_param("test_size", 0.2)
        mlflow.log_param("random_state", 42)

        if name == "Random_Forest":
            mlflow.log_param("n_estimators", 100)

        if name == "Logistic_Regression":
            mlflow.log_param("max_iter", 1000)

        # Log evaluation metrics
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("macro_precision", precision)
        mlflow.log_metric("macro_recall", recall)
        mlflow.log_metric("macro_f1", f1)

        # Log trained model artifact
        mlflow.sklearn.log_model(
            pipeline,
            name="model",
            serialization_format="cloudpickle"
        )

        print("\nModel:", name)
        print("Accuracy:", accuracy)
        print("Macro Precision:", precision)
        print("Macro Recall:", recall)
        print("Macro F1:", f1)

        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name

# 6. Display best model
print("\n========== MODEL COMPARISON ==========")
print("Best Model:", best_model_name)
print("Best Macro F1:", best_f1)

# 7. Save best model name
os.makedirs("results", exist_ok=True)

with open("results/best_model.txt", "w") as f:
    f.write(best_model_name)

print("\nMLflow experiment tracking completed!")
