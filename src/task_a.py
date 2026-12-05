
# SET 4 - AIR QUALITY CLASSIFICATION
# Task (a): EDA, Preprocessing and Model Training

import os
import json
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# 1. Create output directories
os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

# 2. Load dataset
df = pd.read_csv("dataset/set4_air_quality.csv")

print("\n========== DATASET INFORMATION ==========")
print("Dataset Shape:", df.shape)
print("\nData Types:\n", df.dtypes)
print("\nSummary Statistics:\n", df.describe())
print("\nMissing Values:\n", df.isnull().sum())
print("\nDuplicate Records:", df.duplicated().sum())

# Remove duplicate records if present
df = df.drop_duplicates()

# 3. Exploratory Data Analysis
print("\n========== TARGET DISTRIBUTION ==========")
print(df["air_quality"].value_counts())

plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="air_quality")
plt.title("Air Quality Category Distribution")
plt.xlabel("Air Quality")
plt.ylabel("Number of Records")
plt.savefig("results/air_quality_distribution.png")
plt.show()

# Relationship between PM2.5 and air quality
plt.figure(figsize=(7, 5))
sns.boxplot(data=df, x="air_quality", y="pm25")
plt.title("PM2.5 Levels vs Air Quality")
plt.savefig("results/pm25_relationship.png")
plt.show()

# 4. Separate features and target
X = df.drop("air_quality", axis=1)
y = df["air_quality"]

# 5. Preprocessing
numeric_features = X.select_dtypes(include=np.number).columns

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features)
])

# 6. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# 7. Define two classification models
models = {
    "Logistic_Regression": LogisticRegression(max_iter=1000),
    "Random_Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

results = {}
best_score = -1
best_model = None
best_name = None

# 8. Train and evaluate models
for name, classifier in models.items():

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, average="macro", zero_division=0
    )
    recall = recall_score(
        y_test, predictions, average="macro", zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, average="macro", zero_division=0
    )

    results[name] = {
        "accuracy": float(accuracy),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1)
    }

    print(f"\n========== {name} ==========")
    print("Accuracy:", accuracy)
    print("Macro Precision:", precision)
    print("Macro Recall:", recall)
    print("Macro F1-Score:", f1)
    print("\nClassification Report:\n",
          classification_report(y_test, predictions))

    # Confusion matrix
    cm = confusion_matrix(
        y_test, predictions,
        labels=["good", "moderate", "poor"]
    )

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["good", "moderate", "poor"],
        yticklabels=["good", "moderate", "poor"]
    )
    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig(f"results/{name}_confusion_matrix.png")
    plt.show()

    # Save individual model
    joblib.dump(pipeline, f"models/{name}.pkl")

    if f1 > best_score:
        best_score = f1
        best_model = pipeline
        best_name = name

# 9. Save evaluation results
with open("results/evaluation_results.json", "w") as file:
    json.dump(results, file, indent=4)

# 10. Save best model
joblib.dump(best_model, "models/best_model.pkl")

print("\n========== FINAL MODEL ==========")
print("Best Model:", best_name)
print("Best Macro F1-Score:", best_score)
print("\nTask (a) completed successfully!")
