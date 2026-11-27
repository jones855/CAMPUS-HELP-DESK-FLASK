
from pathlib import Path

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    classification_report
)


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "complaints.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "ticket_classifier.joblib"


# Load dataset
print("\nLoading dataset...")

data = pd.read_csv(DATA_PATH)

data = data.dropna(subset=["complaint", "category"])

data["complaint"] = data["complaint"].astype(str).str.strip()
data["category"] = data["category"].astype(str).str.strip()

data = data[
    (data["complaint"] != "") &
    (data["category"] != "")
]

data = data.drop_duplicates(subset=["complaint"])

X = data["complaint"]
y = data["category"]

print("\nTotal complaints:", len(data))
print("\nCategory distribution:")
print(y.value_counts())


# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# Define classifiers
classifiers = {
    "Naive Bayes": MultinomialNB(alpha=0.5),

    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced"
    ),

    "Linear SVM": LinearSVC(
        C=1.0,
        class_weight="balanced"
    )
}


results = {}
trained_models = {}


# Compare models
for name, classifier in classifiers.items():

    print("\n" + "=" * 40)
    print("TRAINING:", name)
    print("=" * 40)

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                ngram_range=(1, 2),
                sublinear_tf=True,
                strip_accents="unicode"
            )
        ),
        ("classifier", classifier)
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    results[name] = accuracy
    trained_models[name] = model

    print(f"\nAccuracy: {accuracy * 100:.2f}%")

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )


# Display comparison
print("\n" + "=" * 40)
print("MODEL COMPARISON")
print("=" * 40)

for name, accuracy in sorted(
    results.items(),
    key=lambda item: item[1],
    reverse=True
):
    print(f"{name}: {accuracy * 100:.2f}%")


# Select best model
best_name = max(results, key=results.get)

best_model = trained_models[best_name]

print("\nBest model:", best_name)


# Retrain selected model on full dataset
print("\nTraining selected model on full dataset...")

best_model.fit(X, y)


# Save model
MODEL_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(best_model, MODEL_PATH)

print("\nModel saved successfully!")
print("Selected classifier:", best_name)
print("Model location:", MODEL_PATH)
