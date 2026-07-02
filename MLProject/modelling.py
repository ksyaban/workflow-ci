
import json
import os
import warnings

import joblib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
)
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

# =====================================================
# Konstanta
# =====================================================

DATASET_PATH = "dataset/preprocessed_diabetes_data.csv"
TARGET = "Diabetes"
RANDOM_STATE = 42
ARTIFACT_DIR = "artifacts"

# =====================================================
# MLflow Configuration
# =====================================================

# Untuk MLflow lokal
# mlflow.set_tracking_uri("file:./mlruns")

# Jika menggunakan MLflow Server, gunakan baris berikut
mlflow.set_tracking_uri("http://127.0.0.1:5000")

mlflow.set_experiment("Workflow_Diabetes_Experiment")

mlflow.sklearn.autolog()

# =====================================================
# Utility
# =====================================================

def create_folder():
    os.makedirs(ARTIFACT_DIR, exist_ok=True)


# =====================================================
# Load Dataset
# =====================================================

def load_dataset():
    print("=" * 60)
    print("Loading Dataset")
    print("=" * 60)

    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {DATASET_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)
    print(f"Dataset Shape : {df.shape}")

    return df


# =====================================================
# Split Dataset
# =====================================================

def split_dataset(df):
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    return train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )


# =====================================================
# Build Model
# =====================================================

def build_model():
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )


# =====================================================
# Training
# =====================================================

def train(model, X_train, y_train):
    model.fit(X_train, y_train)

    return model


# =====================================================
# Evaluation
# =====================================================

def evaluate(model, X_test, y_test):
    prediction = model.predict(X_test)
    accuracy = accuracy_score(y_test, prediction)
    precision = precision_score(
        y_test,
        prediction,
        average="weighted"
    )

    recall = recall_score(
        y_test,
        prediction,
        average="weighted"
    )

    f1 = f1_score(
        y_test,
        prediction,
        average="weighted"
    )

    print("\nClassification Report\n")

    print(
        classification_report(
            y_test,
            prediction
        )
    )

    metrics = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    }

    return prediction, metrics

# =====================================================
# Save Metrics
# =====================================================

def save_metrics(metrics):
    filepath = os.path.join(
        ARTIFACT_DIR,
        "metrics.json"
    )

    with open(filepath, "w") as f:
        json.dump(
            metrics,
            f,
            indent=4
        )

    return filepath


# =====================================================
# Save Model
# =====================================================

def save_model(model):
    filepath = os.path.join(
        ARTIFACT_DIR,
        "model.pkl"
    )

    joblib.dump(
        model,
        filepath
    )

    return filepath


# =====================================================
# Save Confusion Matrix
# =====================================================

def save_confusion_matrix(y_test, prediction):
    cm = confusion_matrix(
        y_test,
        prediction
    )

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm
    )

    disp.plot()

    filepath = os.path.join(
        ARTIFACT_DIR,
        "confusion_matrix.png"
    )

    plt.savefig(
        filepath,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    return filepath


# =====================================================
# Main
# =====================================================

def main():
    create_folder()
    df = load_dataset()
    X_train, X_test, y_train, y_test = split_dataset(df)
    with mlflow.start_run():
        model = build_model()
        model = train(
            model,
            X_train,
            y_train
        )

        prediction, metrics = evaluate(
            model,
            X_test,
            y_test
        )

        model_path = save_model(model)
        metric_path = save_metrics(metrics)
        cm_path = save_confusion_matrix(
            y_test,
            prediction
        )

        # Manual Logging Metrics

        for key, value in metrics.items():
            mlflow.log_metric(key, value)

        # Manual Logging Artifacts

        mlflow.log_artifact(model_path)
        mlflow.log_artifact(metric_path)
        mlflow.log_artifact(cm_path)
        print("\n")
        print("=" * 60)
        print("Training Finished")
        print("=" * 60)

        for k, v in metrics.items():
            print(f"{k:<12}: {v:.4f}")

        print("=" * 60)


if __name__ == "__main__":

    main()