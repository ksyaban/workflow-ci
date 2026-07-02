"""
modelling.py

Training Random Forest menggunakan MLflow Tracking
Dataset : preprocessed_diabetes_data.csv

Menjalankan:
python modelling.py

atau

python modelling.py \
    --data_path dataset/preprocessed_diabetes_data.csv

atau

mlflow run .
"""

import argparse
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
# Argument Parser
# =====================================================

parser = argparse.ArgumentParser()
parser.add_argument(
    "--data_path",
    type=str,
    default="dataset/preprocessed_diabetes_data.csv",
    help="Path dataset hasil preprocessing",
)

args = parser.parse_args()

# =====================================================
# Konstanta
# =====================================================

TARGET = "Diabetes"
RANDOM_STATE = 42
ARTIFACT_DIR = "artifacts"

# =====================================================
# MLflow Configuration
# =====================================================

mlflow.set_tracking_uri("file:./mlruns")
mlflow.set_experiment("Diabetes_Experiment")
mlflow.sklearn.autolog()

# =====================================================
# Utility
# =====================================================

def create_folder():
    os.makedirs(ARTIFACT_DIR, exist_ok=True)

# =====================================================
# Load Dataset
# =====================================================

def load_dataset(path):
    print("=" * 50)
    print("Loading Dataset")
    print("=" * 50)

    df = pd.read_csv(path)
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
        random_state=RANDOM_STATE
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
    accuracy = accuracy_score(
        y_test,
        prediction,
    )

    precision = precision_score(
        y_test,
        prediction,
        average="weighted",
    )

    recall = recall_score(
        y_test,
        prediction,
        average="weighted",
    )

    f1 = f1_score(
        y_test,
        prediction,
        average="weighted",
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
        "f1_score": f1,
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
            indent=4,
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

    joblib.dump(model, filepath)

    return filepath

# =====================================================
# Save Confusion Matrix
# =====================================================

def save_confusion_matrix(
    y_test,
    prediction,
):
    cm = confusion_matrix(
        y_test,
        prediction,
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
        bbox_inches="tight",
    )

    plt.close()

    return filepath


# =====================================================
# Main
# =====================================================

def main():
    create_folder()
    df = load_dataset(args.data_path)
    X_train, X_test, y_train, y_test = split_dataset(df)

    with mlflow.start_run():
        model = build_model()
        train(
            model,
            X_train,
            y_train,
        )

        prediction, metrics = evaluate(
            model,
            X_test,
            y_test,
        )

        model_path = save_model(model)
        metric_path = save_metrics(metrics)
        cm_path = save_confusion_matrix(
            y_test,
            prediction,
        )

        # Manual Logging
        mlflow.log_metric(
            "accuracy",
            metrics["accuracy"],
        )

        mlflow.log_metric(
            "precision",
            metrics["precision"],
        )

        mlflow.log_metric(
            "recall",
            metrics["recall"],
        )

        mlflow.log_metric(
            "f1_score",
            metrics["f1_score"],
        )

        mlflow.log_artifact(model_path)
        mlflow.log_artifact(metric_path)
        mlflow.log_artifact(cm_path)
        print("\n")
        print("=" * 50)
        print("Training Finished")
        print("=" * 50)
        for k, v in metrics.items():
            print(f"{k:<12}: {v:.4f}")
        print("=" * 50)


if __name__ == "__main__":
    main()