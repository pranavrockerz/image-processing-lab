"""
Model Training & Evaluation Script for Fashion-MNIST using Image Processing Features.

Trains a classical scikit-learn classifier (StandardScaler + RBF SVM / HistGradientBoosting)
from scratch—no deep learning and no pretrained models—on features extracted via
the project's Point, Linear, and Neighbourhood operators.
"""

import json
from pathlib import Path
import time

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ml.dataset import CLASS_NAMES, DATASET_PATH, load_fashion_mnist
from ml.features import FEATURE_GROUPS, extract_features_batch, extract_operator_features

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "fashion_classifier.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"


def train_and_evaluate(
    dataset_path: Path = DATASET_PATH,
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
) -> dict:
    """
    Load Fashion-MNIST, extract image-processing features, train a classical
    RBF-kernel SVM pipeline, evaluate on the test split, and save artifacts.
    """
    t0 = time.perf_counter()
    x_train, y_train, x_test, y_test = load_fashion_mnist(dataset_path)

    feat_start = time.perf_counter()
    x_train_feat = extract_features_batch(x_train)
    x_test_feat = extract_features_batch(x_test)
    feat_seconds = time.perf_counter() - feat_start

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                SVC(
                    kernel="rbf",
                    C=3.0,
                    gamma="scale",
                    probability=True,
                    random_state=42,
                ),
            ),
        ]
    )

    fit_start = time.perf_counter()
    pipeline.fit(x_train_feat, y_train)
    fit_seconds = time.perf_counter() - fit_start

    y_pred = pipeline.predict(x_test_feat)
    accuracy = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    cm = confusion_matrix(y_test, y_pred).tolist()
    report = classification_report(
        y_test,
        y_pred,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    per_class = [
        {
            "Class": name,
            "Precision": round(float(report[name]["precision"]), 4),
            "Recall": round(float(report[name]["recall"]), 4),
            "F1-Score": round(float(report[name]["f1-score"]), 4),
            "Support": int(report[name]["support"]),
        }
        for name in CLASS_NAMES
    ]

    metrics = {
        "dataset_name": "Fashion-MNIST (Zalando / Kaggle)",
        "model_name": "StandardScaler + RBF SVM (scikit-learn, trained from scratch)",
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "num_classes": len(CLASS_NAMES),
        "class_names": CLASS_NAMES,
        "feature_dim": int(x_train_feat.shape[1]),
        "feature_groups": [
            {"name": name, "operators": ops, "dims": dims}
            for name, ops, dims in FEATURE_GROUPS
        ],
        "test_accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "feature_extraction_seconds": round(feat_seconds, 2),
        "training_seconds": round(fit_seconds, 2),
        "total_seconds": round(time.perf_counter() - t0, 2),
        "confusion_matrix": cm,
        "per_class_metrics": per_class,
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": pipeline,
            "class_names": CLASS_NAMES,
            "feature_dim": int(x_train_feat.shape[1]),
        },
        model_path,
        compress=3,
    )
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def load_trained_bundle(model_path: Path = MODEL_PATH) -> dict:
    """Load the saved scikit-learn pipeline bundle from disk."""
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found at {model_path}. Run train_model.py first.")
    return joblib.load(model_path)


def load_metrics(metrics_path: Path = METRICS_PATH) -> dict:
    """Load saved evaluation metrics JSON from disk."""
    if not metrics_path.exists():
        raise FileNotFoundError(f"Metrics file not found at {metrics_path}. Run train_model.py first.")
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def predict_image(image: np.ndarray, bundle: dict) -> tuple[str, list[tuple[str, float]]]:
    """
    Predict the class and per-class probabilities for any input image.

    Returns:
        (predicted_label, sorted list of (class_name, probability))
    """
    features = extract_operator_features(image).reshape(1, -1)
    pipeline = bundle["pipeline"]
    class_names: list[str] = bundle["class_names"]

    probs = pipeline.predict_proba(features)[0]
    ranked = sorted(
        [(name, float(prob)) for name, prob in zip(class_names, probs)],
        key=lambda item: item[1],
        reverse=True,
    )
    return ranked[0][0], ranked


if __name__ == "__main__":
    summary = train_and_evaluate()
    print(f"Dataset: {summary['dataset_name']} ({summary['train_samples']} train / {summary['test_samples']} test)")
    print(f"Model: {summary['model_name']}")
    print(f"Features: {summary['feature_dim']} dimensions")
    print(f"Test Accuracy: {summary['test_accuracy'] * 100:.2f}% | Macro F1: {summary['macro_f1'] * 100:.2f}%")
    print(f"Time: feature extraction {summary['feature_extraction_seconds']}s + training {summary['training_seconds']}s")
