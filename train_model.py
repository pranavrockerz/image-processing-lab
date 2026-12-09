"""
Convenience entry point to train and evaluate the classical image-processing model.

Usage:
    python train_model.py
"""

from ml.train import train_and_evaluate


if __name__ == "__main__":
    summary = train_and_evaluate()
    print(f"Dataset: {summary['dataset_name']} ({summary['train_samples']} train / {summary['test_samples']} test)")
    print(f"Model: {summary['model_name']}")
    print(f"Features: {summary['feature_dim']} dimensions")
    print(f"Test Accuracy: {summary['test_accuracy'] * 100:.2f}% | Macro F1: {summary['macro_f1'] * 100:.2f}%")
    print(
        f"Completed in {summary['total_seconds']}s "
        f"(features: {summary['feature_extraction_seconds']}s, fit: {summary['training_seconds']}s)"
    )
