# ══════════════════════════════════════════════════════════════════════════════
# ml/evaluation.py — Model Evaluation Module
# IS 108 - Business Intelligence Predictive Modeling
#
# Provides functions to evaluate trained models and compare them:
#   - evaluate_model(): Computes accuracy, precision, recall, F1, confusion matrix
#   - compare_models(): Compares metrics across all models, finds the best one
# ══════════════════════════════════════════════════════════════════════════════

# ─── Imports ────────────────────────────────────────────────────────────────
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)


# ─── Evaluate a Single Model ───────────────────────────────────────────────
def evaluate_model(model, X_test, y_test):
    """Evaluate a model and return all metrics.
    
    Computes:
      - Accuracy:  Percentage of correct predictions
      - Precision: Of all positive predictions, how many were correct
      - Recall:    Of all actual positives, how many were found
      - F1-Score:  Harmonic mean of precision and recall
      - Confusion Matrix: 2x2 array [[TN, FP], [FN, TP]]
      - Class Labels: Sorted unique labels in test set
    
    For binary classification, uses 'binary' averaging.
    For multi-class, uses 'weighted' averaging.
    """
    # Get predictions from the model
    y_pred = model.predict(X_test)

    # Handle binary vs multi-class averaging
    average = 'binary' if len(np.unique(y_test)) == 2 else 'weighted'

    # Calculate all evaluation metrics
    metrics = {
        'accuracy': round(float(accuracy_score(y_test, y_pred)), 4),
        'precision': round(float(precision_score(y_test, y_pred, average=average, zero_division=0)), 4),
        'recall': round(float(recall_score(y_test, y_pred, average=average, zero_division=0)), 4),
        'f1_score': round(float(f1_score(y_test, y_pred, average=average, zero_division=0)), 4),
    }

    # Confusion Matrix: [[TN, FP], [FN, TP]] for binary classification
    cm = confusion_matrix(y_test, y_pred)
    metrics['confusion_matrix'] = cm.tolist()
    metrics['class_labels'] = [int(c) for c in sorted(np.unique(y_test))]

    return metrics


# ─── Compare All Models ────────────────────────────────────────────────────
def compare_models(results):
    """Create a comparison summary across all models (KNN, SVM, ANN).
    
    Returns:
      - models: list of model names
      - metrics: dict of metric → {model_name: value}
      - best_model: name of the best performing model
      - best_f1: F1-score of the best model
    
    The best model is determined by the highest F1-score.
    """
    comparison = {
        'models': list(results.keys()),
        'metrics': {}
    }

    # Gather each metric for all models
    for metric in ['accuracy', 'precision', 'recall', 'f1_score']:
        comparison['metrics'][metric] = {
            name: res[metric] for name, res in results.items()
        }

    # Determine the best model by F1-score (harmonic mean of precision & recall)
    best = max(results.items(), key=lambda x: x[1]['f1_score'])
    comparison['best_model'] = best[0]     # e.g., "ANN"
    comparison['best_f1'] = best[1]['f1_score']  # e.g., 0.8975

    return comparison
