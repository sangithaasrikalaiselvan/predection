# src/evaluate_models.py

import pandas as pd
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    auc,
    confusion_matrix
)
import numpy as np

def get_regression_metrics(y_true, y_pred):
    """Calculate regression metrics."""
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return {'RMSE': rmse, 'MAE': mae, 'R2': r2}

def get_classification_metrics(y_true, y_pred, y_prob=None):
    """Calculate classification metrics."""
    metrics = {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, average='weighted'),
        'Recall': recall_score(y_true, y_pred, average='weighted'),
        'F1-Score': f1_score(y_true, y_pred, average='weighted')
    }
    if y_prob is not None:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        metrics['ROC-AUC'] = auc(fpr, tpr)
    return metrics

def compare_models(results):
    """Prints a comparison table of model metrics."""
    metrics_df = pd.DataFrame(results).T
    print("Model Comparison:")
    print(metrics_df)
    return metrics_df
