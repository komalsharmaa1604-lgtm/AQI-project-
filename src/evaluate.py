"""Regression + classification (binned AQI category) metrics.

Accuracy / Precision / Recall are classification metrics, so the continuous AQI
value is converted to the 6 CPCB categories (Good ... Severe) for both the true
and predicted values, and the metrics are computed on those categories."""
import numpy as np
import pandas as pd
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)
from src.config import AQI_BINS, AQI_LABELS


def to_category(values) -> pd.Series:
    return pd.cut(pd.Series(np.asarray(values).ravel()), bins=AQI_BINS, labels=AQI_LABELS)


def regression_metrics(y_true, y_pred) -> dict:
    mse = mean_squared_error(y_true, y_pred)
    return {"MAE": mean_absolute_error(y_true, y_pred), "MSE": mse,
            "RMSE": float(np.sqrt(mse)), "R2": r2_score(y_true, y_pred)}


def classification_metrics(y_true, y_pred) -> dict:
    t, p = to_category(y_true).astype(str), to_category(y_pred).astype(str)
    kw = dict(average="weighted", zero_division=0)
    return {"Accuracy": accuracy_score(t, p),
            "Precision": precision_score(t, p, **kw),
            "Recall": recall_score(t, p, **kw),
            "F1": f1_score(t, p, **kw)}


def confusion(y_true, y_pred) -> pd.DataFrame:
    t, p = to_category(y_true).astype(str), to_category(y_pred).astype(str)
    return pd.DataFrame(confusion_matrix(t, p, labels=AQI_LABELS),
                        index=AQI_LABELS, columns=AQI_LABELS)


def all_metrics(y_true, y_pred) -> dict:
    return {**regression_metrics(y_true, y_pred), **classification_metrics(y_true, y_pred)}
