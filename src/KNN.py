from __future__ import annotations

import numpy as np


def knn_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, k: int = 5) -> np.ndarray:
    if k <= 0:
        raise ValueError("k 必须大于 0")
    if k > len(X_train):
        k = len(X_train)

    y_pred = []
    for x in X_test:
        dists = np.linalg.norm(X_train - x, axis=1)
        idx = np.argsort(dists)[:k]
        labels = y_train[idx].astype(int)
        counts = np.bincount(labels)
        y_pred.append(int(np.argmax(counts)))
    return np.asarray(y_pred, dtype=int)


def knn_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(y_true == y_pred))
