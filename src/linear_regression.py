from __future__ import annotations

from typing import Dict

import numpy as np


def train_linear_regression(
    X: np.ndarray,
    y: np.ndarray,
    method: str = "normal",
    lr: float = 0.01,
    epochs: int = 500,
    batch_size: int = 32,
) -> Dict[str, np.ndarray]:
    n_samples, n_features = X.shape
    y = y.astype(np.float64)

    if method == "normal":
        Xb = np.hstack([np.ones((n_samples, 1)), X])
        theta = np.linalg.pinv(Xb.T @ Xb) @ (Xb.T @ y)
        b = float(theta[0])
        w = theta[1:]
        return {"w": w, "b": np.array([b]), "loss_history": np.array([], dtype=np.float64), "method": np.array([0])}

    if method != "gd":
        raise ValueError("method 仅支持 normal 或 gd")

    w = np.zeros(n_features, dtype=np.float64)
    b = 0.0
    losses = []

    batch_size = max(1, min(batch_size, n_samples))

    for _ in range(epochs):
        perm = np.random.permutation(n_samples)
        Xp, yp = X[perm], y[perm]

        for i in range(0, n_samples, batch_size):
            xb = Xp[i : i + batch_size]
            yb = yp[i : i + batch_size]

            preds = xb @ w + b
            err = preds - yb
            grad_w = (2.0 / len(xb)) * (xb.T @ err)
            grad_b = float((2.0 / len(xb)) * np.sum(err))

            w -= lr * grad_w
            b -= lr * grad_b

        all_err = (X @ w + b) - y
        losses.append(float(np.mean(all_err * all_err)))

    return {"w": w, "b": np.array([b]), "loss_history": np.asarray(losses), "method": np.array([1])}


def linear_predict(model: Dict[str, np.ndarray], X: np.ndarray) -> np.ndarray:
    w = model["w"]
    b = float(model["b"][0])
    return X @ w + b
