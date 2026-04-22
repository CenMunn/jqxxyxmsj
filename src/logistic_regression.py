from __future__ import annotations

from typing import Dict

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -40, 40)
    return 1.0 / (1.0 + np.exp(-z))


def train_logistic_regression(
    X: np.ndarray,
    y: np.ndarray,
    lr: float = 0.1,
    epochs: int = 300,
    batch_size: int = 32,
    l2: float = 0.0,
) -> Dict[str, np.ndarray]:
    n_samples, n_features = X.shape
    w = np.zeros(n_features, dtype=np.float64)
    b = 0.0
    y = y.astype(np.float64)

    batch_size = max(1, min(batch_size, n_samples))
    losses = []

    for _ in range(epochs):
        perm = np.random.permutation(n_samples)
        Xp, yp = X[perm], y[perm]

        for i in range(0, n_samples, batch_size):
            xb = Xp[i : i + batch_size]
            yb = yp[i : i + batch_size]

            logits = xb @ w + b
            probs = _sigmoid(logits)

            grad_w = (xb.T @ (probs - yb)) / len(xb) + l2 * w
            grad_b = float(np.mean(probs - yb))

            w -= lr * grad_w
            b -= lr * grad_b

        logits_all = X @ w + b
        probs_all = _sigmoid(logits_all)
        eps = 1e-8
        loss = -np.mean(y * np.log(probs_all + eps) + (1 - y) * np.log(1 - probs_all + eps))
        loss += 0.5 * l2 * np.sum(w * w)
        losses.append(float(loss))

    return {"w": w, "b": np.array([b]), "loss_history": np.asarray(losses)}


def logistic_predict_proba(model: Dict[str, np.ndarray], X: np.ndarray) -> np.ndarray:
    w = model["w"]
    b = float(model["b"][0])
    return _sigmoid(X @ w + b)


def logistic_predict(model: Dict[str, np.ndarray], X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    return (logistic_predict_proba(model, X) >= threshold).astype(int)
