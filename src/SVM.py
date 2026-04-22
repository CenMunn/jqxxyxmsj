from __future__ import annotations

import numpy as np
from sklearn.svm import SVC


def train_svm(X: np.ndarray, y: np.ndarray, c: float = 1.0, kernel: str = "rbf", gamma: str = "scale") -> SVC:
    model = SVC(C=c, kernel=kernel, gamma=gamma)
    model.fit(X, y)
    return model


def svm_predict(model: SVC, X: np.ndarray) -> np.ndarray:
    return model.predict(X)
