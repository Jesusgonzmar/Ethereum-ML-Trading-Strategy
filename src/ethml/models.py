"""Classifiers: random forest and a small multilayer perceptron."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.neural_network import MLPClassifier


def make_rf(seed: int) -> RandomForestClassifier:
    """Random forest with scikit-learn's default hyper-parameters."""
    return RandomForestClassifier(random_state=seed)


def make_mlp(seed: int) -> MLPClassifier:
    """MLP with two hidden layers (64, 32), Adam, at most 1000 iterations."""
    return MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1000, solver="adam", random_state=seed)


def evaluate(model, X_test, y_test) -> dict:
    pred = model.predict(X_test)
    return {
        "pred": pred,
        "confusion": confusion_matrix(y_test, pred, labels=[-1, 1]),
        "accuracy": float(accuracy_score(y_test, pred)),
        "auc": float(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])),
    }


def majority_accuracy(y_test) -> float:
    """Accuracy of always predicting the most frequent class of the test sample."""
    y = np.asarray(y_test)
    return float(max((y == 1).mean(), (y == -1).mean()))
