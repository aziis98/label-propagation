"""Classical local averaging classifiers for comparison with Harmonic Label Propagation.

Implements:
- NadarayaWatsonClassifier: RBF kernel local average using the exact ZGL (2003)
  Gaussian weight w(x, x_i) = exp(-||x - x_i||^2 / sigma^2) over labeled points L,
  supporting both standard thresholding ('thresh') and Class Mass Normalization ('cmn').
- KNNLocalAverageClassifier: k-Nearest Neighbors local average over labeled points L
  with 'uniform' or 'distance' weights (automatically clamped to min(k, |L|)).
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.neighbors import KNeighborsClassifier

from src.harmonic_solver import HarmonicSolver


def _split_labeled_unlabeled(y_labeled: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y_arr = np.asarray(y_labeled)
    if np.issubdtype(y_arr.dtype, np.floating):
        is_unlabeled = np.isnan(y_arr) | (y_arr == -1)
    else:
        is_unlabeled = y_arr == -1
    L_idx = np.flatnonzero(~is_unlabeled)
    U_idx = np.flatnonzero(is_unlabeled)
    if len(L_idx) == 0:
        raise ValueError("y_labeled must contain at least one labeled point.")
    return L_idx, U_idx


class NadarayaWatsonClassifier:
    """Nadaraya-Watson kernel estimator (Parzen-Rosenblatt / ZGL Sec. 7 RBF baseline).

    For each unlabeled point x in U:
        F_U(x, c) = sum_{i in L, y_i = c} K_sigma(x, x_i) / sum_{i in L} K_sigma(x, x_i)
    with K_sigma(x, x_i) = exp(-||x - x_i||^2 / sigma^2) matching ZGL (2003) Eq. 1.
    Uses log-sum-exp stabilization to prevent numerical 0/0 underflow at small sigma.
    """

    def __init__(self, sigma: float = 1.0) -> None:
        if sigma <= 0:
            raise ValueError(f"sigma must be strictly positive, got {sigma}.")
        self.sigma = float(sigma)
        self.classes_: np.ndarray | None = None
        self.F_U_: np.ndarray | None = None

    def predict_proba_from_split(
        self,
        X_L: np.ndarray,
        y_L: np.ndarray,
        X_U: np.ndarray,
        classes: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute Nadaraya-Watson class probabilities F_U of shape (len(X_U), C)."""
        cls = np.unique(y_L) if classes is None else np.asarray(classes)
        self.classes_ = cls
        n_classes = len(cls)
        if len(X_U) == 0:
            self.F_U_ = np.empty((0, n_classes), dtype=np.float64)
            return self.F_U_

        F_L = np.zeros((len(y_L), n_classes), dtype=np.float64)
        for c_idx, c_val in enumerate(cls):
            F_L[y_L == c_val, c_idx] = 1.0

        # Log-domain stabilization: subtract per-row minimum squared distance before exp()
        # so small sigma never causes 0/0 underflow (gracefully approaches 1-NN as sigma -> 0).
        sq_dists = cdist(X_U, X_L, metric="sqeuclidean")
        log_w = -sq_dists / (self.sigma ** 2)
        log_w -= np.max(log_w, axis=1, keepdims=True)
        W_UL = np.exp(log_w)
        row_sums = np.sum(W_UL, axis=1, keepdims=True)
        F_U = (W_UL @ F_L) / np.maximum(row_sums, 1e-300)

        self.F_U_ = np.clip(F_U, 0.0, 1.0)
        return self.F_U_

    @staticmethod
    def select_sigma_loocv(
        X_L: np.ndarray,
        y_L: np.ndarray,
        sigma_grid: np.ndarray | list[float],
        criterion: Literal["log_loss", "accuracy"] = "log_loss",
        classes: np.ndarray | None = None,
    ) -> dict[str, object]:
        """Select NW bandwidth sigma via exact Leave-One-Out CV on labeled points L.

        Masks the diagonal of the l x l kernel matrix so each labeled point never
        votes for itself, using log-sum-exp stabilization for small sigma.
        """
        if criterion not in ("log_loss", "accuracy"):
            raise ValueError(f"Invalid criterion='{criterion}'. Choose 'log_loss' or 'accuracy'.")
        sigmas = np.asarray(sigma_grid, dtype=np.float64)
        if sigmas.size == 0 or np.any(sigmas <= 0):
            raise ValueError("sigma_grid must be non-empty with strictly positive values.")

        cls = np.unique(y_L) if classes is None else np.asarray(classes)
        n_classes = len(cls)
        l = len(y_L)
        if l < 2:
            return {
                "sigma_best": float(sigmas[len(sigmas) // 2]),
                "loo_log_loss": np.zeros(len(sigmas), dtype=np.float64),
                "loo_acc": np.zeros(len(sigmas), dtype=np.float64),
            }

        F_L = np.zeros((l, n_classes), dtype=np.float64)
        y_idx = np.empty(l, dtype=int)
        for c_idx, c_val in enumerate(cls):
            mask = y_L == c_val
            F_L[mask, c_idx] = 1.0
            y_idx[mask] = c_idx

        sq_dists = cdist(X_L, X_L, metric="sqeuclidean")
        loo_losses = np.empty(len(sigmas), dtype=np.float64)
        loo_accs = np.empty(len(sigmas), dtype=np.float64)
        row_arange = np.arange(l)

        for i, sig in enumerate(sigmas):
            log_w = -sq_dists / (sig ** 2)
            np.fill_diagonal(log_w, -np.inf)
            row_max = np.max(log_w, axis=1, keepdims=True)
            W_loo = np.exp(log_w - row_max)
            row_sums = np.sum(W_loo, axis=1, keepdims=True)
            probs = (W_loo @ F_L) / np.maximum(row_sums, 1e-300)

            p_true = np.clip(probs[row_arange, y_idx], 1e-12, 1.0)
            loo_losses[i] = float(-np.mean(np.log(p_true)))
            loo_accs[i] = float(np.mean(np.argmax(probs, axis=1) == y_idx))

        best_idx = int(np.argmin(loo_losses)) if criterion == "log_loss" else int(np.argmax(loo_accs))
        return {
            "sigma_best": float(sigmas[best_idx]),
            "best_idx": best_idx,
            "loo_log_loss": loo_losses,
            "loo_acc": loo_accs,
        }

    def predict_from_split(
        self,
        X_L: np.ndarray,
        y_L: np.ndarray,
        X_U: np.ndarray,
        decision_rule: Literal["thresh", "cmn"] = "thresh",
        classes: np.ndarray | None = None,
    ) -> np.ndarray:
        """Predict labels for X_U using standard argmax ('thresh') or CMN ('cmn')."""
        F_U = self.predict_proba_from_split(X_L, y_L, X_U, classes=classes)
        cls = self.classes_
        assert cls is not None
        if len(F_U) == 0:
            return np.empty((0,), dtype=cls.dtype)
        if decision_rule == "thresh":
            return cls[np.argmax(F_U, axis=1)]
        if decision_rule == "cmn":
            priors = HarmonicSolver.estimate_priors(y_L, len(cls), classes=cls)
            masses = np.maximum(np.sum(F_U, axis=0), 1e-12)
            return cls[np.argmax(F_U * (priors / masses), axis=1)]
        raise ValueError(f"Unknown decision_rule='{decision_rule}'. Choose 'thresh' or 'cmn'.")

    def fit_predict(
        self,
        X: np.ndarray,
        y_labeled: np.ndarray,
        decision_rule: Literal["thresh", "cmn"] = "thresh",
    ) -> np.ndarray:
        """Fit on labeled points in y_labeled (-1/NaN = unlabeled) and predict all points."""
        y_arr = np.asarray(y_labeled)
        L_idx, U_idx = _split_labeled_unlabeled(y_arr)
        y_L = y_arr[L_idx]
        cls = np.unique(y_L)

        y_pred = np.empty(len(X), dtype=cls.dtype)
        y_pred[L_idx] = y_L
        if len(U_idx) > 0:
            y_pred[U_idx] = self.predict_from_split(
                X[L_idx], y_L, X[U_idx], decision_rule=decision_rule, classes=cls
            )
        return y_pred


class KNNLocalAverageClassifier:
    """Supervised k-NN local averaging classifier over labeled points L.

    Automatically clamps k to min(k, len(L)) when the labeled budget is smaller than k.
    """

    def __init__(
        self,
        k: int = 5,
        weights: Literal["uniform", "distance"] = "uniform",
    ) -> None:
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}.")
        if weights not in ("uniform", "distance"):
            raise ValueError(f"Invalid weights='{weights}'. Choose 'uniform' or 'distance'.")
        self.k = int(k)
        self.weights = weights
        self.classes_: np.ndarray | None = None

    def predict_from_split(
        self,
        X_L: np.ndarray,
        y_L: np.ndarray,
        X_U: np.ndarray,
    ) -> np.ndarray:
        """Fit on (X_L, y_L) and predict labels for X_U."""
        self.classes_ = np.unique(y_L)
        if len(X_U) == 0:
            return np.empty((0,), dtype=self.classes_.dtype)
        k_eff = min(self.k, len(X_L))
        clf = KNeighborsClassifier(n_neighbors=k_eff, weights=self.weights, metric="euclidean")
        clf.fit(X_L, y_L)
        return clf.predict(X_U)

    def fit_predict(self, X: np.ndarray, y_labeled: np.ndarray) -> np.ndarray:
        """Fit on labeled points in y_labeled (-1/NaN = unlabeled) and predict all points."""
        y_arr = np.asarray(y_labeled)
        L_idx, U_idx = _split_labeled_unlabeled(y_arr)
        y_L = y_arr[L_idx]
        cls = np.unique(y_L)
        self.classes_ = cls

        y_pred = np.empty(len(X), dtype=cls.dtype)
        y_pred[L_idx] = y_L
        if len(U_idx) > 0:
            y_pred[U_idx] = self.predict_from_split(X[L_idx], y_L, X[U_idx])
        return y_pred
