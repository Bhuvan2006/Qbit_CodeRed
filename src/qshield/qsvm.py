"""Quantum-kernel SVM (precomputed Gram) and quantum Nystrom landmark model."""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from .kernels import QuantumKernel


class Platt:
    """Map raw scores to probabilities with a 1-D logistic fit (fit on validation)."""

    def fit(self, s, y):
        self.lr = LogisticRegression(C=1e3).fit(np.asarray(s).reshape(-1, 1), y)
        return self

    def predict(self, s):
        return self.lr.predict_proba(np.asarray(s).reshape(-1, 1))[:, 1]


class QSVM:
    """SVC on a precomputed quantum Gram matrix (full-kernel QSVM, O(n^2) kernel entries)."""

    def __init__(self, kernel: QuantumKernel, C: float = 1.0):
        self.kernel, self.C = kernel, C

    def fit(self, X01, y):
        self.S_train = self.kernel.states(X01)
        K = QuantumKernel.from_states(self.S_train, self.S_train)
        self.svc = SVC(kernel="precomputed", C=self.C, class_weight="balanced").fit(K, y)
        return self

    def decision_function(self, X01=None, states=None):
        S = self.kernel.states(X01) if states is None else states
        return self.svc.decision_function(QuantumKernel.from_states(S, self.S_train))


def select_landmarks(X01, y, M=200, fraud_share=0.5, seed=0):
    """Landmarks = k-means centroids of fraud (fraud_share*M) + k-means centroids of legit."""
    Mf = int(round(M * fraud_share))
    Mf = min(Mf, int((y == 1).sum()))
    Ml = M - Mf
    Xf, Xl = X01[y == 1], X01[y == 0]
    rng = np.random.default_rng(seed)
    if len(Xl) > 50000:
        Xl = Xl[rng.choice(len(Xl), 50000, replace=False)]
    cf = KMeans(Mf, n_init=3, random_state=seed).fit(Xf).cluster_centers_ if Mf else np.empty((0, X01.shape[1]))
    cl = KMeans(Ml, n_init=3, random_state=seed).fit(Xl).cluster_centers_
    L = np.vstack([cf, cl])
    lab = np.r_[np.ones(len(cf)), np.zeros(len(cl))]
    return L, lab


class NystromModel:
    """Quantum Nystrom features z(x) = K(x, L) K_LL^{-1/2}, then a class-weighted linear model.

    Cost per transaction: M kernel evaluations (M circuits), independent of training-set size.
    Training cost O(n*M) instead of O(n^2) for the full Gram QSVM.
    `kernel_fn(A, B)` can be a QuantumKernel or any classical kernel (for the matched RBF control).
    """

    def __init__(self, kernel, M=200, C=1.0, fraud_share=0.5, whiten=True, seed=0):
        self.kernel, self.M, self.C = kernel, M, C
        self.fraud_share, self.whiten, self.seed = fraud_share, whiten, seed

    def _k(self, A, B):
        return self.kernel(A, B)

    def fit(self, X01, y, landmarks=None):
        if landmarks is None:
            self.L, _ = select_landmarks(X01, y, self.M, self.fraud_share, self.seed)
        else:
            self.L = landmarks
        if isinstance(self.kernel, QuantumKernel):
            self.S_L = self.kernel.states(self.L)
            K_LL = QuantumKernel.from_states(self.S_L, self.S_L)
        else:
            K_LL = self._k(self.L, self.L)
        if self.whiten:
            w, V = np.linalg.eigh(K_LL)
            keep = w > 1e-3 * w.max()  # clip near-null directions (stability)
            self.W = V[:, keep] / np.sqrt(w[keep])
        else:
            self.W = np.eye(len(self.L))
        Z = self.features(X01)
        self.mu, self.sd = Z.mean(0), Z.std(0) + 1e-9
        self.clf = LogisticRegression(C=self.C, class_weight="balanced", max_iter=5000)
        self.clf.fit((Z - self.mu) / self.sd, y)
        return self

    def kernel_row(self, X01):
        if isinstance(self.kernel, QuantumKernel):
            return QuantumKernel.from_states(self.kernel.states(X01), self.S_L)
        return self._k(X01, self.L)

    def features(self, X01):
        return self.kernel_row(X01) @ self.W

    def decision_function(self, X01):
        Z = (self.features(X01) - self.mu) / self.sd
        return self.clf.decision_function(Z)
