"""Classical reduction layer: 31 engineered features -> k features in [0, pi]."""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import MinMaxScaler


class Reducer:
    """method in {'pca', 'select', 'lda_pca'}; fit on train only."""

    def __init__(self, method: str = "pca", k: int = 6, seed: int = 0):
        self.method, self.k, self.seed = method, k, seed

    def fit(self, X, y):
        X = np.asarray(X, float)
        if self.method == "pca":
            self.pca = PCA(self.k, random_state=self.seed).fit(X)
        elif self.method == "select":
            # supervised selection: mutual information on a balanced subsample
            rng = np.random.default_rng(self.seed)
            fi, li = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
            idx = np.concatenate([fi, rng.choice(li, min(len(li), 20 * len(fi)), replace=False)])
            mi = mutual_info_classif(X[idx], y[idx], random_state=self.seed)
            self.cols = np.argsort(mi)[::-1][: self.k]
        elif self.method == "lda_pca":
            self.lda = LinearDiscriminantAnalysis(n_components=1).fit(X, y)
            self.pca = PCA(self.k - 1, random_state=self.seed).fit(X)
        else:
            raise ValueError(self.method)
        Z = self._raw(X)
        # robust min-max: clip to train 0.5/99.5 percentiles so outliers don't squash the range
        self.lo, self.hi = np.percentile(Z, 0.5, axis=0), np.percentile(Z, 99.5, axis=0)
        self.mm = MinMaxScaler((0, np.pi)).fit(np.vstack([self.lo, self.hi]))
        return self

    def _raw(self, X):
        if self.method == "pca":
            return self.pca.transform(X)
        if self.method == "select":
            return X[:, self.cols]
        return np.hstack([self.lda.transform(X), self.pca.transform(X)])

    def transform(self, X):
        Z = np.clip(self._raw(np.asarray(X, float)), self.lo, self.hi)
        return self.mm.transform(Z)

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)
