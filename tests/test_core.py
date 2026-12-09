import numpy as np

from qshield.evaluate import bootstrap_diff, metrics
from qshield.kernels import QuantumKernel, concentration, kernel_target_alignment
from qshield.qsvm import NystromModel
from qshield.reduce import Reducer
from qshield.router import fuse, tune


def _toy(n=400, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.2).astype(int)
    X = rng.normal(size=(n, 10)) + y[:, None] * 1.5
    return X, y


def test_reducer_range_and_train_only_fit():
    X, y = _toy()
    for m in ("pca", "select", "lda_pca"):
        r = Reducer(m, 4).fit(X[:300], y[:300])
        Z = r.transform(X[300:] * 10)  # extreme values must be clipped into [0, pi]
        assert Z.shape == (100, 4) and Z.min() >= -1e-9 and Z.max() <= np.pi + 1e-9


def test_kernel_psd_and_symmetric():
    X, _ = _toy(50)
    Z = Reducer("pca", 4).fit(X, np.zeros(50)).transform(X)
    K = QuantumKernel.build("zz", 4, 2, 0.5)(Z)
    assert np.allclose(K, K.T) and np.linalg.eigvalsh(K).min() > -1e-8
    assert 0 <= concentration(K)[1] <= 1


def test_kta_prefers_label_kernel():
    y = np.r_[np.ones(10), np.zeros(10)].astype(int)
    ideal = np.equal.outer(y, y).astype(float)
    assert kernel_target_alignment(ideal, y) > kernel_target_alignment(np.ones((20, 20)), y)


def test_nystrom_learns_toy_problem():
    X, y = _toy(600)
    r = Reducer("lda_pca", 4).fit(X, y)
    m = NystromModel(QuantumKernel.build("iqp", 4, 1, 0.5), M=20).fit(r.transform(X[:400]), y[:400])
    s = m.decision_function(r.transform(X[400:]))
    assert metrics(y[400:], s)["roc_auc"] > 0.8


def test_router_only_changes_band():
    p = np.array([0.0001, 0.02, 0.5, 0.99])
    q = np.array([0.9, 0.9, 0.9, 0.9])
    s, r = fuse(p, q, 0.01, 0.6, 0.5)
    assert r.tolist() == [False, True, True, False]
    assert s[0] == p[0] and s[3] == p[3] and np.isclose(s[1], 0.46)


def test_tune_respects_route_budget():
    rng = np.random.default_rng(0)
    y = (rng.random(5000) < 0.01).astype(int)
    p = np.clip(rng.beta(0.3, 20, 5000) + 0.5 * y * rng.random(5000), 0, 1)
    q = np.clip(p + 0.3 * y, 0, 1)
    cfg = tune(p, q, y, max_route=0.05)
    assert cfg["val_routed"] <= 0.05


def test_bootstrap_diff_sign():
    rng = np.random.default_rng(1)
    y = (rng.random(3000) < 0.05).astype(int)
    good, bad = y + rng.normal(0, 0.3, 3000), rng.random(3000)
    assert bootstrap_diff(y, good, bad, n_boot=200)["ci_lo"] > 0
