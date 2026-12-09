"""Quantum fidelity kernels k(x,y) = |<phi(x)|phi(y)>|^2, plus diagnostics helpers.

`QuantumKernel` uses the batched statevector simulator (ideal, exact = FidelityStatevectorKernel).
`shot_kernel()` estimates the same kernel with compute-uncompute circuits on Qiskit Aer
(shot noise and hardware-like noise models).
"""
from __future__ import annotations

import numpy as np

from .feature_maps import FeatureMap, make_map


class QuantumKernel:
    def __init__(self, fmap: FeatureMap, beta: float = 1.0, feature_weights=None):
        self.fmap = fmap
        self.beta = beta
        self.w = None if feature_weights is None else np.asarray(feature_weights, float)

    def __getstate__(self):  # never pickle the statevector cache
        st = self.__dict__.copy()
        st.pop("_cache", None)
        return st

    @classmethod
    def build(cls, name, k, reps, beta=1.0):
        return cls(make_map(name, k, reps), beta)

    def encode(self, X01):
        """X01: features already min-max scaled to [0, pi]. Applies bandwidth beta (and weights)."""
        Z = np.asarray(X01, float) * self.beta
        if self.w is not None:
            Z = Z * self.w
        return Z

    def states(self, X01):
        """Statevectors, memoised per input array (big arrays are re-used across experiments)."""
        import hashlib
        X01 = np.ascontiguousarray(X01, dtype=float)
        key = hashlib.sha1(X01.tobytes()).hexdigest()
        cache = self.__dict__.setdefault("_cache", {})
        if key not in cache:
            if len(cache) > 6:
                cache.pop(next(iter(cache)))
            cache[key] = self.fmap.statevectors(self.encode(X01))
        return cache[key]

    @staticmethod
    def from_states(SA, SB):
        return np.abs(SA.conj() @ SB.T) ** 2

    def __call__(self, XA, XB=None):
        SA = self.states(XA)
        SB = SA if XB is None else self.states(XB)
        return self.from_states(SA, SB)


def rbf_kernel(XA, XB=None, gamma=1.0):
    from sklearn.metrics.pairwise import rbf_kernel as _r
    return _r(XA, XA if XB is None else XB, gamma=gamma)


def kernel_target_alignment(K, y):
    """KTA = <K, yy^T>_F / (||K||_F ||yy^T||_F) with labels in {-1,+1}, class-balanced."""
    y = np.where(np.asarray(y) == 1, 1.0, -1.0)
    # balance: weight each class equally
    w = np.where(y > 0, 1.0 / (y > 0).sum(), 1.0 / (y < 0).sum())
    yy = np.outer(y * w, y * w)
    return float((K * yy).sum() / (np.linalg.norm(K) * np.linalg.norm(yy)))


def concentration(K):
    """Variance and mean of off-diagonal kernel values (exponential concentration check)."""
    off = K[~np.eye(len(K), dtype=bool)]
    return float(off.var()), float(off.mean())


def kernel_circuit(fmap: FeatureMap, x, y):
    """Compute-uncompute circuit U(x) U(y)^dagger with measurement; P(0...0) = k(x,y)."""
    qc0 = fmap.to_circuit()
    params = qc0.parameters
    u_x = qc0.assign_parameters(dict(zip(params, x)))
    u_y = qc0.assign_parameters(dict(zip(params, y)))
    qc = u_x.compose(u_y.inverse())
    qc.measure_all()
    return qc


def shot_kernel(fmap, XA, XB, shots=1024, noise_model=None, backend=None, seed=7,
                optimization_level=1):
    """Estimate kernel block with sampled circuits on Aer (optionally noisy / transpiled)."""
    from qiskit import transpile
    from qiskit_aer import AerSimulator

    sim = AerSimulator(noise_model=noise_model, seed_simulator=seed) if backend is None else backend
    circs, pos = [], []
    for i, a in enumerate(XA):
        for j, b in enumerate(XB):
            circs.append(kernel_circuit(fmap, a, b))
            pos.append((i, j))
    tc = transpile(circs, sim, optimization_level=optimization_level, seed_transpiler=seed)
    res = sim.run(tc, shots=shots).result()
    K = np.zeros((len(XA), len(XB)))
    zero = "0" * fmap.n_qubits
    for c, (i, j) in enumerate(pos):
        K[i, j] = res.get_counts(c).get(zero, 0) / shots
    return K
