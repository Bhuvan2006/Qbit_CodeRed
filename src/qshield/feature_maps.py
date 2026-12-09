"""Quantum feature maps U(x), defined once as a gate list and rendered two ways:

* `to_circuit()`   -> a Qiskit QuantumCircuit (for drawings, transpiling, noise and hardware runs)
* `statevectors()` -> a fast batched NumPy statevector simulator (for kernels on 100k+ rows)

Tests check that both give the same states (tests/test_feature_maps.py).
Qubit ordering follows Qiskit (qubit 0 = least significant bit).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

H_MAT = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)


@dataclass
class FeatureMap:
    name: str
    n_qubits: int
    reps: int
    ops: list = field(default_factory=list)  # (gate, qubits, angle_spec)

    # ---------- angle expressions ----------
    @staticmethod
    def _angle_np(spec, X):
        kind = spec[0]
        if kind == "x":
            _, i, c = spec
            return c * X[:, i]
        if kind == "zz":
            _, i, j = spec
            return 2.0 * (np.pi - X[:, i]) * (np.pi - X[:, j])
        if kind == "xx":
            _, i, j, c = spec
            return c * X[:, i] * X[:, j]
        raise ValueError(spec)

    @staticmethod
    def _angle_qk(spec, x):
        import numpy as _np
        kind = spec[0]
        if kind == "x":
            _, i, c = spec
            return c * x[i]
        if kind == "zz":
            _, i, j = spec
            return 2.0 * (_np.pi - x[i]) * (_np.pi - x[j])
        if kind == "xx":
            _, i, j, c = spec
            return c * x[i] * x[j]
        raise ValueError(spec)

    # ---------- Qiskit circuit ----------
    def to_circuit(self):
        from qiskit import QuantumCircuit
        from qiskit.circuit import ParameterVector

        x = ParameterVector("x", self.n_qubits)
        qc = QuantumCircuit(self.n_qubits, name=f"U_{self.name}")
        for gate, qs, spec in self.ops:
            if gate == "h":
                qc.h(qs[0])
            elif gate == "cx":
                qc.cx(qs[0], qs[1])
            else:
                th = self._angle_qk(spec, x)
                if gate == "ry":
                    qc.ry(th, qs[0])
                elif gate == "rz":
                    qc.rz(th, qs[0])
                elif gate == "p":
                    qc.p(th, qs[0])
                elif gate == "rzz":
                    qc.rzz(th, qs[0], qs[1])
                elif gate == "cpc":
                    qc.cx(qs[0], qs[1]); qc.p(th, qs[1]); qc.cx(qs[0], qs[1])
                else:
                    raise ValueError(gate)
        return qc

    # ---------- NumPy batched simulator ----------
    def statevectors(self, X, batch: int = 8192):
        X = np.asarray(X, dtype=float)
        out = np.empty((len(X), 2 ** self.n_qubits), dtype=np.complex128)
        for s in range(0, len(X), batch):
            out[s:s + batch] = self._sim(X[s:s + batch])
        return out

    def _sim(self, X):
        n, B = self.n_qubits, len(X)
        dim = 2 ** n
        idx = np.arange(dim)
        psi = np.zeros((B, dim), dtype=np.complex128)
        psi[:, 0] = 1.0
        phase = None  # pending diagonal block: (list of angle columns, list of phase vectors)

        def flush(psi, phase):
            if phase is not None:
                TH = np.stack(phase[0], axis=1)          # (B, m)
                V = np.stack(phase[1], axis=0)           # (m, dim)
                psi = psi * np.exp(1j * (TH @ V))       # one BLAS matmul + one exp
            return psi, None

        for gate, qs, spec in self.ops:
            if gate in ("h", "cx", "ry"):
                psi, phase = flush(psi, phase)
                if gate == "h":
                    psi = _apply_1q_const(psi, n, qs[0], H_MAT)
                elif gate == "cx":
                    c, t = qs
                    perm = np.where((idx >> c) & 1, idx ^ (1 << t), idx)
                    psi = psi[:, perm]
                else:
                    psi = _apply_ry(psi, n, qs[0], self._angle_np(spec, X))
                continue
            th = self._angle_np(spec, X)
            if gate == "rz":
                vec = -0.5 * (1 - 2 * ((idx >> qs[0]) & 1))
            elif gate == "p":
                vec = ((idx >> qs[0]) & 1).astype(float)
            elif gate in ("rzz",):
                a, b = qs
                vec = -0.5 * (1 - 2 * (((idx >> a) ^ (idx >> b)) & 1))
            elif gate == "cpc":  # CX(a,b) P(th) on b CX(a,b) == phase th on odd parity of (a,b)
                a, b = qs
                vec = (((idx >> a) ^ (idx >> b)) & 1).astype(float)
            else:
                raise ValueError(gate)
            if phase is None:
                phase = ([], [])
            phase[0].append(th)
            phase[1].append(vec)
        psi, _ = flush(psi, phase)
        return psi

    # ---------- resource counts ----------
    def resources(self):
        qc = self.to_circuit()
        ops = qc.count_ops()
        two_q = sum(v for k, v in ops.items() if k in ("cx", "rzz", "cz", "ecr"))
        return {"map": self.name, "qubits": self.n_qubits, "reps": self.reps,
                "depth": qc.depth(), "gates": int(sum(ops.values())), "2q_gates": int(two_q)}


def _apply_1q_const(psi, n, q, M):
    B = psi.shape[0]
    v = psi.reshape(B, 2 ** (n - 1 - q), 2, 2 ** q)
    a0, a1 = v[:, :, 0, :], v[:, :, 1, :]
    new = np.stack([M[0, 0] * a0 + M[0, 1] * a1, M[1, 0] * a0 + M[1, 1] * a1], axis=2)
    return new.reshape(B, -1)


def _apply_ry(psi, n, q, th):
    B = psi.shape[0]
    c = np.cos(th / 2)[:, None, None]
    s = np.sin(th / 2)[:, None, None]
    v = psi.reshape(B, 2 ** (n - 1 - q), 2, 2 ** q)
    a0, a1 = v[:, :, 0, :], v[:, :, 1, :]
    new = np.stack([c * a0 - s * a1, s * a0 + c * a1], axis=2)
    return new.reshape(B, -1)


# ---------------------------------------------------------------------------
def angle_map(k: int, reps: int = 1) -> FeatureMap:
    """RY(x_i) on every qubit + linear CNOT chain, repeated (data re-uploading)."""
    ops = []
    for _ in range(reps):
        ops += [("ry", (i,), ("x", i, 1.0)) for i in range(k)]
        ops += [("cx", (i, i + 1), None) for i in range(k - 1)]
    return FeatureMap("angle", k, reps, ops)


def zz_map(k: int, reps: int = 2) -> FeatureMap:
    """Havlicek et al. ZZFeatureMap, linear entanglement (matches qiskit zz_feature_map)."""
    ops = []
    for _ in range(reps):
        ops += [("h", (i,), None) for i in range(k)]
        ops += [("p", (i,), ("x", i, 2.0)) for i in range(k)]
        for i in range(k - 1):
            j = i + 1
            ops.append(("cpc", (i, j), ("zz", i, j)))
    return FeatureMap("zz", k, reps, ops)


def iqp_map(k: int, reps: int = 1) -> FeatureMap:
    """IQP-style: H, RZ(x_i), RZZ(x_i x_j) on all pairs."""
    ops = []
    for _ in range(reps):
        ops += [("h", (i,), None) for i in range(k)]
        ops += [("rz", (i,), ("x", i, 1.0)) for i in range(k)]
        ops += [("rzz", (i, j), ("xx", i, j, 1.0)) for i in range(k) for j in range(i + 1, k)]
    return FeatureMap("iqp", k, reps, ops)


MAPS = {"angle": angle_map, "zz": zz_map, "iqp": iqp_map}


def make_map(name: str, k: int, reps: int) -> FeatureMap:
    return MAPS[name](k, reps)
