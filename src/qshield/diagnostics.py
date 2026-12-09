"""Circuit diagnostics helpers (deliverable 3)."""
from __future__ import annotations

import numpy as np

from .feature_maps import make_map
from .kernels import kernel_circuit


def transpiled_resources(fmap, backend, seed=7):
    from qiskit import transpile
    x = np.linspace(0.3, 2.5, fmap.n_qubits)
    qc = kernel_circuit(fmap, x, x[::-1])
    tq = transpile(qc, backend, optimization_level=3, seed_transpiler=seed)
    ops = tq.count_ops()
    two_q = sum(v for k, v in ops.items() if k in ("cx", "cz", "ecr", "rzz"))
    return {"kernel_depth_logical": qc.depth(), "kernel_depth_hw": tq.depth(),
            "kernel_2q_hw": int(two_q), "kernel_gates_hw": int(sum(ops.values()) - ops.get("measure", 0) - ops.get("barrier", 0))}


def bloch_vectors(states, n):
    """Per-qubit Bloch vectors (x, y, z) from batched statevectors; shape (B, n, 3)."""
    B = len(states)
    out = np.zeros((B, n, 3))
    for q in range(n):
        v = states.reshape(B, 2 ** (n - 1 - q), 2, 2 ** q)
        a0, a1 = v[:, :, 0, :].reshape(B, -1), v[:, :, 1, :].reshape(B, -1)
        rho01 = (a0 * a1.conj()).sum(1)
        p0 = (np.abs(a0) ** 2).sum(1)
        out[:, q, 0] = 2 * rho01.real
        out[:, q, 1] = -2 * rho01.imag
        out[:, q, 2] = 2 * p0 - 1
    return out


def readout_mitigate_p0(counts, n, errs):
    """Tensored readout mitigation; returns mitigated P(0...0).
    errs: list of (p(1|0), p(0|1)) per qubit (qubit 0 first)."""
    shots = sum(counts.values())
    p = np.zeros(2 ** n)
    for b, c in counts.items():
        p[int(b.replace(" ", ""), 2)] = c / shots
    # apply inverse of each qubit's assignment matrix
    p = p.reshape([2] * n)  # axis 0 = most significant = qubit n-1
    for q in range(n):
        e01, e10 = errs[q]
        A = np.array([[1 - e01, e10], [e01, 1 - e10]])
        Ainv = np.linalg.inv(A)
        ax = n - 1 - q
        p = np.moveaxis(np.tensordot(Ainv, np.moveaxis(p, ax, 0), axes=1), 0, ax)
    p = p.reshape(-1)
    return float(np.clip(p[0], 0, 1))
