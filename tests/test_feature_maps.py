import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from qshield.feature_maps import make_map
from qshield.kernels import QuantumKernel


@pytest.mark.parametrize("name,reps", [("angle", 1), ("angle", 2), ("zz", 1), ("zz", 2), ("iqp", 1), ("iqp", 2)])
@pytest.mark.parametrize("k", [2, 4, 6])
def test_numpy_simulator_matches_qiskit(name, reps, k):
    fm = make_map(name, k, reps)
    rng = np.random.default_rng(0)
    X = rng.uniform(0, np.pi, (3, k))
    S = fm.statevectors(X)
    qc = fm.to_circuit()
    for x, s in zip(X, S):
        ref = Statevector(qc.assign_parameters(dict(zip(qc.parameters, x)))).data
        assert abs(abs(np.vdot(ref, s)) - 1) < 1e-9


def test_zz_matches_qiskit_library():
    from qiskit.circuit.library import zz_feature_map
    k = 4
    fm = make_map("zz", k, 2)
    lib = zz_feature_map(k, reps=2, entanglement="linear")
    x = np.random.default_rng(1).uniform(0, np.pi, k)
    ref = Statevector(lib.assign_parameters(dict(zip(lib.parameters, x)))).data
    assert abs(abs(np.vdot(ref, fm.statevectors(x[None])[0])) - 1) < 1e-9


def test_kernel_matches_qiskit_ml():
    from qiskit_machine_learning.kernels import FidelityStatevectorKernel
    fm = make_map("iqp", 4, 1)
    X = np.random.default_rng(2).uniform(0, np.pi, (5, 4))
    ours = QuantumKernel(fm)(X)
    ref = FidelityStatevectorKernel(feature_map=fm.to_circuit()).evaluate(X)
    assert np.allclose(ours, ref, atol=1e-9)
    assert np.allclose(np.diag(ours), 1)
