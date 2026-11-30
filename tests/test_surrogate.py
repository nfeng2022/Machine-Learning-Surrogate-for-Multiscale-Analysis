"""Verification tests for the Multiscale DNN Constitutive Surrogate."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from dnn_surrogate import MultiscaleDNNSurrogate


def test_surrogate_accuracy_on_fe2_test_set() -> None:
    model = MultiscaleDNNSurrogate()
    res = model.evaluate_dataset()
    assert res["r2_S"] > 0.9999
    assert res["r2_CM"] > 0.999
    assert res["rel_S"] < 0.002
    assert res["rel_CM"] < 0.03


def test_analytical_tangent_matches_finite_difference() -> None:
    """Verify analytical backpropagation dS/dC matches central FD to machine precision."""
    model = MultiscaleDNNSurrogate()
    res = model.evaluate_dataset()
    eps = 1e-6
    for idx in (0, 10, 42):
        C = res["C_test"][idx].copy()
        _, CM_vec = model.predict(C)
        CM_ana = CM_vec.reshape((3, 3), order="F")
        CM_fd = np.zeros((3, 3), dtype=np.float64)
        for j in range(3):
            Cp = C.copy()
            Cm = C.copy()
            Cp[j] += eps
            Cm[j] -= eps
            Sp, _ = model.predict(Cp)
            Sm, _ = model.predict(Cm)
            CM_fd[:, j] = (Sp - Sm) / (2.0 * eps)
        rel_err = np.linalg.norm(CM_ana - CM_fd) / (np.linalg.norm(CM_fd) + 1e-12)
        assert rel_err < 1e-8, f"FD mismatch at sample {idx}: rel_err={rel_err}"
