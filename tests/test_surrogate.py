"""Verification tests for the Multiscale DNN Constitutive Surrogate (Block 4 & Block 5)."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from dnn_surrogate import MultiscaleDNNSurrogate as LegacySurrogate
from fe2_surrogate.benchmarks import DATA_DIR, load_surrogate
from fe2_surrogate.surrogate import MultiscaleDNNSurrogate, conv_1d, fc_layer


def test_legacy_python_surrogate_accuracy() -> None:
    """Backward-compatibility check for original ``python/dnn_surrogate.py``."""
    model = LegacySurrogate()
    res = model.evaluate_dataset()
    assert res["r2_S"] > 0.9999
    assert res["r2_CM"] > 0.999
    assert res["rel_S"] < 0.002
    assert res["rel_CM"] < 0.03


@pytest.mark.parametrize(
    "unit_cell,block_type,max_rel_S,max_rel_CM",
    [
        ("uc1", "block4", 0.002, 0.03),
        ("uc2", "block4", 0.002, 0.03),
        ("uc2", "block5", 0.002, 0.03),
    ],
)
def test_all_archived_surrogates_accuracy_and_fd_jacobian(
    unit_cell: str, block_type: str, max_rel_S: float, max_rel_CM: float
) -> None:
    """Verify accuracy on MATLAB testing_data.mat and exact analytical Jacobian vs central FD."""
    model = load_surrogate(unit_cell, block_type=block_type)
    model_subdir = (
        "unit_cell_1_3phase"
        if unit_cell == "uc1"
        else ("unit_cell_2_hex_flower_block5" if block_type == "block5" else "unit_cell_2_hex_flower")
    )
    res = model.evaluate_dataset(DATA_DIR / "models" / model_subdir / "testing_data.mat")
    assert res["r2_S"] > 0.9999
    assert res["r2_CM"] > 0.999
    assert res["rel_S"] < max_rel_S
    assert res["rel_CM"] < max_rel_CM

    # Analytical Jacobian dS/dC vs central FD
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
        assert rel_err < 1e-8, f"FD mismatch ({unit_cell}, {block_type}, idx={idx}): {rel_err}"


@pytest.mark.parametrize("rot_deg", [0.0, 35.0, 90.0])
def test_push_forward_and_rotation_tangent_vs_fd(rot_deg: float) -> None:
    """Verify A = dP/dF (with arbitrary microstructure rotation) matches central FD to <1e-8."""
    model = load_surrogate("uc1")
    rot = float(np.deg2rad(rot_deg))
    F0 = np.array([[1.15, 0.18], [-0.07, 0.92]], dtype=np.float64)
    P0, A_ana = model.evaluate_constitutive(F0, rot_angle=rot)

    # Frame indifference check: P(Q F) == Q P(F) for any rigid rotation Q
    th_rig = 0.63
    Q_rig = np.array([[np.cos(th_rig), -np.sin(th_rig)], [np.sin(th_rig), np.cos(th_rig)]])
    P_rig, _ = model.evaluate_constitutive(Q_rig @ F0, rot_angle=rot)
    P0_mat = P0.reshape((2, 2), order="F")
    P_rig_mat = P_rig.reshape((2, 2), order="F")
    assert np.allclose(P_rig_mat, Q_rig @ P0_mat, rtol=1e-12, atol=1e-12)

    # Central finite difference of P_vec w.r.t. column-major F_vec = [F11, F21, F12, F22]
    eps = 1e-6
    F_vec0 = F0.reshape(-1, order="F")
    A_fd = np.zeros((4, 4), dtype=np.float64)
    for j in range(4):
        Fp = F_vec0.copy()
        Fm = F_vec0.copy()
        Fp[j] += eps
        Fm[j] -= eps
        Pp, _ = model.evaluate_constitutive(Fp.reshape((2, 2), order="F"), rot_angle=rot)
        Pm, _ = model.evaluate_constitutive(Fm.reshape((2, 2), order="F"), rot_angle=rot)
        A_fd[:, j] = (Pp - Pm) / (2.0 * eps)

    rel_err = np.linalg.norm(A_ana - A_fd) / np.linalg.norm(A_fd)
    assert rel_err < 1e-8, f"Rotated tangent FD error at {rot_deg} deg: {rel_err}"


def test_conv1d_explicit_jacobian_vs_fd() -> None:
    """Verify explicit ``conv_1d`` Jacobian matches central finite differences."""
    rng = np.random.default_rng(7)
    x = rng.normal(size=(8, 1))
    w = rng.normal(size=(2, 1, 4))
    b = rng.normal(size=(4,))
    y, J_ana = conv_1d(x, w, b, activation_flag=1)

    eps = 1e-7
    J_fd = np.zeros_like(J_ana)
    for i in range(x.size):
        xp = x.copy()
        xm = x.copy()
        xp.ravel()[i] += eps
        xm.ravel()[i] -= eps
        yp, _ = conv_1d(xp, w, b, activation_flag=1)
        ym, _ = conv_1d(xm, w, b, activation_flag=1)
        J_fd[:, i] = ((yp - ym) / (2.0 * eps)).reshape(-1)
    assert np.allclose(J_ana, J_fd, atol=1e-8, rtol=1e-8)
    assert fc_layer(np.array([1.0, -2.0]), np.eye(2), np.zeros(2), 1).tolist() == [1.0, 0.0]
