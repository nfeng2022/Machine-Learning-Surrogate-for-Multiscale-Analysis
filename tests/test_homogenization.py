"""Verification tests for microscale periodic RVE computational homogenization."""

from __future__ import annotations

import numpy as np
import pytest

from fe2_surrogate.benchmarks import DATA_DIR, load_rve_solver
from fe2_surrogate.fea.homogenization import convert_fpa_to_cs_cm
from fe2_surrogate.io.mat_loader import load_testing_data


@pytest.mark.parametrize("unit_cell", ["uc1", "uc2"])
def test_rve_homogenization_periodicity_and_fd_tangent(unit_cell: str) -> None:
    """Verify periodic BCs, polar-decomposition objectivity, and homogenized A=dP/dF vs central FD."""
    solver = load_rve_solver(unit_cell, ini_incr=0.25, max_incr=0.5)
    F = np.array([[1.12, 0.08], [0.03, 0.94]], dtype=np.float64)
    res = solver.solve(F)
    assert res.converged

    # 1. Exact periodic boundary constraint: u_pos - u_neg = (F - I) @ (X_pos - X_neg)
    I2 = np.eye(2)
    pairs = solver.rve.all_pairs
    du_pair = res.u_micro[pairs[:, 1]] - res.u_micro[pairs[:, 0]]
    dX_pair = solver.mesh.coords[pairs[:, 1]] - solver.mesh.coords[pairs[:, 0]]
    expected_du = dX_pair @ (F - I2).T
    assert np.allclose(du_pair, expected_du, atol=1e-10)

    # 2. Exact fixed-node constraint
    assert np.allclose(res.u_micro[solver.rve.node_fix], 0.0, atol=1e-12)

    # 3. Frame indifference: solve(F) matches solve_with_polar_decomposition(F)
    res_polar = solver.solve_with_polar_decomposition(F)
    assert np.allclose(res.P_mac, res_polar.P_mac, rtol=1e-8, atol=1e-8)
    assert np.allclose(res.A_mac, res_polar.A_mac, rtol=1e-7, atol=1e-7)

    # 4. Homogenized tangent A_mac vs central finite differences
    eps = 1e-6
    F_v0 = F.reshape(-1, order="F")
    A_fd = np.zeros((4, 4), dtype=np.float64)
    for j in range(4):
        Fp, Fm = F_v0.copy(), F_v0.copy()
        Fp[j] += eps
        Fm[j] -= eps
        rp = solver.solve(Fp)
        rm = solver.solve(Fm)
        A_fd[:, j] = (rp.P_mac - rm.P_mac) / (2.0 * eps)
    rel_err = np.linalg.norm(res.A_mac - A_fd) / np.linalg.norm(A_fd)
    assert rel_err < 1e-6, f"Homogenized tangent FD error ({unit_cell}): {rel_err}"


@pytest.mark.parametrize(
    "unit_cell,model_dir",
    [
        ("uc1", "unit_cell_1_3phase"),
        ("uc2", "unit_cell_2_hex_flower"),
    ],
)
def test_rve_homogenization_matches_reference_testing_data(unit_cell: str, model_dir: str) -> None:
    """Verify Python microscale homogenization reproduces reference testing_data.mat to <1e-6."""
    C_test, S_true, CM_true = load_testing_data(DATA_DIR / "models" / model_dir / "testing_data.mat")
    solver = load_rve_solver(unit_cell, ini_incr=0.2, max_incr=0.5)

    for idx in (0, 5):
        C_vec = C_test[idx]
        C_mat = np.array([[C_vec[0], C_vec[1]], [C_vec[1], C_vec[2]]], dtype=np.float64)
        # Reconstruct symmetric stretch U = sqrt(C)
        eigvals, eigvecs = np.linalg.eigh(C_mat)
        U_mat = eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.T
        res = solver.solve(U_mat)
        assert res.converged
        C_out, S_out, CM_out = convert_fpa_to_cs_cm(U_mat.reshape(-1, order="F"), res.P_mac, res.A_mac)
        assert np.allclose(C_out, C_vec, rtol=1e-10, atol=1e-10)
        rel_S = np.linalg.norm(S_out - S_true[idx]) / np.linalg.norm(S_true[idx])
        rel_CM = np.linalg.norm(CM_out - CM_true[idx]) / np.linalg.norm(CM_true[idx])
        assert rel_S < 1e-6, f"{unit_cell} sample {idx}: S mismatch vs reference ({rel_S})"
        assert rel_CM < 1e-5, f"{unit_cell} sample {idx}: CM mismatch vs reference ({rel_CM})"
