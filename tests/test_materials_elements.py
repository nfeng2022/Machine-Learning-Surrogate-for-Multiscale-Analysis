"""Verification tests for Neo-Hookean hyperelasticity and 2D Q4/T3 FE kinematics."""

from __future__ import annotations

import numpy as np
import pytest

from fe2_surrogate.benchmarks import DATA_DIR
from fe2_surrogate.fea.elements import build_element_kinematics, q4_shape_functions
from fe2_surrogate.fea.materials import neo_hookean_2d_batch, neo_hookean_3d
from fe2_surrogate.io.mesh_reader import read_macro_mesh, read_unitcell_mesh


@pytest.mark.parametrize("energy_id", [1, 2, 3, 4])
def test_neo_hookean_2d_tangent_vs_finite_difference(energy_id: int) -> None:
    """Verify vectorized 2D plane-strain Neo-Hookean tangent A = dP/dF matches central FD."""
    F2 = np.array([[[1.25, 0.17], [-0.09, 0.84]], [[0.78, -0.22], [0.31, 1.35]]], dtype=np.float64)
    E = np.array([20.8, 208.0], dtype=np.float64)
    nu = np.array([0.3, 0.3], dtype=np.float64)
    P_vec, A_ana = neo_hookean_2d_batch(F2, E, nu, energy_id=energy_id)

    eps = 1e-7
    for b in range(2):
        F_v0 = np.array([F2[b, 0, 0], F2[b, 1, 0], F2[b, 0, 1], F2[b, 1, 1]])
        A_fd = np.zeros((4, 4), dtype=np.float64)
        for j in range(4):
            Fp, Fm = F_v0.copy(), F_v0.copy()
            Fp[j] += eps
            Fm[j] -= eps
            Pp, _ = neo_hookean_2d_batch(Fp.reshape((1, 2, 2), order="F"), E[b : b + 1], nu[b : b + 1], energy_id=energy_id)
            Pm, _ = neo_hookean_2d_batch(Fm.reshape((1, 2, 2), order="F"), E[b : b + 1], nu[b : b + 1], energy_id=energy_id)
            A_fd[:, j] = (Pp[0] - Pm[0]) / (2.0 * eps)
        rel_err = np.linalg.norm(A_ana[b] - A_fd) / np.linalg.norm(A_fd)
        assert rel_err < 1e-8, f"energy_id={energy_id} batch {b}: FD rel_err={rel_err}"

        # Also check agreement with 3D implementation on plane-strain F
        F3 = np.eye(3, dtype=np.float64)
        F3[:2, :2] = F2[b]
        P3, A3, _ = neo_hookean_3d(F3, E[b], nu[b], energy_id=energy_id)
        assert np.allclose(P_vec[b], P3[:2, :2].reshape(-1, order="F"), rtol=1e-13, atol=1e-13)
        A3_2d = A3[:2, :2, :2, :2].transpose(1, 0, 3, 2).reshape(4, 4)
        assert np.allclose(A_ana[b], A3_2d, rtol=1e-13, atol=1e-13)


def test_q4_and_t3_kinematics_linear_patch_exactness() -> None:
    """Verify Q4 and T3 B-matrices reproduce exact constant deformation gradients on linear fields."""
    # Partition of unity for Q4
    N, dN = q4_shape_functions(0.25, -0.4)
    assert np.isclose(np.sum(N), 1.0)
    assert np.allclose(np.sum(dN, axis=1), 0.0, atol=1e-15)

    G = np.array([[0.12, -0.05], [0.08, 0.19]], dtype=np.float64)
    G_vec = G.reshape(-1, order="F")

    for fname in ("rve_unit_cell_1_3phase.txt", "rve_unit_cell_2_hex_flower.txt"):
        mesh = read_unitcell_mesh(DATA_DIR / "meshes" / fname)
        kin = build_element_kinematics(mesh)
        u_nodal = (mesh.coords @ G.T).reshape(-1)
        ue = u_nodal[kin.lm]
        grad_u = np.einsum("elji,ei->elj", kin.Bm, ue)
        assert np.allclose(grad_u, G_vec[None, None, :], atol=1e-12)
        assert np.all(kin.dvol > 0.0)

    # Check Cook's membrane total area: trapezoid of width 48, left height 44, right height 16 => 48*(44+16)/2 = 1440
    cook = read_macro_mesh(DATA_DIR / "meshes" / "macro_cooks_membrane_20x10.txt")
    kin_cook = build_element_kinematics(cook)
    assert np.isclose(np.sum(kin_cook.dvol), 1440.0, rtol=1e-12)
