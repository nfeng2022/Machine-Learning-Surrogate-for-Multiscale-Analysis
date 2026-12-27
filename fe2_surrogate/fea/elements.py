"""2D finite-element shape functions, quadrature rules, and vectorized kinematics.

Ports ``quadr2d.m``, ``int2d.m``, ``interp2d.m``, ``shapef.m``, ``quadr2d_q3.m``,
``interp2d_q3.m``, ``get_element_data_topopt_2mesh.m``, and
``get_element_data_topopt_2mesh_q4_q3.m``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple
import numpy as np

from fe2_surrogate.io.mesh_reader import MeshData


@dataclass
class ElementKinematics:
    """Precomputed reference-configuration element arrays for vectorized assembly.

    Shapes:
        connectivity: (nele, nel) int64
        lm:           (nele, 2*nel) int64  -- global DOF index per element
        dN_dx:        (nele, lint, 2, nel) -- spatial derivatives [dN/dx, dN/dy]
        N:            (nele, lint, nel)    -- shape function values
        Bm:           (nele, lint, 4, 2*nel) -- displacement gradient operator
        dvol:         (nele, lint)         -- Gauss integration weight * det(J) * thk
    """

    connectivity: np.ndarray
    lm: np.ndarray
    dN_dx: np.ndarray
    N: np.ndarray
    Bm: np.ndarray
    dvol: np.ndarray
    nel: int
    lint: int

    @property
    def nele(self) -> int:
        return int(self.connectivity.shape[0])


def gauss_quad_2d(int_pts: int) -> Tuple[np.ndarray, np.ndarray]:
    """2D Gauss-Legendre quadrature on [-1, 1]^2 matching ``int2d.m`` ordering.

    Returns:
        pts: (lint, 2) natural coordinates (xi, eta)
        wts: (lint,)   weights
    """
    if int_pts == 1:
        pts = np.array([[0.0, 0.0]], dtype=np.float64)
        wts = np.array([4.0], dtype=np.float64)
        return pts, wts
    if int_pts == 2:
        g = 1.0 / np.sqrt(3.0)
        # Counter-clockwise order matching int2d.m: (-,-), (+,-), (+,+), (-,+)
        pts = np.array([[-g, -g], [g, -g], [g, g], [-g, g]], dtype=np.float64)
        wts = np.ones(4, dtype=np.float64)
        return pts, wts
    if int_pts == 3:
        g = np.sqrt(0.6)
        lr = np.array([-1, 1, 1, -1, 0, 1, 0, -1, 0], dtype=np.float64)
        lz = np.array([-1, -1, 1, 1, -1, 0, 1, 0, 0], dtype=np.float64)
        lw = np.array([25, 25, 25, 25, 40, 40, 40, 40, 64], dtype=np.float64) / 81.0
        pts = np.column_stack([g * lr, g * lz])
        return pts, lw
    # General tensor-product Gauss quadrature for 4 or 5 points
    p1d, w1d = np.polynomial.legendre.leggauss(int_pts)
    xi, eta = np.meshgrid(p1d, p1d)
    wx, wy = np.meshgrid(w1d, w1d)
    pts = np.column_stack([xi.ravel(), eta.ravel()])
    wts = (wx * wy).ravel()
    return pts, wts


def triangle_quad_2d(int_pts: int) -> Tuple[np.ndarray, np.ndarray]:
    """2D quadrature on the unit reference triangle matching ``quadr2d_q3.m``.

    Returns:
        bary: (lint, 3) barycentric coordinates (r, s, t = 1 - r - s)
        wts:  (lint,)   weights summing to 1 (parent triangle area 0.5 applied in Jacobian)
    """
    if int_pts == 1:
        bary = np.array([[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]], dtype=np.float64)
        wts = np.array([1.0], dtype=np.float64)
        return bary, wts
    if int_pts == 3:
        bary = np.array(
            [
                [2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0],
                [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0],
                [1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0],
            ],
            dtype=np.float64,
        )
        wts = np.full(3, 1.0 / 3.0, dtype=np.float64)
        return bary, wts
    if int_pts == 4:
        bary = np.array(
            [
                [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
                [0.6, 0.2, 0.2],
                [0.2, 0.6, 0.2],
                [0.2, 0.2, 0.6],
            ],
            dtype=np.float64,
        )
        wts = np.array([-0.5625, 25.0 / 48.0, 25.0 / 48.0, 25.0 / 48.0], dtype=np.float64)
        return bary, wts
    if int_pts == 6:
        a = 0.659027622374092
        b = 0.231933368553031
        c = 0.109039009072877
        bary = np.array(
            [[a, b, c], [a, c, b], [b, a, c], [b, c, a], [c, a, b], [c, b, a]],
            dtype=np.float64,
        )
        wts = np.full(6, 1.0 / 6.0, dtype=np.float64)
        return bary, wts
    raise ValueError(f"Unsupported triangular quadrature order int_pts={int_pts}; expected 1, 3, 4, or 6.")


def q4_shape_functions(xi: float, eta: float) -> Tuple[np.ndarray, np.ndarray]:
    """4-node bilinear quadrilateral shape functions and natural derivatives.

    Matches ``shapef.m``:
        N:     (4,)   shape functions
        dN_dxi: (2, 4) [dN/dxi; dN/deta]
    """
    sm = 0.5 * (1.0 - xi)
    sp = 0.5 * (1.0 + xi)
    tm = 0.5 * (1.0 - eta)
    tp = 0.5 * (1.0 + eta)

    N = np.array([sm * tm, sp * tm, sp * tp, sm * tp], dtype=np.float64)
    dN_dxi = np.array(
        [
            [-0.5 * tm, 0.5 * tm, 0.5 * tp, -0.5 * tp],
            [-0.5 * sm, -0.5 * sp, 0.5 * sp, 0.5 * sm],
        ],
        dtype=np.float64,
    )
    return N, dN_dxi


def build_element_kinematics(
    mesh: MeshData,
    int_pts: int | None = None,
    thickness: float = 1.0,
) -> ElementKinematics:
    """Precompute shape-function derivatives, B-matrices, and volumes for all 2D elements.

    Supports both 4-node quadrilaterals (Q4) and 3-node linear triangles (T3).
    The ``Bm`` operator maps element nodal DOFs ``[u1x, u1y, u2x, u2y, ...]`` to
    column-major displacement gradient ``[du_x/dx, du_y/dx, du_x/dy, du_y/dy]``.
    """
    conn = mesh.connectivity
    nele, nel = conn.shape
    xl = mesh.coords[conn]  # (nele, nel, 2)

    # DOF mapping: node i -> [2*i, 2*i + 1]
    lm = np.empty((nele, 2 * nel), dtype=np.int64)
    lm[:, 0::2] = 2 * conn
    lm[:, 1::2] = 2 * conn + 1

    if nel == 4:
        order = 2 if int_pts is None else int_pts
        qpts, qwts = gauss_quad_2d(order)
        lint = len(qwts)
        N_all = np.zeros((nele, lint, 4), dtype=np.float64)
        dN_dx_all = np.zeros((nele, lint, 2, 4), dtype=np.float64)
        dvol_all = np.zeros((nele, lint), dtype=np.float64)

        for ipt in range(lint):
            N_gp, dN_dxi = q4_shape_functions(float(qpts[ipt, 0]), float(qpts[ipt, 1]))
            # Jacobian J[e, i, j] = dx_i / dxi_j = sum_a xl[e, a, i] * dN_dxi[j, a]
            J = np.einsum("eai,ja->eij", xl, dN_dxi)  # (nele, 2, 2)
            detJ = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
            if np.any(detJ <= 0.0):
                raise ValueError("Non-positive Jacobian determinant encountered in Q4 mesh.")
            inv_det = 1.0 / detJ
            # J^{-T} maps dN/dxi -> dN/dx: dN/dx = J^{-T} @ dN/dxi
            J_inv_T = np.empty_like(J)
            J_inv_T[:, 0, 0] = J[:, 1, 1] * inv_det
            J_inv_T[:, 0, 1] = -J[:, 1, 0] * inv_det
            J_inv_T[:, 1, 0] = -J[:, 0, 1] * inv_det
            J_inv_T[:, 1, 1] = J[:, 0, 0] * inv_det

            dN_dx_all[:, ipt, :, :] = np.einsum("eij,ja->eia", J_inv_T, dN_dxi)
            N_all[:, ipt, :] = N_gp[None, :]
            dvol_all[:, ipt] = thickness * detJ * qwts[ipt]

    elif nel == 3:
        order = 1 if int_pts is None else int_pts
        bary, qwts = triangle_quad_2d(order)
        lint = len(qwts)
        # Reference triangle derivatives matching interp2d_q3.m: N1=r, N2=s, N3=1-r-s
        dN_dxi = np.array([[1.0, 0.0, -1.0], [0.0, 1.0, -1.0]], dtype=np.float64)
        J = np.einsum("eai,ja->eij", xl, dN_dxi)  # (nele, 2, 2)
        detJ = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
        if np.any(detJ <= 0.0):
            raise ValueError("Non-positive Jacobian determinant encountered in T3 mesh.")
        inv_det = 1.0 / detJ
        J_inv_T = np.empty_like(J)
        J_inv_T[:, 0, 0] = J[:, 1, 1] * inv_det
        J_inv_T[:, 0, 1] = -J[:, 1, 0] * inv_det
        J_inv_T[:, 1, 0] = -J[:, 0, 1] * inv_det
        J_inv_T[:, 1, 1] = J[:, 0, 0] * inv_det
        dN_dx_const = np.einsum("eij,ja->eia", J_inv_T, dN_dxi)  # (nele, 2, 3)

        N_all = np.broadcast_to(bary[None, :, :], (nele, lint, 3)).copy()
        dN_dx_all = np.broadcast_to(dN_dx_const[:, None, :, :], (nele, lint, 2, 3)).copy()
        dvol_all = thickness * 0.5 * detJ[:, None] * qwts[None, :]
    else:
        raise ValueError(f"Unsupported 2D element with nel={nel} nodes (expected 3 or 4).")

    # Assemble Bm: (nele, lint, 4, 2*nel) matching get_element_data_topopt_2mesh.m
    Bm = np.zeros((nele, lint, 4, 2 * nel), dtype=np.float64)
    Bm[:, :, 0, 0::2] = dN_dx_all[:, :, 0, :]  # d u_x / dx
    Bm[:, :, 1, 1::2] = dN_dx_all[:, :, 0, :]  # d u_y / dx
    Bm[:, :, 2, 0::2] = dN_dx_all[:, :, 1, :]  # d u_x / dy
    Bm[:, :, 3, 1::2] = dN_dx_all[:, :, 1, :]  # d u_y / dy

    return ElementKinematics(
        connectivity=conn,
        lm=lm,
        dN_dx=dN_dx_all,
        N=N_all,
        Bm=Bm,
        dvol=dvol_all,
        nel=nel,
        lint=lint,
    )
