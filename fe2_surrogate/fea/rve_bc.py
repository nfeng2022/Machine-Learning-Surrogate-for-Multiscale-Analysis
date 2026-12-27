"""Periodic boundary conditions and Lagrange-multiplier constraints for 2D RVEs.

Ports ``assign_dof_unitcell.m`` supporting all six RVE geometries:
    - ``rectangular`` (Unit Cell 1: 3-phase square/ellipse/circle RVE)
    - ``rectangular_nocnode``
    - ``hexagonal`` (Unit Cell 2: 2-phase leaf/flower hexagonal RVE)
    - ``hexagonal_vertical``
    - ``parallelogram``
    - ``parallelogram_nocnode``
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp

from fe2_surrogate.io.mesh_reader import MeshData


@dataclass
class PeriodicRVE:
    """Periodic boundary pairing and sparse constraint matrices for a 2D RVE."""

    rve_shape: str
    ndof: int
    ntotal: int
    node_fix: int
    cnode_pair: np.ndarray  # (n_c, 2) 0-indexed [neg, pos]
    snode_pair: np.ndarray  # (n_s, 2) 0-indexed [neg, pos]
    all_pairs: np.ndarray   # (n_pair, 2)
    L1: np.ndarray          # (2,) primary periodic lattice vector 1
    L2: np.ndarray          # (2,) primary periodic lattice vector 2
    volume: float           # |L1 x L2| * thickness
    thickness: float
    M1: sp.csc_matrix       # (2, ndof) rigid-body translation constraint
    M2: sp.csc_matrix       # (2*n_pair, ndof) periodic fluctuation constraint
    Lmat: sp.csc_matrix     # (2*n_pair, 4) lattice pair offsets for P_bar = Lmat^T mu / Vol
    Lmat00: sp.csc_matrix   # (ntotal, 4) padded [0; 0; Lmat] for A_bar = -Lmat00^T J^{-1} Lmat00 / Vol


def _collinear_nodes(coords: np.ndarray, p1: np.ndarray, p2: np.ndarray, tola: float) -> np.ndarray:
    """Return 0-indexed node IDs collinear with segment (p1, p2) within area tolerance ``tola``."""
    v = p2 - p1
    dx = coords[:, 0] - p1[0]
    dy = coords[:, 1] - p1[1]
    area2 = np.abs(v[0] * dy - v[1] * dx)
    return np.flatnonzero(area2 < tola)


def build_periodic_rve(mesh: MeshData, rve_shape: str, thickness: float = 1.0, tol: float = 1e-6) -> PeriodicRVE:
    """Identify periodic boundary node pairs and assemble constraint matrices.

    Matches the exact pairing, sign conventions, and column-major vector ordering
    of ``assign_dof_unitcell.m``.
    """
    coords = mesh.coords
    nnodes = mesh.nnodes
    nele = mesh.nele
    ndof = mesh.ndof
    shape_key = rve_shape.lower()

    xmin, xmax = float(coords[:, 0].min()), float(coords[:, 0].max())
    ymin, ymax = float(coords[:, 1].min()), float(coords[:, 1].max())

    if shape_key in ("rectangular", "rectangular_nocnode"):
        node_L = np.flatnonzero(np.abs(coords[:, 0] - xmin) < tol)
        node_L = node_L[np.argsort(coords[node_L, 1])]
        node_R = np.flatnonzero(np.abs(coords[:, 0] - xmax) < tol)
        node_R = node_R[np.argsort(coords[node_R, 1])]
        node_B = np.flatnonzero(np.abs(coords[:, 1] - ymin) < tol)
        node_B = node_B[np.argsort(coords[node_B, 0])]
        node_T = np.flatnonzero(np.abs(coords[:, 1] - ymax) < tol)
        node_T = node_T[np.argsort(coords[node_T, 0])]

        if len(node_L) != len(node_R) or len(node_B) != len(node_T):
            raise ValueError("Opposite boundary sides of rectangular RVE have mismatched node counts.")

        node_fix = int(node_L[0])
        if shape_key == "rectangular":
            cnode_pair = np.array(
                [
                    [node_L[0], node_R[0]],
                    [node_L[0], node_T[-1]],
                    [node_L[0], node_T[0]],
                ],
                dtype=np.int64,
            )
            snode_pair = np.vstack(
                [
                    np.column_stack([node_B[1:-1], node_T[1:-1]]),
                    np.column_stack([node_L[1:-1], node_R[1:-1]]),
                ]
            ).astype(np.int64)
        else:
            cnode_pair = np.empty((0, 2), dtype=np.int64)
            snode_pair = np.vstack(
                [
                    np.column_stack([node_B, node_T]),
                    np.column_stack([node_L, node_R]),
                ]
            ).astype(np.int64)

        L1 = np.array([xmax - xmin, 0.0], dtype=np.float64)
        L2 = np.array([0.0, ymax - ymin], dtype=np.float64)

    elif shape_key == "hexagonal":
        #    5---4
        #   /     \
        #  6       3   Primary periodic vectors: L1 (1->5), L2 (1->3)
        #   \     /
        #    1---2
        node_B = np.flatnonzero(np.abs(coords[:, 1] - ymin) < tol)
        node_B = node_B[np.argsort(coords[node_B, 0])]
        node_T = np.flatnonzero(np.abs(coords[:, 1] - ymax) < tol)
        node_T = node_T[np.argsort(coords[node_T, 0])]
        node3 = int(np.argmax(coords[:, 0]))
        node6 = int(np.argmin(coords[:, 0]))
        node_c = np.array([node_B[0], node_B[-1], node3, node_T[-1], node_T[0], node6], dtype=np.int64)

        L1 = coords[node_c[4]] - coords[node_c[0]]
        L2 = coords[node_c[2]] - coords[node_c[0]]
        L_edge = float(np.linalg.norm(L1)) / np.sqrt(3.0)
        tola = 1e-2 * (0.5 * L_edge**2 / np.sqrt(nele))

        s23 = _collinear_nodes(coords, coords[node_c[1]], coords[node_c[2]], tola)
        s23 = s23[np.argsort(coords[s23, 1])]
        s34 = _collinear_nodes(coords, coords[node_c[2]], coords[node_c[3]], tola)
        s34 = s34[np.argsort(coords[s34, 1])]
        s56 = _collinear_nodes(coords, coords[node_c[4]], coords[node_c[5]], tola)
        s56 = s56[np.argsort(coords[s56, 1])[::-1]]
        s61 = _collinear_nodes(coords, coords[node_c[5]], coords[node_c[0]], tola)
        s61 = s61[np.argsort(coords[s61, 1])[::-1]]

        if len(node_B) != len(node_T) or len(s23) != len(s56) or len(s34) != len(s61):
            raise ValueError(
                f"Hexagonal RVE opposite sides mismatch: B/T={len(node_B)}/{len(node_T)}, "
                f"23/56={len(s23)}/{len(s56)}, 34/61={len(s34)}/{len(s61)}"
            )

        node_fix = int(node_c[0])
        cnode_pair = np.array(
            [
                [node_c[0], node_c[4]],
                [node_c[5], node_c[3]],
                [node_c[0], node_c[2]],
                [node_c[5], node_c[1]],
            ],
            dtype=np.int64,
        )
        snode_pair = np.vstack(
            [
                np.column_stack([node_B[1:-1], node_T[1:-1]]),
                np.column_stack([s61[-2:0:-1], s34[1:-1]]),
                np.column_stack([s56[-2:0:-1], s23[1:-1]]),
            ]
        ).astype(np.int64)

    elif shape_key == "hexagonal_vertical":
        node_L = np.flatnonzero(np.abs(coords[:, 0] - xmin) < tol)
        node_L = node_L[np.argsort(coords[node_L, 1])]
        node_R = np.flatnonzero(np.abs(coords[:, 0] - xmax) < tol)
        node_R = node_R[np.argsort(coords[node_R, 1])]
        node5 = int(np.argmax(coords[:, 1]))
        node2 = int(np.argmin(coords[:, 1]))
        node_c = np.array([node_L[0], node2, node_R[0], node_R[-1], node5, node_L[-1]], dtype=np.int64)

        L1 = coords[node_c[4]] - coords[node_c[0]]
        L2 = coords[node_c[2]] - coords[node_c[0]]
        L_edge = float(np.linalg.norm(L1)) / np.sqrt(3.0)
        tola = 1e-2 * (0.5 * L_edge**2 / np.sqrt(nele))

        s12 = _collinear_nodes(coords, coords[node_c[0]], coords[node_c[1]], tola)
        s12 = s12[np.argsort(coords[s12, 1])[::-1]]
        s23 = _collinear_nodes(coords, coords[node_c[1]], coords[node_c[2]], tola)
        s23 = s23[np.argsort(coords[s23, 1])]
        s45 = _collinear_nodes(coords, coords[node_c[3]], coords[node_c[4]], tola)
        s45 = s45[np.argsort(coords[s45, 1])]
        s56 = _collinear_nodes(coords, coords[node_c[4]], coords[node_c[5]], tola)
        s56 = s56[np.argsort(coords[s56, 1])[::-1]]

        if len(node_L) != len(node_R) or len(s23) != len(s56) or len(s12) != len(s45):
            raise ValueError("Hexagonal vertical RVE opposite sides have mismatched node counts.")

        node_fix = int(node_c[0])
        cnode_pair = np.array(
            [
                [node_c[0], node_c[4]],
                [node_c[1], node_c[3]],
                [node_c[0], node_c[2]],
                [node_c[1], node_c[5]],
            ],
            dtype=np.int64,
        )
        snode_pair = np.vstack(
            [
                np.column_stack([node_L[1:-1], node_R[1:-1]]),
                np.column_stack([s23[1:-1], s56[-2:0:-1]]),
                np.column_stack([s12[-2:0:-1], s45[1:-1]]),
            ]
        ).astype(np.int64)

    elif shape_key == "parallelogram":
        node_B = np.flatnonzero(np.abs(coords[:, 1] - ymin) < tol)
        node_B = node_B[np.argsort(coords[node_B, 0])]
        node_T = np.flatnonzero(np.abs(coords[:, 1] - ymax) < tol)
        node_T = node_T[np.argsort(coords[node_T, 0])]
        node_c = np.array([node_B[0], node_B[-1], node_T[-1], node_T[0]], dtype=np.int64)
        L1 = coords[node_c[1]] - coords[node_c[0]]
        L2 = coords[node_c[3]] - coords[node_c[0]]
        tola = 1e-2 * (0.5 * float(np.linalg.norm(L1)) ** 2 / np.sqrt(nele))

        s14 = _collinear_nodes(coords, coords[node_c[0]], coords[node_c[3]], tola)
        s14 = s14[np.argsort(coords[s14, 1])]
        s23 = _collinear_nodes(coords, coords[node_c[1]], coords[node_c[2]], tola)
        s23 = s23[np.argsort(coords[s23, 1])]

        node_fix = int(node_c[0])
        cnode_pair = np.array(
            [[node_c[0], node_c[1]], [node_c[0], node_c[2]], [node_c[0], node_c[3]]],
            dtype=np.int64,
        )
        snode_pair = np.vstack(
            [
                np.column_stack([node_B[1:-1], node_T[1:-1]]),
                np.column_stack([s14[1:-1], s23[1:-1]]),
            ]
        ).astype(np.int64)

    elif shape_key == "parallelogram_nocnode":
        bsets = mesh.boundary_node_sets
        node_B = bsets["bottom"][np.argsort(coords[bsets["bottom"], 0])]
        node_T = bsets["top"][np.argsort(coords[bsets["top"], 0])]
        s14 = bsets["left"][np.argsort(coords[bsets["left"], 1])]
        s23 = bsets["right"][np.argsort(coords[bsets["right"], 1])]
        L1 = coords[s23[0]] - coords[s14[0]]
        L2 = coords[node_T[0]] - coords[node_B[0]]
        node_fix = int(s14[0])
        cnode_pair = np.empty((0, 2), dtype=np.int64)
        snode_pair = np.vstack(
            [np.column_stack([node_B, node_T]), np.column_stack([s14, s23])]
        ).astype(np.int64)
    else:
        raise ValueError(f"Unsupported rve_shape='{rve_shape}'")

    all_pairs = np.vstack([cnode_pair, snode_pair]) if len(cnode_pair) > 0 else snode_pair
    n_pair = len(all_pairs)
    ntotal = ndof + 2 + 2 * n_pair

    # M1 (2 x ndof): -u_fix = 0  (exact sign matching assign_dof_unitcell.m)
    M1 = sp.csc_matrix(
        (-np.ones(2, dtype=np.float64), (np.array([0, 1]), np.array([2 * node_fix, 2 * node_fix + 1]))),
        shape=(2, ndof),
    )

    # M2 (2*n_pair x ndof): +u_neg - u_pos = -L*(F - I)  (exact sign matching assign_dof_unitcell.m)
    pair_rows = np.arange(2 * n_pair, dtype=np.int64)
    neg_dofs = np.empty(2 * n_pair, dtype=np.int64)
    pos_dofs = np.empty(2 * n_pair, dtype=np.int64)
    neg_dofs[0::2] = 2 * all_pairs[:, 0]
    neg_dofs[1::2] = 2 * all_pairs[:, 0] + 1
    pos_dofs[0::2] = 2 * all_pairs[:, 1]
    pos_dofs[1::2] = 2 * all_pairs[:, 1] + 1

    m2_rows = np.concatenate([pair_rows, pair_rows])
    m2_cols = np.concatenate([neg_dofs, pos_dofs])
    m2_vals = np.concatenate([np.ones(2 * n_pair, dtype=np.float64), -np.ones(2 * n_pair, dtype=np.float64)])
    M2 = sp.csc_matrix((m2_vals, (m2_rows, m2_cols)), shape=(2 * n_pair, ndof))

    # Lmat (2*n_pair x 4): maps column-major [F11-1, F21, F12, F22-1] to (F-I) @ L_q
    L_diff = coords[all_pairs[:, 1]] - coords[all_pairs[:, 0]]  # (n_pair, 2): [Lx, Ly]
    l_rows = np.repeat(np.arange(2 * n_pair, dtype=np.int64), 2)
    l_cols = np.tile(np.array([0, 2, 1, 3], dtype=np.int64), n_pair)
    l_vals = np.repeat(L_diff, 2, axis=0).reshape(-1)
    Lmat = sp.csc_matrix((l_vals, (l_rows, l_cols)), shape=(2 * n_pair, 4))
    Lmat00 = sp.csc_matrix((l_vals, (l_rows + ndof + 2, l_cols)), shape=(ntotal, 4))

    volume = abs(float(L1[0] * L2[1] - L1[1] * L2[0])) * thickness

    return PeriodicRVE(
        rve_shape=rve_shape,
        ndof=ndof,
        ntotal=ntotal,
        node_fix=node_fix,
        cnode_pair=cnode_pair,
        snode_pair=snode_pair,
        all_pairs=all_pairs,
        L1=L1,
        L2=L2,
        volume=volume,
        thickness=thickness,
        M1=M1,
        M2=M2,
        Lmat=Lmat,
        Lmat00=Lmat00,
    )
