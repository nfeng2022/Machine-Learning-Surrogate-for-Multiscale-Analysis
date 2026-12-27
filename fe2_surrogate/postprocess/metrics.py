"""Field post-processing, error statistics, principal stretches, and nodal smoothing.

Ports ``compute_error_statistics.m``, ``stretch_poisson_macro.m``, and
Gauss-point-to-node field extrapolation/averaging.
"""

from __future__ import annotations

from typing import Dict, Tuple
import numpy as np


def compute_principal_stretches(F_vec: np.ndarray) -> np.ndarray:
    """Compute sorted principal stretch ratios (lambda_1 <= lambda_2) from column-major F.

    Args:
        F_vec: (..., 4) array with [F11, F21, F12, F22].
    Returns:
        lambdas: (..., 2) array of principal stretches.
    """
    shape = F_vec.shape[:-1]
    fv = F_vec.reshape(-1, 4)
    # C = F^T F for column-major [F11, F21, F12, F22]
    C11 = fv[:, 0] ** 2 + fv[:, 1] ** 2
    C22 = fv[:, 2] ** 2 + fv[:, 3] ** 2
    C12 = fv[:, 0] * fv[:, 2] + fv[:, 1] * fv[:, 3]
    tr = C11 + C22
    disc = np.sqrt(np.maximum((C11 - C22) ** 2 + 4.0 * C12**2, 0.0))
    l1 = np.sqrt(np.maximum(0.5 * (tr - disc), 1e-15))
    l2 = np.sqrt(np.maximum(0.5 * (tr + disc), 1e-15))
    return np.column_stack([l1, l2]).reshape(*shape, 2)


def compute_cauchy_and_von_mises(
    F_vec: np.ndarray, P_vec: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Jacobian J = det(F), Cauchy stress sigma = (1/J) P F^T, and 2D von Mises stress.

    Args:
        F_vec: (..., 4) column-major [F11, F21, F12, F22]
        P_vec: (..., 4) column-major [P11, P21, P12, P22]
    Returns:
        J:         (...,)
        sigma:     (..., 3) symmetric [s11, s22, s12]
        von_mises: (...,)   in-plane von Mises equivalent stress
    """
    shape = F_vec.shape[:-1]
    fv = F_vec.reshape(-1, 4)
    pv = P_vec.reshape(-1, 4)

    J = fv[:, 0] * fv[:, 3] - fv[:, 1] * fv[:, 2]
    invJ = 1.0 / np.where(np.abs(J) > 1e-15, J, 1.0)

    # P F^T components (P = [[p0, p2], [p1, p3]], F = [[f0, f2], [f1, f3]])
    s11 = (pv[:, 0] * fv[:, 0] + pv[:, 2] * fv[:, 2]) * invJ
    s22 = (pv[:, 1] * fv[:, 1] + pv[:, 3] * fv[:, 3]) * invJ
    s12 = 0.5 * ((pv[:, 0] * fv[:, 1] + pv[:, 2] * fv[:, 3]) + (pv[:, 1] * fv[:, 0] + pv[:, 3] * fv[:, 2])) * invJ
    vm = np.sqrt(np.maximum(s11**2 - s11 * s22 + s22**2 + 3.0 * s12**2, 0.0))

    sigma = np.column_stack([s11, s22, s12]).reshape(*shape, 3)
    return J.reshape(shape), sigma, vm.reshape(shape)


def compute_field_relative_error(
    reference: np.ndarray,
    predicted: np.ndarray,
    val_zero: float = 1e-5,
) -> Dict[str, np.ndarray | float]:
    """Compute pointwise L2 relative error statistics matching ``compute_error_statistics.m`` (Eq. 39).

    Args:
        reference: (..., d) reference tensor vectors (e.g. from direct homogenization)
        predicted: (..., d) surrogate tensor vectors
        val_zero:  threshold below which zero-reference points are masked cleanly

    Returns:
        Dictionary with ``rel_err`` (fraction), ``rel_err_pct`` (%), ``max_pct``,
        ``median_pct``, ``mean_pct``, ``p95_pct``, ``global_l2_pct``.
    """
    ref = reference.reshape(-1, reference.shape[-1])
    pred = predicted.reshape(-1, predicted.shape[-1])

    ref_norm = np.linalg.norm(ref, axis=1)
    pred_norm = np.linalg.norm(pred, axis=1)
    diff_norm = np.linalg.norm(ref - pred, axis=1)

    rel_err = np.zeros_like(ref_norm)
    valid = ref_norm >= val_zero
    rel_err[valid] = diff_norm[valid] / ref_norm[valid]

    near_zero = ~valid
    if np.any(near_zero):
        rel_err[near_zero] = np.where(pred_norm[near_zero] < 10.0 * val_zero, 0.0, 1.0)

    rel_pct = 100.0 * rel_err
    global_l2_pct = 100.0 * float(np.linalg.norm(ref - pred) / max(np.linalg.norm(ref), 1e-15))

    return {
        "rel_err": rel_err,
        "rel_err_pct": rel_pct,
        "max_pct": float(np.max(rel_pct)),
        "median_pct": float(np.median(rel_pct)),
        "mean_pct": float(np.mean(rel_pct)),
        "p95_pct": float(np.percentile(rel_pct, 95)),
        "global_l2_pct": global_l2_pct,
    }


def smooth_gp_field_to_nodes(
    connectivity: np.ndarray,
    gp_values: np.ndarray,
    nnodes: int,
) -> np.ndarray:
    """Project Gauss-point scalar or vector fields to mesh nodes by element-averaged nodal smoothing.

    For Q4 (4 GPs) extrapolates via bilinear GP-to-node matrix ``inv(N_gp)`` when ``lint == 4``
    and averages across elements sharing each node; for T3 or general ``lint``, averages element
    means across adjacent elements.

    Args:
        connectivity: (nele, nel) 0-indexed connectivity.
        gp_values:    (nele, lint) or (nele, lint, k) field values at Gauss points.
        nnodes:       total number of mesh nodes.
    """
    is_scalar = gp_values.ndim == 2
    vals = gp_values[:, :, None] if is_scalar else gp_values
    nele, lint, k = vals.shape
    nel = connectivity.shape[1]

    if nel == 4 and lint == 4:
        # Exact bilinear extrapolation from 2x2 Gauss points (-g,-g),(+g,-g),(+g,+g),(-g,+g) to Q4 nodes
        s3 = np.sqrt(3.0)
        a = 1.0 + 0.5 * s3
        b = -0.5
        c = 1.0 - 0.5 * s3
        extrap = np.array(
            [
                [a, b, c, b],
                [b, a, b, c],
                [c, b, a, b],
                [b, c, b, a],
            ],
            dtype=np.float64,
        )
        # (nele, 4_nodes, k)
        elem_nodal = np.einsum("al,elk->eak", extrap, vals)
    else:
        elem_mean = vals.mean(axis=1, keepdims=True)  # (nele, 1, k)
        elem_nodal = np.broadcast_to(elem_mean, (nele, nel, k))

    nodal_sum = np.zeros((nnodes, k), dtype=np.float64)
    nodal_cnt = np.zeros(nnodes, dtype=np.float64)
    flat_nodes = connectivity.reshape(-1)
    np.add.at(nodal_cnt, flat_nodes, 1.0)
    for comp in range(k):
        np.add.at(nodal_sum[:, comp], flat_nodes, elem_nodal[:, :, comp].reshape(-1))

    nodal_avg = nodal_sum / np.maximum(nodal_cnt[:, None], 1.0)
    return nodal_avg[:, 0] if is_scalar else nodal_avg
