"""Radial Latin Hypercube Sampling and uniform grid dataset generation for FE2 surrogates.

Ports ``design_of_experiments.m``, ``lhs_sampling.m``, ``get_boundary_point.m``,
``uniform_grid_sampling_testset.m``, ``convert_lamb_theta_to_U.m``,
``strain_driven_analysis.m``, and ``run.m`` (Paper Section 4.1, Figs. 7–8).
"""

from __future__ import annotations

from typing import Dict, Tuple
import numpy as np

from fe2_surrogate.fea.homogenization import HomogenizationSolver, convert_fpa_to_cs_cm


def design_of_experiments(
    method: str, n: int, m: int, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Generate experimental sample points in [0, 1]^m (ports ``design_of_experiments.m``).

    Args:
        method: ``'mc'`` (Monte Carlo), ``'lmc'`` (Latin Hypercube), or ``'uf'`` (uniform factorial).
        n: number of samples (for ``'mc'``/``'lmc'``) or grid points per dimension (for ``'uf'``).
        m: dimensionality.
    """
    gen = np.random.default_rng() if rng is None else rng
    method_l = method.lower()
    if method_l == "mc":
        return gen.random((n, m))
    if method_l == "lmc":
        u = gen.random((n, m))
        nodes = np.empty((n, m), dtype=np.float64)
        for i in range(m):
            perm = gen.permutation(n) + 1  # 1..n
            nodes[:, i] = (perm - u[:, i]) / n
        return nodes
    if method_l == "uf":
        x1d = np.linspace(0.0, 1.0, n)
        grids = np.meshgrid(*([x1d] * m), indexing="ij")
        return np.column_stack([g.ravel() for g in grids])
    raise ValueError(f"Unsupported sampling method '{method}' (expected 'mc', 'lmc', or 'uf').")


def get_boundary_point(angle: float, lamb_min: float, lamb_max: float) -> Tuple[float, float]:
    """Intersect ray from (1, 1) at sweeping angle ``angle`` with box [lamb_min, lamb_max]^2.

    Exact port of ``get_boundary_point.m`` (Paper Fig. 7).
    """
    a, b = float(lamb_min), float(lamb_max)
    c, s = float(np.cos(angle)), float(np.sin(angle))

    if abs(angle) < 1e-15 or abs(angle - 2.0 * np.pi) < 1e-15:
        return b, 1.0
    if abs(angle - 0.5 * np.pi) < 1e-15:
        return 1.0, b
    if abs(angle - np.pi) < 1e-15:
        return a, 1.0
    if abs(angle - 1.5 * np.pi) < 1e-15:
        return 1.0, a

    eps = 1e-12
    # Left side: lamb1 = a
    if abs(c) > 1e-15:
        r = (a - 1.0) / c
        l2 = 1.0 + r * s
        if r > 0.0 and (a - eps) <= l2 <= (b + eps):
            return a, float(np.clip(l2, a, b))
        # Right side: lamb1 = b
        r = (b - 1.0) / c
        l2 = 1.0 + r * s
        if r > 0.0 and (a - eps) <= l2 <= (b + eps):
            return b, float(np.clip(l2, a, b))

    # Bottom side: lamb2 = a
    if abs(s) > 1e-15:
        r = (a - 1.0) / s
        l1 = 1.0 + r * c
        if r > 0.0 and (a - eps) <= l1 <= (b + eps):
            return float(np.clip(l1, a, b)), a
        # Top side: lamb2 = b
        r = (b - 1.0) / s
        l1 = 1.0 + r * c
        if r > 0.0 and (a - eps) <= l1 <= (b + eps):
            return float(np.clip(l1, a, b)), b

    raise RuntimeError(f"Failed to intersect ray angle={angle} with box [{a}, {b}]^2")


def convert_lambda_theta_to_U(samples: np.ndarray) -> np.ndarray:
    """Map principal stretch parameters ``(lambda1, lambda2, theta)`` to symmetric U = Q Lambda Q^T.

    Ports ``convert_lamb_theta_to_U.m`` (Paper Eq. 40).

    Args:
        samples: (3, n) or (n, 3) array with columns/rows ``(lamb1, lamb2, theta)``.
    Returns:
        U_sym: (n, 3) array of ``[U11, U21, U22]``.
    """
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, 3)
    elif arr.shape[0] == 3 and arr.shape[1] != 3:
        arr = arr.T
    lamb1, lamb2, theta = arr[:, 0], arr[:, 1], arr[:, 2]
    c = np.cos(theta)
    s = np.sin(theta)
    c2 = c * c
    s2 = s * s
    U11 = lamb1 * c2 + lamb2 * s2
    U22 = lamb1 * s2 + lamb2 * c2
    U21 = s * c * (lamb1 - lamb2)
    return np.column_stack([U11, U21, U22])


def generate_radial_lhs_paths(
    n_paths: int,
    lamb_min: float = 0.5,
    lamb_max: float = 2.0,
    nsteps_min: int = 20,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate radial loading path endpoints in ``(lamb1, lamb2, theta)`` and proportional step sizes.

    Ports ``lhs_sampling.m`` and path-length step scaling in ``run.m`` (Paper Section 4.1.1).

    Returns:
        endpoints: (n_paths, 3) array of ``[lamb1_end, lamb2_end, theta]``.
        step_sizes: (n_paths,) maximum load increment per path so step density is uniform.
    """
    rng = np.random.default_rng(seed)
    pts = design_of_experiments("lmc", n_paths, 2, rng=rng)
    angles = pts[:, 0] * (2.0 * np.pi)
    thetas = pts[:, 1] * (0.5 * np.pi)

    lamb1 = np.empty(n_paths, dtype=np.float64)
    lamb2 = np.empty(n_paths, dtype=np.float64)
    for i, ang in enumerate(angles):
        lamb1[i], lamb2[i] = get_boundary_point(float(ang), lamb_min, lamb_max)

    endpoints = np.column_stack([lamb1, lamb2, thetas])
    L_min = min(1.0 - lamb_min, lamb_max - 1.0)
    path_lengths = np.hypot(lamb1 - 1.0, lamb2 - 1.0)
    nsteps = (path_lengths / L_min) * nsteps_min
    step_sizes = 1.0 / np.maximum(nsteps, 1.0)
    return endpoints, step_sizes


def generate_uniform_test_grid(
    n_lambda: int = 100,
    n_theta: int = 100,
    lamb_min: float = 0.5,
    lamb_max: float = 2.0,
) -> np.ndarray:
    """Generate uniform grid in ``[lamb_min, lamb_max]^2 x [0, pi/2)`` (ports ``uniform_grid_sampling_testset.m``)."""
    lamb_vals = np.linspace(lamb_min, lamb_max, n_lambda)
    theta_vals = np.linspace(0.0, 0.5 * np.pi, n_theta, endpoint=False)
    l1, l2, th = np.meshgrid(lamb_vals, lamb_vals, theta_vals, indexing="xy")
    return np.column_stack([l1.ravel(), l2.ravel(), th.ravel()])


def generate_training_dataset(
    solver: HomogenizationSolver,
    n_paths: int = 20,
    lamb_min: float = 0.5,
    lamb_max: float = 2.0,
    nsteps_min: int = 10,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Run strain-driven radial-path homogenization to generate ``(Cmac, Smac, CMmac)`` training data.

    Ports ``run.m`` + ``strain_driven_analysis.m`` + ``Get_CS_from_FP.m``.
    """
    endpoints, step_sizes = generate_radial_lhs_paths(
        n_paths=n_paths,
        lamb_min=lamb_min,
        lamb_max=lamb_max,
        nsteps_min=nsteps_min,
        seed=seed,
    )
    U_sym = convert_lambda_theta_to_U(endpoints)

    C_list, S_list, CM_list, F_list, P_list = [], [], [], [], []
    failed_paths = 0
    for i in range(n_paths):
        F_vec = np.array([U_sym[i, 0], U_sym[i, 1], U_sym[i, 1], U_sym[i, 2]], dtype=np.float64)
        res = solver.solve(
            F_vec,
            record_all_steps=True,
            compute_step_tangents=True,
            max_incr_override=float(step_sizes[i]),
            ini_incr_override=float(step_sizes[i]),
        )
        if not res.converged:
            failed_paths += 1
        for st in res.steps:
            if st.A_mac is None:
                continue
            C_s, S_s, CM_s = convert_fpa_to_cs_cm(st.F_mac, st.P_mac, st.A_mac)
            C_list.append(C_s)
            S_list.append(S_s)
            CM_list.append(CM_s)
            F_list.append(st.F_mac)
            P_list.append(st.P_mac)

    return {
        "Cmac": np.asarray(C_list, dtype=np.float64),
        "Smac": np.asarray(S_list, dtype=np.float64),
        "CMmac": np.asarray(CM_list, dtype=np.float64),
        "Fmac": np.asarray(F_list, dtype=np.float64),
        "Pmac": np.asarray(P_list, dtype=np.float64),
        "endpoints": endpoints,
        "failed_paths": np.asarray([failed_paths], dtype=np.int64),
    }


def generate_testing_dataset(
    solver: HomogenizationSolver,
    samples_l1_l2_theta: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Run point-by-point RVE homogenization on testing samples ``(lamb1, lamb2, theta)``."""
    U_sym = convert_lambda_theta_to_U(samples_l1_l2_theta)
    n = U_sym.shape[0]
    C_arr = np.zeros((n, 3), dtype=np.float64)
    S_arr = np.zeros((n, 3), dtype=np.float64)
    CM_arr = np.zeros((n, 9), dtype=np.float64)
    converged = np.zeros(n, dtype=bool)

    for i in range(n):
        F_vec = np.array([U_sym[i, 0], U_sym[i, 1], U_sym[i, 1], U_sym[i, 2]], dtype=np.float64)
        res = solver.solve(F_vec, record_all_steps=False)
        converged[i] = res.converged
        C_arr[i], S_arr[i], CM_arr[i] = convert_fpa_to_cs_cm(F_vec, res.P_mac, res.A_mac)

    return {
        "Cmac": C_arr,
        "Smac": S_arr,
        "CMmac": CM_arr,
        "converged": converged,
    }
