"""Verification tests for radial LHS sampling, uniform grid, and dataset generation."""

from __future__ import annotations

import numpy as np

from fe2_surrogate.benchmarks import load_rve_solver
from fe2_surrogate.data_generation import (
    convert_lambda_theta_to_U,
    design_of_experiments,
    generate_radial_lhs_paths,
    generate_training_dataset,
    generate_uniform_test_grid,
    get_boundary_point,
)
from fe2_surrogate.fea.homogenization import convert_fpa_to_cs_cm
from fe2_surrogate.surrogate import push_forward_stress_tangent


def test_radial_boundary_intersection_and_lhs() -> None:
    """Verify all ray-box intersections lie exactly on the box boundary [0.5, 2.0]^2."""
    a, b = 0.5, 2.0
    assert get_boundary_point(0.0, a, b) == (b, 1.0)
    assert get_boundary_point(0.5 * np.pi, a, b) == (1.0, b)
    assert get_boundary_point(np.pi, a, b) == (a, 1.0)
    assert get_boundary_point(1.5 * np.pi, a, b) == (1.0, a)

    endpoints, step_sizes = generate_radial_lhs_paths(n_paths=200, lamb_min=a, lamb_max=b, nsteps_min=20, seed=123)
    assert endpoints.shape == (200, 3)
    assert np.all((endpoints[:, 0] >= a - 1e-12) & (endpoints[:, 0] <= b + 1e-12))
    assert np.all((endpoints[:, 1] >= a - 1e-12) & (endpoints[:, 1] <= b + 1e-12))
    assert np.all((endpoints[:, 2] >= 0.0) & (endpoints[:, 2] < 0.5 * np.pi))

    # Every endpoint must lie on at least one side of the box
    on_boundary = (
        np.isclose(endpoints[:, 0], a)
        | np.isclose(endpoints[:, 0], b)
        | np.isclose(endpoints[:, 1], a)
        | np.isclose(endpoints[:, 1], b)
    )
    assert np.all(on_boundary)
    assert np.all((step_sizes > 0.0) & (step_sizes <= 1.0 / 20.0 + 1e-12))


def test_uniform_grid_and_doe_and_roundtrip() -> None:
    pts_lmc = design_of_experiments("lmc", 50, 2, rng=np.random.default_rng(0))
    assert pts_lmc.shape == (50, 2)
    assert np.all((pts_lmc >= 0.0) & (pts_lmc <= 1.0))

    grid = generate_uniform_test_grid(n_lambda=4, n_theta=5, lamb_min=0.5, lamb_max=2.0)
    assert grid.shape == (4 * 4 * 5, 3)

    U_sym = convert_lambda_theta_to_U(grid)
    assert U_sym.shape == (80, 3)
    # Eigenvalues of symmetric U must equal (lambda1, lambda2)
    for k in (0, 17, 79):
        U_mat = np.array([[U_sym[k, 0], U_sym[k, 1]], [U_sym[k, 1], U_sym[k, 2]]])
        eigs = np.sort(np.linalg.eigvalsh(U_mat))
        expected = np.sort(grid[k, :2])
        assert np.allclose(eigs, expected, atol=1e-12)

    # Roundtrip push_forward -> convert_fpa_to_cs_cm
    F = np.array([[1.18, 0.12], [-0.05, 0.91]])
    S_sym = np.array([15.2, -3.4, 8.7])
    dS_dC = np.array([[120.0, 15.0, 22.0], [15.0, 45.0, -8.0], [22.0, -8.0, 95.0]])
    P_v, A_m = push_forward_stress_tangent(F, S_sym, dS_dC.reshape(-1, order="F"))
    C_back, S_back, CM_back = convert_fpa_to_cs_cm(F.reshape(-1, order="F"), P_v, A_m)
    C_true = F.T @ F
    assert np.allclose(C_back, [C_true[0, 0], C_true[1, 0], C_true[1, 1]], atol=1e-12)
    assert np.allclose(S_back, S_sym, atol=1e-12)
    assert np.allclose(CM_back.reshape((3, 3), order="F"), dS_dC, atol=1e-11)


def test_mini_training_dataset_generation() -> None:
    """Smoke test full radial-path RVE training data generation pipeline."""
    solver = load_rve_solver("uc1")
    ds = generate_training_dataset(solver, n_paths=2, lamb_min=0.85, lamb_max=1.15, nsteps_min=3, seed=7)
    assert ds["Cmac"].shape[0] >= 6
    assert ds["Cmac"].shape[1] == 3
    assert ds["Smac"].shape[1] == 3
    assert ds["CMmac"].shape[1] == 9
    assert int(ds["failed_paths"][0]) == 0
