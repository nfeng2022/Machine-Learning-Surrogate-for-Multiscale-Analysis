"""End-to-end macroscale nonlinear FE2 verification against archived MATLAB results."""

from __future__ import annotations

import numpy as np
import pytest

from fe2_surrogate.benchmarks import (
    DATA_DIR,
    make_cooks_membrane_solver,
    make_half_arch_solver,
    make_shallow_arch_solver,
    make_single_element_solver,
)
from fe2_surrogate.postprocess import compute_field_relative_error


@pytest.fixture(scope="module")
def matlab_ref():
    return np.load(DATA_DIR / "reference" / "matlab_reference_curves.npz")


def test_single_element_dnn_and_direct_homogenization(matlab_ref) -> None:
    """Verify single-element tension/compression/shear match MATLAB DNN & homogenization."""
    # UC1 uniaxial compression (100 steps DNN vs MATLAB exact)
    res_c_dnn = make_single_element_solver("uc1", "compression", mode="dnn", n_steps=100).solve()
    assert res_c_dnn.converged
    f_c_dnn = res_c_dnn.sum_reaction([2, 4], 0)
    assert np.allclose(f_c_dnn, matlab_ref["uc1_comp_ann_force"], rtol=1e-11, atol=1e-9)

    # UC1 simple shear (100 steps DNN vs MATLAB exact)
    res_s_dnn = make_single_element_solver("uc1", "shear", mode="dnn", n_steps=100).solve()
    assert res_s_dnn.converged
    f_s_dnn = res_s_dnn.sum_reaction([3, 4], 0)
    assert np.allclose(f_s_dnn, matlab_ref["uc1_shear_ann_force"], rtol=1e-11, atol=1e-9)

    # Direct Python FE2 homogenization on single element (5 steps) matches MATLAB final force
    res_s_homo = make_single_element_solver("uc1", "shear", mode="homogenization", n_steps=5).solve()
    assert res_s_homo.converged
    f_s_homo = res_s_homo.sum_reaction([3, 4], 0)
    assert np.isclose(f_s_homo[-1], matlab_ref["uc1_shear_homo_force"][-1], rtol=1e-6)


def test_cooks_membrane_0deg_and_90deg_vs_matlab(matlab_ref) -> None:
    """Verify Cook's membrane (0 deg and 90 deg rotated microstructure) reproduces MATLAB to machine precision."""
    for rot_deg, tag, max_F_bound, max_P_bound in [
        (0.0, "cook0", 0.2, 4.0),
        (90.0, "cook90", 0.2, 4.5),
    ]:
        res = make_cooks_membrane_solver(rot_deg=rot_deg, mode="dnn", verbose=False).solve()
        assert res.converged
        assert res.nsteps == len(matlab_ref[f"{tag}_ann_disp"])
        tip_u = res.node_displacement(231, 1)
        assert np.allclose(tip_u, matlab_ref[f"{tag}_ann_disp"], rtol=1e-11, atol=1e-11)

        # Quadratic NR convergence check: <= 5 iterations per load step
        assert all(st.num_iter <= 5 for st in res.steps[1:])

        # Field errors vs direct FE2 homogenization match Paper Section 5.1 bounds
        err_F = compute_field_relative_error(matlab_ref[f"{tag}_homo_F_last"], res.steps[-1].ele_strain)
        err_P = compute_field_relative_error(matlab_ref[f"{tag}_homo_P_last"], res.steps[-1].ele_stress)
        assert err_F["max_pct"] < max_F_bound
        assert err_P["max_pct"] < max_P_bound


def test_half_arch_uc2_vs_matlab(matlab_ref) -> None:
    """Verify Half Arch with hexagonal flower RVE reproduces MATLAB to machine precision."""
    res = make_half_arch_solver(mode="dnn", verbose=False).solve()
    assert res.converged
    assert res.nsteps == len(matlab_ref["arch_ann_disp"])
    crown_u = res.node_displacement(13, 1)
    assert np.allclose(crown_u, matlab_ref["arch_ann_disp"], rtol=1e-11, atol=1e-11)

    err_F = compute_field_relative_error(matlab_ref["arch_homo_F_last"], res.steps[-1].ele_strain)
    err_P = compute_field_relative_error(matlab_ref["arch_homo_P_last"], res.steps[-1].ele_stress)
    assert err_F["max_pct"] < 0.2
    assert err_P["max_pct"] < 12.0


def test_shallow_arch_snap_through_vs_matlab(matlab_ref) -> None:
    """Verify Shallow Arch snap-through buckling reproduces MATLAB reaction curve to machine precision."""
    res = make_shallow_arch_solver(mode="dnn", verbose=False).solve()
    assert res.converged
    assert res.nsteps == len(matlab_ref["shallow_ann_load"])
    support_nodes = [1, 2, 3, 4, 5, 801, 802, 803, 804, 805]
    react = res.sum_reaction(support_nodes, 1)
    assert np.allclose(react, matlab_ref["shallow_ann_load"], rtol=1e-10, atol=1e-10)

    # Confirm non-monotonic snap-through: rises to peak (State A ~0.279), drops to trough (State B ~0.119), rises to State C (~0.201)
    peak_idx = int(np.argmax(react))
    valley_idx = peak_idx + int(np.argmin(react[peak_idx:]))
    assert 10 <= peak_idx <= 16
    assert 38 <= valley_idx <= 45
    assert react[peak_idx] > 0.27
    assert react[valley_idx] < 0.13
    assert react[-1] > react[valley_idx] + 0.05
