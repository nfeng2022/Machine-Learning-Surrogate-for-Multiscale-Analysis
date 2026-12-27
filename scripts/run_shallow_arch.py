"""Shallow Arch snap-through buckling FE2 benchmark with Unit Cell 1 (Paper Section 5.3).

Captures nonlinear snap-through instability under displacement control up to u_y = -40
and exports complete ParaView ``.vtu``/``.pvd`` time series for animation.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from fe2_surrogate.benchmarks import DATA_DIR, REPO_ROOT, make_shallow_arch_solver
from fe2_surrogate.postprocess import (
    compute_field_relative_error,
    compute_principal_stretches,
    export_macro_series_vtu,
)


def run_shallow_arch(
    mode: str = "dnn",
    output_dir: Path = REPO_ROOT / "results" / "shallow_arch",
) -> dict:
    ref = np.load(DATA_DIR / "reference" / "matlab_reference_curves.npz")
    solver = make_shallow_arch_solver(mode=mode, verbose=True)
    res = solver.solve()
    assert res.converged, "Shallow Arch snap-through benchmark failed to converge!"

    support_nodes = [1, 2, 3, 4, 5, 801, 802, 803, 804, 805]
    crown_disp = -res.node_displacement(405, 1)
    react_force = res.sum_reaction(support_nodes, 1)

    F_last = res.steps[-1].ele_strain
    P_last = res.steps[-1].ele_stress
    F_ref = ref["shallow_homo_F_last"]
    P_ref = ref["shallow_homo_P_last"]
    err_F = compute_field_relative_error(F_ref, F_last)
    err_P = compute_field_relative_error(P_ref, P_last)

    all_F = np.concatenate([st.ele_strain.reshape(-1, 4) for st in res.steps[1:]], axis=0)
    lambdas = compute_principal_stretches(all_F)

    peak_idx = int(np.argmax(react_force[: len(react_force) // 2]))
    valley_idx = peak_idx + int(np.argmin(react_force[peak_idx:]))
    print(
        f"\n[Shallow Arch Snap-Through | UC1 | {mode}] {res.nsteps} steps in {res.elapsed_seconds:.2f}s"
    )
    print(
        f"  Peak (State A) at step {peak_idx}: u={crown_disp[peak_idx]:.2f}, R={react_force[peak_idx]:.5f}"
    )
    print(
        f"  Trough (State B) at step {valley_idx}: u={crown_disp[valley_idx]:.2f}, R={react_force[valley_idx]:.5f}"
    )
    print(
        f"  Final (State C) at step {res.nsteps - 1}: u={crown_disp[-1]:.2f}, "
        f"R={react_force[-1]:.6f} (MATLAB DNN: {ref['shallow_ann_load'][-1]:.6f}, "
        f"MATLAB Homo: {ref['shallow_homo_load'][-1]:.6f})"
    )
    print(
        f"  Final field errors vs direct FE2: max(err_F)={err_F['max_pct']:.3f}%, "
        f"max(err_P)={err_P['max_pct']:.3f}% (global L2={err_P['global_l2_pct']:.3f}%)"
    )
    print(f"  Stretch envelope: [{lambdas.min():.4f}, {lambdas.max():.4f}]")

    pvd_macro = export_macro_series_vtu(
        res,
        output_dir / "macro",
        prefix="shallow_arch",
        reference_F_last=F_ref,
        reference_P_last=P_ref,
    )
    print(f"  Exported ParaView macro series -> {pvd_macro}")

    return {
        "result": res,
        "crown_disp": crown_disp,
        "react_force": react_force,
        "err_F": err_F,
        "err_P": err_P,
        "lambdas": lambdas,
        "pvd_macro": pvd_macro,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Shallow Arch snap-through FE2 benchmark.")
    parser.add_argument("--mode", choices=["dnn", "homogenization"], default="dnn")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "shallow_arch")
    args = parser.parse_args()

    run_shallow_arch(mode=args.mode, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
