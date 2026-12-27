"""Half Arch FE2 benchmark with Unit Cell 2 hexagonal flower RVE (Paper Section 5.2).

Exports ParaView ``.vtu``/``.pvd`` time series for the macroscopic arch (and mirrored full
arch option) as well as the deformed hexagonal leaf/flower RVE at Point A (Fig. 40).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from fe2_surrogate.benchmarks import DATA_DIR, REPO_ROOT, load_rve_solver, make_half_arch_solver
from fe2_surrogate.postprocess import (
    compute_field_relative_error,
    compute_principal_stretches,
    export_macro_series_vtu,
    export_rve_series_vtu,
)


def run_half_arch(
    mode: str = "dnn",
    output_dir: Path = REPO_ROOT / "results" / "half_arch",
    export_rve_point_a: bool = True,
) -> dict:
    ref = np.load(DATA_DIR / "reference" / "matlab_reference_curves.npz")
    solver = make_half_arch_solver(mode=mode, verbose=True)
    res = solver.solve()
    assert res.converged, "Half Arch benchmark failed to converge!"

    tip_disp = -res.node_displacement(13, 1)  # positive downward deflection
    loads = res.load_ratios()

    F_last = res.steps[-1].ele_strain
    P_last = res.steps[-1].ele_stress
    F_ref = ref["arch_homo_F_last"]
    P_ref = ref["arch_homo_P_last"]
    err_F = compute_field_relative_error(F_ref, F_last)
    err_P = compute_field_relative_error(P_ref, P_last)

    all_F = np.concatenate([st.ele_strain.reshape(-1, 4) for st in res.steps[1:]], axis=0)
    lambdas = compute_principal_stretches(all_F)

    print(
        f"\n[Half Arch | UC2 Hex Flower | {mode}] "
        f"Crown deflection = {tip_disp[-1]:.6f} (MATLAB DNN: {-ref['arch_ann_disp'][-1]:.6f}, "
        f"MATLAB Homo: {-ref['arch_homo_disp'][-1]:.6f}) | {res.elapsed_seconds:.2f}s"
    )
    print(
        f"  Field errors vs direct FE2: max(err_F)={err_F['max_pct']:.3f}% "
        f"(global L2={err_F['global_l2_pct']:.3f}%), "
        f"max(err_P)={err_P['max_pct']:.3f}% (global L2={err_P['global_l2_pct']:.3f}%)"
    )
    print(f"  Stretch envelope across all GPs & steps: [{lambdas.min():.4f}, {lambdas.max():.4f}]")

    pvd_macro = export_macro_series_vtu(
        res,
        output_dir / "macro",
        prefix="half_arch",
        reference_F_last=F_ref,
        reference_P_last=P_ref,
    )
    print(f"  Exported ParaView macro series -> {pvd_macro}")

    pvd_rve = None
    if export_rve_point_a:
        # Paper Figs. 35 & 40 Point A (elem 18 / 0-based 17, GP 1): column-major F = [1.2851, -0.0532, 0.0191, 0.8993]
        F_target_A = np.array([1.2851, -0.0532, 0.0191, 0.8993], dtype=np.float64)
        dists = np.linalg.norm(F_last.reshape(-1, 4) - F_target_A[None, :], axis=1)
        idx_a = int(np.argmin(dists))
        fv_A = F_last.reshape(-1, 4)[idx_a]
        F_A = np.array([[fv_A[0], fv_A[2]], [fv_A[1], fv_A[3]]], dtype=np.float64)
        rve_solver = load_rve_solver("uc2", ini_incr=0.1, max_incr=0.1)
        rve_res = rve_solver.solve(F_A, record_all_steps=True, max_incr_override=0.1, ini_incr_override=0.1)
        pvd_rve = export_rve_series_vtu(
            rve_solver, rve_res, output_dir / "rve_point_A", prefix="rve_flower_point_A", tile=(2, 2)
        )
        print(f"  Exported ParaView RVE Hex-Flower Point-A series (2x2 periodic) -> {pvd_rve}")

    return {
        "result": res,
        "tip_disp": tip_disp,
        "loads": loads,
        "err_F": err_F,
        "err_P": err_P,
        "lambdas": lambdas,
        "pvd_macro": pvd_macro,
        "pvd_rve": pvd_rve,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Half Arch FE2 benchmark with Hexagonal Flower RVE.")
    parser.add_argument("--mode", choices=["dnn", "homogenization"], default="dnn")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "half_arch")
    parser.add_argument("--no-rve", action="store_true")
    args = parser.parse_args()

    run_half_arch(mode=args.mode, output_dir=args.output_dir, export_rve_point_a=not args.no_rve)


if __name__ == "__main__":
    main()
