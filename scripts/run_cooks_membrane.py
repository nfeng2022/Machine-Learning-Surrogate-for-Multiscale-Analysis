"""Cook's membrane FE2 benchmark with 0-deg and 90-deg microstructure rotation (Paper Section 5.1).

Exports ParaView ``.vtu``/``.pvd`` time series for both macroscopic deformations and the
zoomed-in microscale RVE at integration point A (Figs. 29 & 34).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from fe2_surrogate.benchmarks import (
    DATA_DIR,
    REPO_ROOT,
    load_rve_solver,
    make_cooks_membrane_solver,
)
from fe2_surrogate.postprocess import (
    compute_field_relative_error,
    compute_principal_stretches,
    export_macro_series_vtu,
    export_rve_series_vtu,
)
from fe2_surrogate.surrogate import rotate_deformation_gradient


def run_cooks_membrane(
    rot_deg: float = 0.0,
    mode: str = "dnn",
    output_dir: Path = REPO_ROOT / "results" / "cooks_membrane",
    export_rve_point_a: bool = True,
) -> dict:
    ref = np.load(DATA_DIR / "reference" / "matlab_reference_curves.npz")
    tag = "cook90" if abs(rot_deg - 90.0) < 1e-6 else "cook0"

    solver = make_cooks_membrane_solver(rot_deg=rot_deg, mode=mode, verbose=True)
    res = solver.solve()
    assert res.converged, f"Cook's membrane (rot={rot_deg} deg) failed to converge!"

    tip_disp = res.node_displacement(231, 1)
    loads = res.load_ratios()

    F_last = res.steps[-1].ele_strain
    P_last = res.steps[-1].ele_stress
    F_ref = ref[f"{tag}_homo_F_last"]
    P_ref = ref[f"{tag}_homo_P_last"]
    err_F = compute_field_relative_error(F_ref, F_last)
    err_P = compute_field_relative_error(P_ref, P_last)

    all_F = np.concatenate([st.ele_strain.reshape(-1, 4) for st in res.steps[1:]], axis=0)
    lambdas = compute_principal_stretches(all_F)

    print(
        f"\n[Cook's Membrane | rot={rot_deg:.0f} deg | {mode}] "
        f"Tip u_y = {tip_disp[-1]:.6f} (MATLAB DNN: {ref[f'{tag}_ann_disp'][-1]:.6f}, "
        f"MATLAB Homo: {ref[f'{tag}_homo_disp'][-1]:.6f}) | {res.elapsed_seconds:.2f}s"
    )
    print(
        f"  Field errors vs direct FE2: max(err_F)={err_F['max_pct']:.3f}% "
        f"(global L2={err_F['global_l2_pct']:.3f}%), "
        f"max(err_P)={err_P['max_pct']:.3f}% (global L2={err_P['global_l2_pct']:.3f}%)"
    )
    print(f"  Stretch envelope across all GPs & steps: [{lambdas.min():.4f}, {lambdas.max():.4f}]")

    case_dir = output_dir / f"rot_{int(round(rot_deg))}deg"
    pvd_macro = export_macro_series_vtu(
        res,
        case_dir / "macro",
        prefix=f"cooks_rot{int(round(rot_deg))}",
        reference_F_last=F_ref,
        reference_P_last=P_ref,
    )
    print(f"  Exported ParaView macro series -> {pvd_macro}")

    pvd_rve = None
    if export_rve_point_a:
        # Element 12 (1-based; 0-based index 11), GP 3 (0-based index 2) is Point A in Paper Figs. 24, 29, 34
        fv_A = F_last[11, 2]
        F_A = np.array([[fv_A[0], fv_A[2]], [fv_A[1], fv_A[3]]], dtype=np.float64)
        F_A_rot = rotate_deformation_gradient(F_A, np.deg2rad(rot_deg))
        rve_solver = load_rve_solver("uc1", ini_incr=0.05, max_incr=0.1)
        rve_res = rve_solver.solve(F_A_rot, record_all_steps=True, max_incr_override=0.05, ini_incr_override=0.05)
        pvd_rve = export_rve_series_vtu(
            rve_solver, rve_res, case_dir / "rve_point_A", prefix="rve_point_A", tile=(2, 2)
        )
        print(f"  Exported ParaView RVE Point-A series (2x2 periodic) -> {pvd_rve}")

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
    parser = argparse.ArgumentParser(description="Run Cook's membrane FE2 benchmark (0 deg & 90 deg).")
    parser.add_argument("--rot", type=float, nargs="+", default=[0.0, 90.0], help="Microstructure rotation angles (deg).")
    parser.add_argument("--mode", choices=["dnn", "homogenization"], default="dnn")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "cooks_membrane")
    parser.add_argument("--no-rve", action="store_true")
    args = parser.parse_args()

    for ang in args.rot:
        run_cooks_membrane(rot_deg=ang, mode=args.mode, output_dir=args.output_dir, export_rve_point_a=not args.no_rve)


if __name__ == "__main__":
    main()
