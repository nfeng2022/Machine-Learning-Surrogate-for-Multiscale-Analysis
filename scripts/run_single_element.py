"""Single-element finite-strain FE2 validation (Paper Section 4.6, Figs. 16-21).

Runs uniaxial tension, uniaxial compression, and simple shear for Unit Cell 1 (3-phase Q4)
and Unit Cell 2 (2-phase hexagonal flower T3), comparing the DNN surrogate against direct
homogenization and archived MATLAB reference curves.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from fe2_surrogate.benchmarks import DATA_DIR, REPO_ROOT, make_single_element_solver
from fe2_surrogate.postprocess import compute_principal_stretches, export_macro_series_vtu


def run_single_element_suite(
    unit_cell: str = "uc1",
    include_homogenization: bool = False,
    n_steps_dnn: int = 100,
    n_steps_homo: int = 20,
    export_vtu_dir: Path | None = None,
) -> dict:
    ref = np.load(DATA_DIR / "reference" / "matlab_reference_curves.npz")
    tag = "uc1" if unit_cell in ("uc1", "unit_cell_1", "3phase") else "uc2"
    results = {}

    cases = [
        ("tension", [2, 4], 0, 2, 0, f"{tag}_tension"),
        ("compression", [2, 4], 0, 2, 0, f"{tag}_comp"),
        ("shear", [3, 4], 0, 3, 0, f"{tag}_shear"),
    ]

    for lc, react_nodes, react_dof, disp_node, disp_dof, ref_prefix in cases:
        solver_dnn = make_single_element_solver(unit_cell, lc, mode="dnn", n_steps=n_steps_dnn, verbose=False)
        res_dnn = solver_dnn.solve()
        disp_dnn = res_dnn.node_displacement(disp_node, disp_dof)
        force_dnn = res_dnn.sum_reaction(react_nodes, react_dof)

        all_F = np.concatenate([st.ele_strain.reshape(-1, 4) for st in res_dnn.steps[1:]], axis=0)
        lambdas = compute_principal_stretches(all_F)

        ref_force_ann = ref[f"{ref_prefix}_ann_force"]
        ref_force_homo = ref[f"{ref_prefix}_homo_force"]
        err_vs_matlab_ann = float(np.max(np.abs(force_dnn[-1] - ref_force_ann[-1])))
        rel_vs_homo = 100.0 * abs(force_dnn[-1] - ref_force_homo[-1]) / abs(ref_force_homo[-1])

        print(
            f"[{tag.upper()} | {lc:11s}] DNN F_end = {force_dnn[-1]:10.4f} "
            f"(MATLAB DNN: {ref_force_ann[-1]:10.4f}, diff={err_vs_matlab_ann:.2e} | "
            f"MATLAB Homo: {ref_force_homo[-1]:10.4f}, rel={rel_vs_homo:.3f}%) "
            f"| lambda in [{lambdas.min():.3f}, {lambdas.max():.3f}] | {res_dnn.elapsed_seconds:.3f}s"
        )

        entry = {
            "disp_dnn": disp_dnn,
            "force_dnn": force_dnn,
            "lambdas": lambdas,
            "result_dnn": res_dnn,
        }

        if include_homogenization:
            solver_h = make_single_element_solver(unit_cell, lc, mode="homogenization", n_steps=n_steps_homo, verbose=False)
            res_h = solver_h.solve()
            disp_h = res_h.node_displacement(disp_node, disp_dof)
            force_h = res_h.sum_reaction(react_nodes, react_dof)
            print(
                f"   Direct Python Homogenization ({n_steps_homo} steps): F_end = {force_h[-1]:10.4f} "
                f"(diff vs MATLAB Homo = {abs(force_h[-1] - ref_force_homo[-1]):.3e}) | {res_h.elapsed_seconds:.2f}s"
            )
            entry["disp_homo"] = disp_h
            entry["force_homo"] = force_h
            entry["result_homo"] = res_h

        if export_vtu_dir is not None:
            export_macro_series_vtu(res_dnn, export_vtu_dir / f"{tag}_{lc}", prefix=f"{tag}_{lc}")

        results[lc] = entry
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-element finite-strain FE2 validation.")
    parser.add_argument("--unit-cell", choices=["uc1", "uc2", "both"], default="both")
    parser.add_argument("--with-homogenization", action="store_true", help="Also run direct Python homogenization.")
    parser.add_argument("--export-vtu", type=Path, default=None, help="Optional directory for VTU/PVD output.")
    args = parser.parse_args()

    ucs = ["uc1", "uc2"] if args.unit_cell == "both" else [args.unit_cell]
    for uc in ucs:
        run_single_element_suite(
            unit_cell=uc,
            include_homogenization=args.with_homogenization,
            export_vtu_dir=args.export_vtu,
        )


if __name__ == "__main__":
    main()
