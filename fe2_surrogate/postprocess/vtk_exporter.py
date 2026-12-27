"""Pure-Python VTK XML (.vtu) and ParaView Collection (.pvd) exporter.

Generates standards-compliant ASCII XML UnstructuredGrid (``.vtu``) and time-series
``.pvd`` files directly readable by ParaView (GUI and ``pvpython``) with ZERO binary
VTK dependency required at export time.

Supports:
    - Macroscale FE2 time-series (Q4 elements) with nodal displacement vectors,
      smoothed stress/strain tensors (F, P, Cauchy, von Mises, J, principal stretches),
      and optional pointwise DNN-vs-Homogenization error fields.
    - Microscale RVE deformations (Q4 and T3 elements) with material phase IDs,
      microscopic stress/strain fields, and optional periodic Nx x Ny lattice tiling.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from fe2_surrogate.fea.homogenization import HomogenizationResult, HomogenizationSolver
from fe2_surrogate.fea.macro_solver import MacroFE2Result
from fe2_surrogate.io.mesh_reader import MeshData
from fe2_surrogate.postprocess.metrics import (
    compute_cauchy_and_von_mises,
    compute_principal_stretches,
    smooth_gp_field_to_nodes,
)

VTK_TRIANGLE = 5
VTK_QUAD = 9


def _format_array(arr: np.ndarray, is_int: bool = False) -> str:
    flat = arr.reshape(-1)
    if is_int:
        return " ".join(str(int(v)) for v in flat)
    return " ".join(f"{float(v):.8e}" for v in flat)


def write_vtu(
    filepath: str | Path,
    points_xyz: np.ndarray,
    connectivity: np.ndarray,
    point_data: Optional[Dict[str, np.ndarray]] = None,
    cell_data: Optional[Dict[str, np.ndarray]] = None,
) -> Path:
    """Write a 2D/3D unstructured grid (triangles or quads) to a ParaView ``.vtu`` file."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    pts = np.asarray(points_xyz, dtype=np.float64)
    if pts.shape[1] == 2:
        pts = np.column_stack([pts, np.zeros(pts.shape[0], dtype=np.float64)])
    conn = np.asarray(connectivity, dtype=np.int64)
    n_pts = pts.shape[0]
    n_cells, nel = conn.shape
    cell_type = VTK_QUAD if nel == 4 else VTK_TRIANGLE
    offsets = np.arange(1, n_cells + 1, dtype=np.int64) * nel
    types = np.full(n_cells, cell_type, dtype=np.int64)

    lines: List[str] = [
        '<?xml version="1.0"?>',
        '<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">',
        "  <UnstructuredGrid>",
        f'    <Piece NumberOfPoints="{n_pts}" NumberOfCells="{n_cells}">',
    ]

    if point_data:
        lines.append("      <PointData>")
        for name, arr in point_data.items():
            a = np.asarray(arr)
            ncomp = 1 if a.ndim == 1 else a.shape[1]
            is_int = np.issubdtype(a.dtype, np.integer)
            vtype = "Int32" if is_int else "Float64"
            lines.append(
                f'        <DataArray type="{vtype}" Name="{name}" NumberOfComponents="{ncomp}" format="ascii">'
            )
            lines.append("          " + _format_array(a, is_int=is_int))
            lines.append("        </DataArray>")
        lines.append("      </PointData>")

    if cell_data:
        lines.append("      <CellData>")
        for name, arr in cell_data.items():
            a = np.asarray(arr)
            ncomp = 1 if a.ndim == 1 else a.shape[1]
            is_int = np.issubdtype(a.dtype, np.integer)
            vtype = "Int32" if is_int else "Float64"
            lines.append(
                f'        <DataArray type="{vtype}" Name="{name}" NumberOfComponents="{ncomp}" format="ascii">'
            )
            lines.append("          " + _format_array(a, is_int=is_int))
            lines.append("        </DataArray>")
        lines.append("      </CellData>")

    lines.extend(
        [
            "      <Points>",
            '        <DataArray type="Float64" NumberOfComponents="3" format="ascii">',
            "          " + _format_array(pts, is_int=False),
            "        </DataArray>",
            "      </Points>",
            "      <Cells>",
            '        <DataArray type="Int32" Name="connectivity" format="ascii">',
            "          " + _format_array(conn, is_int=True),
            "        </DataArray>",
            '        <DataArray type="Int32" Name="offsets" format="ascii">',
            "          " + _format_array(offsets, is_int=True),
            "        </DataArray>",
            '        <DataArray type="UInt8" Name="types" format="ascii">',
            "          " + _format_array(types, is_int=True),
            "        </DataArray>",
            "      </Cells>",
            "    </Piece>",
            "  </UnstructuredGrid>",
            "</VTKFile>",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_pvd(pvd_path: str | Path, entries: Sequence[Tuple[float, str]]) -> Path:
    """Write a ParaView ``.pvd`` collection file referencing time-step ``.vtu`` files."""
    path = Path(pvd_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        '<?xml version="1.0"?>',
        '<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">',
        "  <Collection>",
    ]
    for timestep, rel_file in entries:
        lines.append(f'    <DataSet timestep="{timestep:.8g}" group="" part="0" file="{rel_file}"/>')
    lines.extend(["  </Collection>", "</VTKFile>"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def export_macro_series_vtu(
    result: MacroFE2Result,
    output_dir: str | Path,
    prefix: str = "macro",
    write_deformed_coords: bool = False,
    reference_F_last: Optional[np.ndarray] = None,
    reference_P_last: Optional[np.ndarray] = None,
) -> Path:
    """Export all time steps of a macroscopic FE2 analysis to ``.vtu`` files + ``.pvd`` index.

    Args:
        result:                completed ``MacroFE2Result``.
        output_dir:            target directory for ``.vtu`` files and ``<prefix>.pvd``.
        prefix:                base filename prefix.
        write_deformed_coords: if True, write deformed coordinates directly as point positions;
                               if False (default, standard ParaView workflow), write reference
                               coordinates and ``displacement`` vector for ``WarpByVector``.
        reference_F_last:      optional reference homogenization F at final step ``(nele, lint, 4)``
                               to embed pointwise error fields on the last frame.
        reference_P_last:      optional reference homogenization P at final step ``(nele, lint, 4)``.
    Returns:
        Path to the written ``.pvd`` collection file.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mesh = result.mesh
    conn = mesh.connectivity
    nnodes = mesh.nnodes
    pvd_entries: List[Tuple[float, str]] = []

    for idx, st in enumerate(result.steps):
        disp_3d = np.column_stack([st.nodal_disp, np.zeros(nnodes, dtype=np.float64)])
        pts_2d = mesh.coords + st.nodal_disp if write_deformed_coords else mesh.coords

        F_gp = st.ele_strain  # (nele, lint, 4): [F11, F21, F12, F22]
        P_gp = st.ele_stress  # (nele, lint, 4): [P11, P21, P12, P22]
        J_gp, sigma_gp, vm_gp = compute_cauchy_and_von_mises(F_gp, P_gp)
        lam_gp = compute_principal_stretches(F_gp)

        F_node = smooth_gp_field_to_nodes(conn, F_gp, nnodes)
        P_node = smooth_gp_field_to_nodes(conn, P_gp, nnodes)
        vm_node = np.maximum(smooth_gp_field_to_nodes(conn, vm_gp, nnodes), 0.0)
        J_node = np.maximum(smooth_gp_field_to_nodes(conn, J_gp, nnodes), 1e-6)
        lam_node = np.maximum(smooth_gp_field_to_nodes(conn, lam_gp, nnodes), 1e-6)

        point_data: Dict[str, np.ndarray] = {
            "displacement": disp_3d,
            "disp_magnitude": np.linalg.norm(st.nodal_disp, axis=1),
            "F11": F_node[:, 0],
            "F21": F_node[:, 1],
            "F12": F_node[:, 2],
            "F22": F_node[:, 3],
            "P11": P_node[:, 0],
            "P21": P_node[:, 1],
            "P12": P_node[:, 2],
            "P22": P_node[:, 3],
            "von_mises_stress": vm_node,
            "J_detF": J_node,
            "lambda_1": lam_node[:, 0],
            "lambda_2": lam_node[:, 1],
        }
        cell_data: Dict[str, np.ndarray] = {
            "P11_cell": P_gp[:, :, 0].mean(axis=1),
            "P21_cell": P_gp[:, :, 1].mean(axis=1),
            "P12_cell": P_gp[:, :, 2].mean(axis=1),
            "P22_cell": P_gp[:, :, 3].mean(axis=1),
            "F11_cell": F_gp[:, :, 0].mean(axis=1),
            "F21_cell": F_gp[:, :, 1].mean(axis=1),
            "F12_cell": F_gp[:, :, 2].mean(axis=1),
            "F22_cell": F_gp[:, :, 3].mean(axis=1),
            "von_mises_cell": vm_gp.mean(axis=1),
            "J_detF_cell": J_gp.mean(axis=1),
        }

        if idx == len(result.steps) - 1 and reference_F_last is not None and reference_P_last is not None:
            ref_F = reference_F_last
            ref_P = reference_P_last
            err_F = 100.0 * np.linalg.norm(F_gp - ref_F, axis=2) / np.maximum(np.linalg.norm(ref_F, axis=2), 1e-8)
            err_P = 100.0 * np.linalg.norm(P_gp - ref_P, axis=2) / np.maximum(np.linalg.norm(ref_P, axis=2), 1e-5)
            point_data["err_F_rel_pct"] = smooth_gp_field_to_nodes(conn, err_F, nnodes)
            point_data["err_P_rel_pct"] = smooth_gp_field_to_nodes(conn, err_P, nnodes)
            cell_data["err_F_rel_pct_cell"] = err_F.mean(axis=1)
            cell_data["err_P_rel_pct_cell"] = err_P.mean(axis=1)

        fname = f"{prefix}_{idx:04d}.vtu"
        write_vtu(out_dir / fname, pts_2d, conn, point_data=point_data, cell_data=cell_data)
        pvd_entries.append((st.load_ratio, fname))

    return write_pvd(out_dir / f"{prefix}.pvd", pvd_entries)


def export_rve_state_vtu(
    filepath: str | Path,
    mesh: MeshData,
    u_micro: np.ndarray,
    F_micro_elem: np.ndarray,
    P_micro_elem: np.ndarray,
    F_mac: np.ndarray,
    L1: Optional[np.ndarray] = None,
    L2: Optional[np.ndarray] = None,
    tile: Tuple[int, int] = (1, 1),
    write_deformed_coords: bool = False,
) -> Path:
    """Export a single deformed microscale RVE (optionally periodically tiled nx x ny) to ``.vtu``."""
    nx, ny = tile
    nnodes = mesh.nnodes
    nele = mesh.nele
    conn = mesh.connectivity

    # Convert (nele, lint, 2, 2) -> (nele, lint, 4) column-major
    F_gp = np.stack(
        [F_micro_elem[:, :, 0, 0], F_micro_elem[:, :, 1, 0], F_micro_elem[:, :, 0, 1], F_micro_elem[:, :, 1, 1]],
        axis=-1,
    )
    P_gp = np.stack(
        [P_micro_elem[:, :, 0, 0], P_micro_elem[:, :, 1, 0], P_micro_elem[:, :, 0, 1], P_micro_elem[:, :, 1, 1]],
        axis=-1,
    )
    J_gp, _, vm_gp = compute_cauchy_and_von_mises(F_gp, P_gp)

    F_node = smooth_gp_field_to_nodes(conn, F_gp, nnodes)
    P_node = smooth_gp_field_to_nodes(conn, P_gp, nnodes)
    vm_node = np.maximum(smooth_gp_field_to_nodes(conn, vm_gp, nnodes), 0.0)
    J_node = np.maximum(smooth_gp_field_to_nodes(conn, J_gp, nnodes), 1e-6)

    F_mat = np.asarray(F_mac, dtype=np.float64).reshape(2, 2)
    if L1 is None or L2 is None:
        L1 = np.array([mesh.coords[:, 0].max() - mesh.coords[:, 0].min(), 0.0])
        L2 = np.array([0.0, mesh.coords[:, 1].max() - mesh.coords[:, 1].min()])
    I2 = np.eye(2, dtype=np.float64)

    pts_list, disp_list, conn_list = [], [], []
    F_list, P_list, vm_list, J_list, mat_list, tile_list = [], [], [], [], [], []
    cell_vm_list, cell_P11_list, cell_P22_list, cell_P12_list = [], [], [], []

    tile_id = 0
    for ix in range(nx):
        for iy in range(ny):
            shift_ref = ix * L1 + iy * L2
            shift_disp = (F_mat - I2) @ shift_ref
            pts_tile = mesh.coords + shift_ref[None, :]
            u_tile = u_micro + shift_disp[None, :]
            if write_deformed_coords:
                pts_list.append(pts_tile + u_tile)
            else:
                pts_list.append(pts_tile)
            disp_list.append(np.column_stack([u_tile, np.zeros(nnodes, dtype=np.float64)]))
            conn_list.append(conn + tile_id * nnodes)
            F_list.append(F_node)
            P_list.append(P_node)
            vm_list.append(vm_node)
            J_list.append(J_node)
            mat_list.append(mesh.material_ids + 1)
            tile_list.append(np.full(nele, tile_id, dtype=np.int64))
            cell_vm_list.append(vm_gp.mean(axis=1))
            cell_P11_list.append(P_gp[:, :, 0].mean(axis=1))
            cell_P12_list.append(P_gp[:, :, 2].mean(axis=1))
            cell_P22_list.append(P_gp[:, :, 3].mean(axis=1))
            tile_id += 1

    F_all = np.vstack(F_list)
    P_all = np.vstack(P_list)
    point_data = {
        "displacement": np.vstack(disp_list),
        "F11": F_all[:, 0],
        "F21": F_all[:, 1],
        "F12": F_all[:, 2],
        "F22": F_all[:, 3],
        "P11": P_all[:, 0],
        "P21": P_all[:, 1],
        "P12": P_all[:, 2],
        "P22": P_all[:, 3],
        "von_mises_stress": np.concatenate(vm_list),
        "J_detF": np.concatenate(J_list),
    }
    cell_data = {
        "material_phase": np.concatenate(mat_list),
        "tile_id": np.concatenate(tile_list),
        "von_mises_cell": np.concatenate(cell_vm_list),
        "P11_cell": np.concatenate(cell_P11_list),
        "P12_cell": np.concatenate(cell_P12_list),
        "P22_cell": np.concatenate(cell_P22_list),
    }
    return write_vtu(filepath, np.vstack(pts_list), np.vstack(conn_list), point_data=point_data, cell_data=cell_data)


def export_rve_series_vtu(
    solver: HomogenizationSolver,
    homog_result: HomogenizationResult,
    output_dir: str | Path,
    prefix: str = "rve",
    tile: Tuple[int, int] = (1, 1),
    write_deformed_coords: bool = False,
) -> Path:
    """Export all recorded loading steps of a microscale RVE homogenization to ``.vtu`` + ``.pvd``."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pvd_entries: List[Tuple[float, str]] = []

    if not homog_result.steps:
        fname = f"{prefix}_0000.vtu"
        export_rve_state_vtu(
            out_dir / fname,
            solver.mesh,
            homog_result.u_micro,
            homog_result.F_micro_elem,
            homog_result.P_micro_elem,
            homog_result.F_mac,
            L1=solver.rve.L1,
            L2=solver.rve.L2,
            tile=tile,
            write_deformed_coords=write_deformed_coords,
        )
        pvd_entries.append((1.0, fname))
    else:
        for idx, st in enumerate(homog_result.steps):
            F_mic, P_mic = solver._compute_micro_fields(st.u_micro.reshape(-1))
            F_mat = st.F_mac.reshape((2, 2), order="F")
            fname = f"{prefix}_{idx:04d}.vtu"
            export_rve_state_vtu(
                out_dir / fname,
                solver.mesh,
                st.u_micro,
                F_mic,
                P_mic,
                F_mat,
                L1=solver.rve.L1,
                L2=solver.rve.L2,
                tile=tile,
                write_deformed_coords=write_deformed_coords,
            )
            pvd_entries.append((st.load_ratio, fname))

    return write_pvd(out_dir / f"{prefix}.pvd", pvd_entries)
