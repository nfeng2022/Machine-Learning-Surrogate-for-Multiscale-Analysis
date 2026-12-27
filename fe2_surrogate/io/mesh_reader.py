"""FEAP / Abaqus-converted mesh reader for macroscale BVPs and periodic RVEs.

Ports ``get_input_data.m`` and ``get_input_data_unitcell.m`` from CPSSL-FEA.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np


@dataclass
class MeshData:
    """Container for a 2D/3D finite-element mesh, BCs, loads, and phase IDs."""

    coords: np.ndarray  # (nnodes, space_dim), 0-indexed by row (node_id - 1)
    connectivity: np.ndarray  # (nele, max_ele_node), 0-indexed node indices
    space_dim: int
    max_node_dof: int
    max_ele_node: int
    # Boundary conditions: (nnodes, max_node_dof) boolean/int flags (1 = constrained)
    support_flags: np.ndarray
    # External nodal loads: (nnodes, max_node_dof)
    nodal_loads: np.ndarray
    # Prescribed nodal displacements: (nnodes, max_node_dof)
    nodal_disps: np.ndarray
    # 0-based material phase index per element (0, 1, 2 for mat1, mat2, mat3)
    material_ids: np.ndarray
    # Optional explicit boundary node sets (0-indexed) for *_nocnode RVEs
    boundary_node_sets: Dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def nnodes(self) -> int:
        return int(self.coords.shape[0])

    @property
    def nele(self) -> int:
        return int(self.connectivity.shape[0])

    @property
    def ndof(self) -> int:
        return self.nnodes * self.max_node_dof


def _parse_numeric_block(lines: List[str], start_idx: int, ncols: int, count: Optional[int] = None) -> np.ndarray:
    """Read whitespace-separated floats from lines starting at start_idx until blank/non-numeric or count."""
    values: List[float] = []
    idx = start_idx
    target = None if count is None else count * ncols
    while idx < len(lines):
        s = lines[idx].strip()
        if not s:
            if count is None:
                break
            idx += 1
            continue
        parts = s.split()
        try:
            row_vals = [float(p) for p in parts]
        except ValueError:
            break
        values.extend(row_vals)
        idx += 1
        if target is not None and len(values) >= target:
            break
    if not values:
        return np.empty((0, ncols), dtype=np.float64)
    arr = np.asarray(values[:target] if target is not None else values, dtype=np.float64)
    n_rows = arr.size // ncols
    return arr[: n_rows * ncols].reshape(n_rows, ncols)


def _parse_int_list(lines: List[str], start_idx: int) -> np.ndarray:
    """Read integer IDs (possibly one or many per line) until blank line or non-integer text."""
    ids: List[int] = []
    idx = start_idx
    while idx < len(lines):
        s = lines[idx].strip()
        if not s:
            break
        parts = s.split()
        try:
            ids.extend(int(p) for p in parts)
        except ValueError:
            break
        idx += 1
    return np.asarray(ids, dtype=np.int64)


def _find_section(lines: List[str], header: str) -> Optional[int]:
    """Find line index immediately after an exact (stripped) section header."""
    h_strip = header.strip()
    for i, line in enumerate(lines):
        if line.strip() == h_strip:
            return i + 1
    return None


def _read_feap_file(file_path: str | Path, is_unitcell: bool) -> MeshData:
    path = Path(file_path)
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()

    # Line 1 is title; line 2 holds header numbers: nnodes nele nmat space_dim max_node_dof max_ele_node
    header_nums = [int(float(x)) for x in lines[1].split()]
    nnodes = header_nums[0]
    nele = header_nums[1]
    space_dim = header_nums[3]
    max_node_dof = header_nums[4]
    max_ele_node = header_nums[5]

    # Coordinates: [node_id, 0, x, y(, z)]
    coord_start = _find_section(lines, "COORdinates ALL")
    if coord_start is None:
        raise ValueError(f"Missing 'COORdinates ALL' section in {path}")
    coord_raw = _parse_numeric_block(lines, coord_start, ncols=space_dim + 2, count=nnodes)
    coords = np.zeros((nnodes, space_dim), dtype=np.float64)
    node_ids = coord_raw[:, 0].astype(np.int64) - 1
    coords[node_ids, :] = coord_raw[:, 2 : 2 + space_dim]

    # Elements: [ele_id, 0, mat_or_part, n1, n2, ..., n_nel]
    elem_start = _find_section(lines, "ELEMents ALL")
    if elem_start is None:
        raise ValueError(f"Missing 'ELEMents ALL' section in {path}")
    elem_raw = _parse_numeric_block(lines, elem_start, ncols=max_ele_node + 3, count=nele)
    connectivity = np.zeros((nele, max_ele_node), dtype=np.int64)
    ele_ids = elem_raw[:, 0].astype(np.int64) - 1
    connectivity[ele_ids, :] = elem_raw[:, 3 : 3 + max_ele_node].astype(np.int64) - 1

    # Boundary conditions: [node_id, 0, flag_x, flag_y(, flag_z)]
    support_flags = np.zeros((nnodes, max_node_dof), dtype=np.int64)
    bc_start = _find_section(lines, "BOUNdary conditions")
    if bc_start is not None:
        bc_raw = _parse_numeric_block(lines, bc_start, ncols=max_node_dof + 2)
        for row in bc_raw:
            nid = int(row[0]) - 1
            for d in range(max_node_dof):
                if int(row[2 + d]) != 0:
                    support_flags[nid, d] = 1

    # Force conditions: [node_id, 0, fx, fy(, fz)]
    nodal_loads = np.zeros((nnodes, max_node_dof), dtype=np.float64)
    force_start = _find_section(lines, "FORCe conditions")
    if force_start is not None:
        force_raw = _parse_numeric_block(lines, force_start, ncols=max_node_dof + 2)
        for row in force_raw:
            nid = int(row[0]) - 1
            nodal_loads[nid, :] += row[2 : 2 + max_node_dof]

    # Prescribed displacement conditions: [node_id, 0, ux, uy(, uz)]
    nodal_disps = np.zeros((nnodes, max_node_dof), dtype=np.float64)
    disp_start = _find_section(lines, "DISPlacement conditions")
    if disp_start is not None:
        disp_raw = _parse_numeric_block(lines, disp_start, ncols=max_node_dof + 2)
        for row in disp_raw:
            nid = int(row[0]) - 1
            for d in range(max_node_dof):
                val = float(row[2 + d])
                if val != 0.0:
                    nodal_disps[nid, d] = val
                    support_flags[nid, d] = 1

    # Material phases (for multi-phase unit cells)
    material_ids = np.zeros(nele, dtype=np.int64)
    boundary_node_sets: Dict[str, np.ndarray] = {}
    if is_unitcell:
        assigned = np.zeros(nele, dtype=bool)
        any_mat_section = False
        for mat_idx, header in enumerate(
            ["Elements with material-1", "Elements with material-2", "Elements with material-3"]
        ):
            sec_start = _find_section(lines, header)
            if sec_start is not None:
                ids = _parse_int_list(lines, sec_start)
                if ids.size > 0:
                    any_mat_section = True
                    zero_ids = ids - 1
                    if np.any(assigned[zero_ids]):
                        raise ValueError(f"Overlapping material assignment in {path}")
                    material_ids[zero_ids] = mat_idx
                    assigned[zero_ids] = True
        if any_mat_section and not np.all(assigned):
            raise ValueError(f"Some micro elements have no material assignment in {path}")

        for key, header in [
            ("top", "Top Nodes"),
            ("bottom", "Bottom Nodes"),
            ("left", "Left Nodes"),
            ("right", "Right Nodes"),
        ]:
            sec_start = _find_section(lines, header)
            if sec_start is not None:
                ids = _parse_int_list(lines, sec_start)
                if ids.size > 0:
                    boundary_node_sets[key] = ids - 1

    return MeshData(
        coords=coords,
        connectivity=connectivity,
        space_dim=space_dim,
        max_node_dof=max_node_dof,
        max_ele_node=max_ele_node,
        support_flags=support_flags,
        nodal_loads=nodal_loads,
        nodal_disps=nodal_disps,
        material_ids=material_ids,
        boundary_node_sets=boundary_node_sets,
    )


def read_macro_mesh(file_path: str | Path) -> MeshData:
    """Read a macroscale BVP mesh file (ports ``get_input_data.m``)."""
    return _read_feap_file(file_path, is_unitcell=False)


def read_unitcell_mesh(file_path: str | Path) -> MeshData:
    """Read a microscale periodic RVE mesh file (ports ``get_input_data_unitcell.m``)."""
    return _read_feap_file(file_path, is_unitcell=True)
