"""Canonical configurations for all unit cells and FE2 benchmarks from the 2022 paper.

Paper reference:
    N. Feng, G. Zhang, and K. Khandelwal, "Finite strain FE2 analysis with
    data-driven homogenization using deep neural networks",
    Computers & Structures, 263 (2022) 106742.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple
import numpy as np

from fe2_surrogate.fea.homogenization import HomogenizationSolver
from fe2_surrogate.fea.macro_solver import MacroFE2Solver, MacroSolverConfig
from fe2_surrogate.fea.materials import NeoHookeanMaterial
from fe2_surrogate.io.mesh_reader import read_macro_mesh, read_unitcell_mesh
from fe2_surrogate.surrogate.numpy_model import MultiscaleDNNSurrogate

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
MESH_DIR = DATA_DIR / "meshes"
MODEL_DIR = DATA_DIR / "models"


# Constitutive parameters of the three regularized neo-Hookean phases (Paper Figs. 4-5)
UNIT_CELL_MATERIALS = (
    NeoHookeanMaterial(E=20.8, nu=0.3, energy_id=2),   # Phase 1: soft matrix
    NeoHookeanMaterial(E=208.0, nu=0.3, energy_id=2),  # Phase 2: stiff inclusion
    NeoHookeanMaterial(E=41.6, nu=0.3, energy_id=2),   # Phase 3: intermediate inclusion (UC1 only)
)


def load_surrogate(unit_cell: str = "uc1", block_type: str | None = None) -> MultiscaleDNNSurrogate:
    """Load the archived Sobolev-trained DNN surrogate for ``'uc1'`` or ``'uc2'``."""
    key = unit_cell.lower()
    if key in ("uc1", "unit_cell_1", "3phase"):
        mdir = MODEL_DIR / "unit_cell_1_3phase"
        btype = "block4" if block_type is None else block_type
    elif key in ("uc2", "unit_cell_2", "flower", "hex_flower"):
        if block_type == "block5":
            mdir = MODEL_DIR / "unit_cell_2_hex_flower_block5"
            btype = "block5"
        else:
            mdir = MODEL_DIR / "unit_cell_2_hex_flower"
            btype = "block4" if block_type is None else block_type
    else:
        raise ValueError(f"Unknown unit_cell='{unit_cell}' (expected 'uc1' or 'uc2').")

    return MultiscaleDNNSurrogate(
        weights_path=mdir / "weights.mat",
        norm_path=mdir / "norm_stat.mat",
        block_type=btype,
    )


def load_rve_solver(
    unit_cell: str = "uc1",
    ini_incr: float | None = None,
    max_incr: float | None = None,
) -> HomogenizationSolver:
    """Instantiate the vectorized microscale homogenization solver for ``'uc1'`` or ``'uc2'``."""
    key = unit_cell.lower()
    if key in ("uc1", "unit_cell_1", "3phase"):
        mesh = read_unitcell_mesh(MESH_DIR / "rve_unit_cell_1_3phase.txt")
        return HomogenizationSolver(
            mesh=mesh,
            materials=UNIT_CELL_MATERIALS,
            rve_shape="rectangular",
            int_pts=2,
            ini_incr=0.1 if ini_incr is None else ini_incr,
            max_incr=0.5 if max_incr is None else max_incr,
        )
    if key in ("uc2", "unit_cell_2", "flower", "hex_flower"):
        mesh = read_unitcell_mesh(MESH_DIR / "rve_unit_cell_2_hex_flower.txt")
        return HomogenizationSolver(
            mesh=mesh,
            materials=UNIT_CELL_MATERIALS,
            rve_shape="hexagonal",
            int_pts=1,
            ini_incr=0.1 if ini_incr is None else ini_incr,
            max_incr=0.5 if max_incr is None else max_incr,
        )
    raise ValueError(f"Unknown unit_cell='{unit_cell}' (expected 'uc1' or 'uc2').")


def make_single_element_solver(
    unit_cell: str = "uc1",
    load_case: str = "tension",
    mode: str = "dnn",
    n_steps: int = 100,
    verbose: bool = False,
) -> MacroFE2Solver:
    """Build single-element validation solver (Paper Section 4.6, Figs. 16–21)."""
    lc = load_case.lower()
    if lc == "tension":
        mesh = read_macro_mesh(MESH_DIR / "macro_single_element_tension.txt")
        cfg = MacroSolverConfig(
            scheme_type=2,
            disp_control=True,
            ini_incr=1.0 / n_steps,
            max_incr=1.0 / n_steps,
            verbose=verbose,
        )
    elif lc == "compression":
        mesh = read_macro_mesh(MESH_DIR / "macro_single_element_compression.txt")
        cfg = MacroSolverConfig(
            scheme_type=2,
            disp_control=True,
            ini_incr=1.0 / n_steps,
            max_incr=1.0 / n_steps,
            verbose=verbose,
        )
    elif lc == "shear":
        mesh = read_macro_mesh(MESH_DIR / "macro_single_element_shear.txt")
        cfg = MacroSolverConfig(
            scheme_type=6,
            disp_control=True,
            ini_incr=1.0 / n_steps,
            max_incr=1.0 / n_steps,
            verbose=verbose,
        )
    else:
        raise ValueError(f"Unknown load_case='{load_case}' (expected 'tension', 'compression', or 'shear').")

    if mode == "dnn":
        return MacroFE2Solver(mesh=mesh, surrogate=load_surrogate(unit_cell), config=cfg)
    if mode == "homogenization":
        return MacroFE2Solver(mesh=mesh, homog_solver=load_rve_solver(unit_cell), config=cfg)
    raise ValueError(f"Unknown mode='{mode}'")


def make_cooks_membrane_solver(
    rot_deg: float = 0.0,
    mode: str = "dnn",
    verbose: bool = True,
) -> MacroFE2Solver:
    """Build Cook's membrane FE2 solver with Unit Cell 1 at 0 deg or 90 deg (Paper Section 5.1)."""
    mesh = read_macro_mesh(MESH_DIR / "macro_cooks_membrane_20x10.txt")
    cfg = MacroSolverConfig(
        scheme_type=2,
        disp_control=False,
        ini_incr=0.05,
        min_incr=1e-4,
        max_incr=0.1,
        rot_angle=float(np.deg2rad(rot_deg)),
        verbose=verbose,
    )
    if mode == "dnn":
        return MacroFE2Solver(mesh=mesh, surrogate=load_surrogate("uc1"), config=cfg)
    if mode == "homogenization":
        return MacroFE2Solver(mesh=mesh, homog_solver=load_rve_solver("uc1", ini_incr=0.05, max_incr=0.1), config=cfg)
    raise ValueError(f"Unknown mode='{mode}'")


def make_half_arch_solver(
    mode: str = "dnn",
    block_type: str | None = None,
    verbose: bool = True,
) -> MacroFE2Solver:
    """Build Half Arch FE2 solver with Unit Cell 2 hexagonal flower RVE (Paper Section 5.2)."""
    mesh = read_macro_mesh(MESH_DIR / "macro_arch_bridge_half.txt")
    cfg = MacroSolverConfig(
        scheme_type=2,
        disp_control=False,
        ini_incr=0.05,
        min_incr=1e-4,
        max_incr=0.1,
        verbose=verbose,
    )
    if mode == "dnn":
        return MacroFE2Solver(mesh=mesh, surrogate=load_surrogate("uc2", block_type=block_type), config=cfg)
    if mode == "homogenization":
        return MacroFE2Solver(mesh=mesh, homog_solver=load_rve_solver("uc2"), config=cfg)
    raise ValueError(f"Unknown mode='{mode}'")


def make_shallow_arch_solver(
    mode: str = "dnn",
    verbose: bool = True,
) -> MacroFE2Solver:
    """Build Shallow Arch snap-through FE2 solver with Unit Cell 1 (Paper Section 5.3)."""
    mesh = read_macro_mesh(MESH_DIR / "macro_shallow_arch.txt")
    cfg = MacroSolverConfig(
        scheme_type=2,
        disp_control=True,
        ini_incr=0.01,
        min_incr=1e-4,
        max_incr=0.02,
        verbose=verbose,
    )
    if mode == "dnn":
        return MacroFE2Solver(mesh=mesh, surrogate=load_surrogate("uc1"), config=cfg)
    if mode == "homogenization":
        return MacroFE2Solver(mesh=mesh, homog_solver=load_rve_solver("uc1", ini_incr=0.05, max_incr=0.1), config=cfg)
    raise ValueError(f"Unknown mode='{mode}'")
