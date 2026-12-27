"""Finite-element analysis (FEA), computational homogenization, and macro FE2 solvers."""

from fe2_surrogate.fea.elements import ElementKinematics, build_element_kinematics
from fe2_surrogate.fea.materials import NeoHookeanMaterial, neo_hookean_2d_batch, neo_hookean_3d
from fe2_surrogate.fea.rve_bc import PeriodicRVE, build_periodic_rve
from fe2_surrogate.fea.homogenization import (
    HomogenizationResult,
    HomogenizationSolver,
    convert_fpa_to_cs_cm,
)

__all__ = [
    "ElementKinematics",
    "build_element_kinematics",
    "NeoHookeanMaterial",
    "neo_hookean_2d_batch",
    "neo_hookean_3d",
    "PeriodicRVE",
    "build_periodic_rve",
    "HomogenizationResult",
    "HomogenizationSolver",
    "convert_fpa_to_cs_cm",
]
