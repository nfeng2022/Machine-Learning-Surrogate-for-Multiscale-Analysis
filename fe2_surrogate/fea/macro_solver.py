"""Macroscale finite-strain nonlinear FE2 solver (DNN surrogate or direct homogenization).

Ports ``assign_dof.m``, ``assemble_macro_mesh.m``, ``macro_element_fsolid_2d.m``,
``newt_raphson.m``, ``global_nonlinear_solver_fe2.m``, and ``update_nodal_data.m``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from fe2_surrogate.fea.elements import ElementKinematics, build_element_kinematics
from fe2_surrogate.fea.homogenization import HomogenizationSolver
from fe2_surrogate.io.mesh_reader import MeshData
from fe2_surrogate.surrogate.numpy_model import (
    MultiscaleDNNSurrogate,
    rotate_deformation_gradient,
    rotate_stress_and_tangent,
)


@dataclass
class MacroSolverConfig:
    """Nonlinear solver controls matching MATLAB ``model_property_cards.m``."""

    scheme_type: int = 2          # 1: fixed step NR, 2: variable step NR, 6: all-DOFs prescribed monotonic
    disp_control: bool = False    # True enables elastic/tangent predictor for displacement control
    num_steps: int = 20           # used when scheme_type == 1
    ini_incr: float = 0.05        # macro_ini_incr
    min_incr: float = 1e-4        # macro_min_incr
    max_incr: float = 0.1         # macro_max_incr
    iter_d: int = 5
    iter_buffer: int = 1
    incr_factor: float = 1.5
    max_iter: int = 10
    tol_cr: float = 1e-12
    tol_rforce: bool = False      # False -> energy norm |du^T R|, True -> residual norm ||R||
    rot_angle: float = 0.0        # microstructure rotation angle alpha in radians (Paper Section 5.1.2)
    thickness: float = 1.0
    int_pts: int = 2
    verbose: bool = True


@dataclass
class MacroStepState:
    """Converged macroscopic state at one load increment."""

    step_index: int
    load_ratio: float
    nodal_disp: np.ndarray        # (nnodes, 2)
    nodal_react: np.ndarray       # (nnodes, 2)
    ele_strain: np.ndarray        # (nele, lint, 4) column-major [F11, F21, F12, F22]
    ele_stress: np.ndarray        # (nele, lint, 4) column-major [P11, P21, P12, P22]
    num_iter: int
    tol_history: List[float] = field(default_factory=list)


@dataclass
class MacroFE2Result:
    """Complete time-history output of a macroscopic FE2 analysis."""

    converged: bool
    mode: str                     # "dnn" or "homogenization"
    rot_angle: float
    elapsed_seconds: float
    mesh: MeshData
    steps: List[MacroStepState]

    @property
    def nsteps(self) -> int:
        return len(self.steps)

    def load_ratios(self) -> np.ndarray:
        return np.array([s.load_ratio for s in self.steps], dtype=np.float64)

    def node_displacement(self, node_id_1based: int, dof: int) -> np.ndarray:
        """Return displacement history for 1-based node ID and 0-based dof (0=x, 1=y)."""
        return np.array([s.nodal_disp[node_id_1based - 1, dof] for s in self.steps], dtype=np.float64)

    def sum_reaction(self, node_ids_1based: List[int], dof: int) -> np.ndarray:
        """Return summed reaction force history over 1-based node IDs and 0-based dof."""
        idx = np.asarray(node_ids_1based, dtype=np.int64) - 1
        return np.array([float(np.sum(s.nodal_react[idx, dof])) for s in self.steps], dtype=np.float64)


class MacroFE2Solver:
    """Macroscale 2D finite-strain FE2 solver using either a DNN surrogate or direct homogenization."""

    def __init__(
        self,
        mesh: MeshData,
        surrogate: Optional[MultiscaleDNNSurrogate] = None,
        homog_solver: Optional[HomogenizationSolver] = None,
        config: Optional[MacroSolverConfig] = None,
    ) -> None:
        if (surrogate is None) == (homog_solver is None):
            raise ValueError("Provide exactly one of `surrogate` or `homog_solver`.")
        self.mesh = mesh
        self.surrogate = surrogate
        self.homog_solver = homog_solver
        self.mode = "dnn" if surrogate is not None else "homogenization"
        self.cfg = MacroSolverConfig() if config is None else config

        self.kin: ElementKinematics = build_element_kinematics(
            mesh, int_pts=self.cfg.int_pts, thickness=self.cfg.thickness
        )

        # DOF classification matching assign_dof.m
        self.ndof = mesh.ndof
        supp_mask = mesh.support_flags.reshape(-1).astype(bool)
        self.supp_dof = np.flatnonzero(supp_mask)
        self.free_dof = np.flatnonzero(~supp_mask)

        # Full reference load and prescribed displacement vectors
        P_all = mesh.nodal_loads.reshape(-1).astype(np.float64)
        D_all = mesh.nodal_disps.reshape(-1).astype(np.float64)
        self.Pf_ref = P_all[self.free_dof]
        self.Us_ref = D_all[self.supp_dof]

        # Sparse assembly index arrays
        ele_ndof = 2 * self.kin.nel
        lm = self.kin.lm
        self._k_rows = np.repeat(lm, ele_ndof, axis=1).reshape(-1)
        self._k_cols = np.tile(lm, (1, ele_ndof)).reshape(-1)
        self._f_rows = lm.reshape(-1)

    def _evaluate_material_point(self, F_mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate macroscopic (P_vec, A_mat) at a single integration point."""
        if self.surrogate is not None:
            return self.surrogate.evaluate_constitutive(F_mat, rot_angle=self.cfg.rot_angle)

        assert self.homog_solver is not None
        F_rot = rotate_deformation_gradient(F_mat, self.cfg.rot_angle)
        res = self.homog_solver.solve(F_rot, record_all_steps=False)
        if not res.converged:
            raise RuntimeError("Microscale homogenization failed to converge inside macro FE2 step.")
        return rotate_stress_and_tangent(res.P_mac, res.A_mac, self.cfg.rot_angle)

    def _assemble(
        self, u_total: np.ndarray, load_factor: float, compute_stiffness: bool = True
    ) -> Tuple[Optional[sp.csc_matrix], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Assemble macroscopic tangent stiffness Kg, internal force F_int, and GP fields."""
        nele = self.mesh.nele
        lint = self.kin.lint
        ele_ndof = 2 * self.kin.nel

        ue = u_total[self.kin.lm]  # (nele, ele_ndof)
        grad_u = np.einsum("elji,ei->elj", self.kin.Bm, ue)
        F_all = grad_u.copy()
        F_all[:, :, 0] += 1.0
        F_all[:, :, 3] += 1.0

        if self.surrogate is not None:
            # Fully batched evaluation across all (nele * lint) macroscopic Gauss points at once
            F_flat = F_all.reshape(-1, 4)
            F_mats = np.empty((F_flat.shape[0], 2, 2), dtype=np.float64)
            F_mats[:, 0, 0] = F_flat[:, 0]
            F_mats[:, 1, 0] = F_flat[:, 1]
            F_mats[:, 0, 1] = F_flat[:, 2]
            F_mats[:, 1, 1] = F_flat[:, 3]
            P_flat, A_flat = self.surrogate.evaluate_constitutive_batch(
                F_mats, rot_angle=self.cfg.rot_angle
            )
            P_all = P_flat.reshape(nele, lint, 4)
            A_all = A_flat.reshape(nele, lint, 4, 4)
        else:
            P_all = np.empty((nele, lint, 4), dtype=np.float64)
            A_all = np.empty((nele, lint, 4, 4), dtype=np.float64)
            for e in range(nele):
                for ipt in range(lint):
                    fv = F_all[e, ipt]
                    F_mat = np.array([[fv[0], fv[2]], [fv[1], fv[3]]], dtype=np.float64)
                    P_all[e, ipt], A_all[e, ipt] = self._evaluate_material_point(F_mat)

        fe = np.einsum("el,elji,elj->ei", self.kin.dvol, self.kin.Bm, P_all)
        F_int = np.bincount(self._f_rows, weights=fe.reshape(-1), minlength=self.ndof)

        Kg: Optional[sp.csc_matrix] = None
        if compute_stiffness:
            AB = np.einsum("eljk,elki->elji", A_all, self.kin.Bm)
            ke = np.einsum("el,elji,eljk->eik", self.kin.dvol, self.kin.Bm, AB)
            Kg = sp.csc_matrix((ke.reshape(-1), (self._k_rows, self._k_cols)), shape=(self.ndof, self.ndof))

        F_ext = np.zeros(self.ndof, dtype=np.float64)
        F_ext[self.free_dof] = self.Pf_ref * load_factor
        return Kg, F_int, F_ext, F_all, P_all

    def _newton_raphson_step(
        self,
        u_prev: np.ndarray,
        load_factor: float,
        Kg_prev: Optional[sp.csc_matrix],
        is_first_step: bool,
    ) -> Tuple[bool, np.ndarray, Optional[sp.csc_matrix], np.ndarray, np.ndarray, np.ndarray, int, List[float]]:
        """Execute one macroscopic Newton-Raphson load step (ports ``newt_raphson.m``)."""
        free = self.free_dof
        supp = self.supp_dof
        Us_new = self.Us_ref * load_factor

        u_curr = u_prev.copy()
        if self.cfg.disp_control and len(free) > 0:
            if is_first_step or Kg_prev is None:
                Kg0, _, _, _, _ = self._assemble(u_prev, load_factor, compute_stiffness=True)
                Kg_use = Kg0
            else:
                Kg_use = Kg_prev
            u_curr[supp] = Us_new
            du_s = u_curr[supp] - u_prev[supp]
            if np.any(du_s != 0.0):
                rhs = -(Kg_use[free, :][:, supp] @ du_s)
                du_f = spla.spsolve(Kg_use[free, :][:, free], rhs)
                u_curr[free] = u_curr[free] + du_f
        else:
            u_curr[supp] = Us_new

        # If there are no free DOFs (e.g. simple shear single-element test), one evaluation suffices
        if len(free) == 0:
            Kg, F_int, _, F_all, P_all = self._assemble(u_curr, load_factor, compute_stiffness=False)
            return True, u_curr, Kg, F_int, F_all, P_all, 0, [0.0]

        Kg, F_int, F_ext, F_all, P_all = self._assemble(u_curr, load_factor, compute_stiffness=True)
        R = F_int - F_ext
        ext_norm = float(np.linalg.norm(F_ext))
        if ext_norm > 0.0 and float(np.linalg.norm(R[free])) / ext_norm < 1e-8:
            return True, u_curr, Kg, F_int, F_all, P_all, 0, [float(np.linalg.norm(R[free]))]

        tol_hist: List[float] = []
        for it in range(1, self.cfg.max_iter + 1):
            assert Kg is not None
            Kff = Kg[free, :][:, free]
            try:
                du_f = -spla.spsolve(Kff, R[free])
            except RuntimeError:
                return False, u_curr, Kg, F_int, F_all, P_all, it, tol_hist

            if not np.all(np.isfinite(du_f)):
                return False, u_curr, Kg, F_int, F_all, P_all, it, tol_hist

            u_curr[free] = u_curr[free] + du_f
            Kg, F_int, F_ext, F_all, P_all = self._assemble(u_curr, load_factor, compute_stiffness=True)
            R = F_int - F_ext

            tol = float(np.linalg.norm(R[free])) if self.cfg.tol_rforce else abs(float(np.dot(du_f, R[free])))
            tol_hist.append(tol)
            if tol < self.cfg.tol_cr:
                return True, u_curr, Kg, F_int, F_all, P_all, it, tol_hist

        return False, u_curr, Kg, F_int, F_all, P_all, self.cfg.max_iter, tol_hist

    def _make_step_state(
        self,
        step_index: int,
        load_ratio: float,
        u_total: np.ndarray,
        F_int: np.ndarray,
        F_all: np.ndarray,
        P_all: np.ndarray,
        num_iter: int,
        tol_hist: List[float],
    ) -> MacroStepState:
        nodal_disp = u_total.reshape(self.mesh.nnodes, 2).copy()
        react = np.zeros(self.ndof, dtype=np.float64)
        react[self.supp_dof] = F_int[self.supp_dof]
        nodal_react = react.reshape(self.mesh.nnodes, 2)
        return MacroStepState(
            step_index=step_index,
            load_ratio=load_ratio,
            nodal_disp=nodal_disp,
            nodal_react=nodal_react,
            ele_strain=F_all.copy(),
            ele_stress=P_all.copy(),
            num_iter=num_iter,
            tol_history=list(tol_hist),
        )

    def solve(self) -> MacroFE2Result:
        """Run the complete nonlinear macroscopic FE2 analysis."""
        t0 = time.perf_counter()
        nele = self.mesh.nele
        lint = self.kin.lint

        u_prev = np.zeros(self.ndof, dtype=np.float64)
        Kg_prev: Optional[sp.csc_matrix] = None

        # Step 0: undeformed reference configuration
        I_gp = np.broadcast_to(np.array([1.0, 0.0, 0.0, 1.0]), (nele, lint, 4)).copy()
        Z_gp = np.zeros((nele, lint, 4), dtype=np.float64)
        steps: List[MacroStepState] = [
            MacroStepState(
                step_index=0,
                load_ratio=0.0,
                nodal_disp=np.zeros((self.mesh.nnodes, 2), dtype=np.float64),
                nodal_react=np.zeros((self.mesh.nnodes, 2), dtype=np.float64),
                ele_strain=I_gp,
                ele_stress=Z_gp,
                num_iter=0,
                tol_history=[],
            )
        ]

        if self.cfg.verbose:
            print(f"[MacroFE2Solver | mode={self.mode} | rot={np.degrees(self.cfg.rot_angle):.1f} deg]")
            print("  Step   LoadRatio   Iter   Tolerance")

        converged_all = True
        if self.cfg.scheme_type == 1:
            # Fixed-step load/displacement control
            for s in range(1, self.cfg.num_steps + 1):
                lf = s / self.cfg.num_steps
                ok, u_new, Kg_new, F_int, F_all, P_all, nit, thist = self._newton_raphson_step(
                    u_prev, lf, Kg_prev, is_first_step=(s == 1)
                )
                if not ok:
                    converged_all = False
                    break
                u_prev, Kg_prev = u_new, Kg_new
                steps.append(self._make_step_state(s, lf, u_prev, F_int, F_all, P_all, nit, thist))
                if self.cfg.verbose:
                    print(f"  {s:4d}   {lf:9.4f}   {nit:4d}   {thist[-1] if thist else 0.0:11.4e}")

        elif self.cfg.scheme_type == 6:
            # Prescribed all-DOFs monotonic (no NR iterations, matching case 6 of global_nonlinear_solver_fe2.m)
            incr = self.cfg.ini_incr
            lf_prev = 0.0
            s = 1
            while True:
                lf = min(lf_prev + incr, 1.0)
                u_curr = u_prev.copy()
                u_curr[self.supp_dof] = self.Us_ref * lf
                _, F_int, _, F_all, P_all = self._assemble(u_curr, lf, compute_stiffness=False)
                u_prev = u_curr
                lf_prev = lf
                steps.append(self._make_step_state(s, lf, u_prev, F_int, F_all, P_all, 0, [0.0]))
                if self.cfg.verbose and (s == 1 or s % 10 == 0 or lf >= 1.0 - 1e-12):
                    print(f"  {s:4d}   {lf:9.4f}      0   0.0000e+00")
                if lf >= 1.0 - 1e-12:
                    break
                s += 1

        elif self.cfg.scheme_type == 2:
            # Adaptive variable-step Newton-Raphson (matching case 2 of global_nonlinear_solver_fe2.m)
            incr = self.cfg.ini_incr
            lf_prev = 0.0
            s = 1
            while True:
                lf = min(lf_prev + incr, 1.0)
                ok, u_new, Kg_new, F_int, F_all, P_all, nit, thist = self._newton_raphson_step(
                    u_prev, lf, Kg_prev, is_first_step=(s == 1)
                )
                if ok:
                    u_prev, Kg_prev, lf_prev = u_new, Kg_new, lf
                    steps.append(self._make_step_state(s, lf, u_prev, F_int, F_all, P_all, nit, thist))
                    if self.cfg.verbose:
                        print(f"  {s:4d}   {lf:9.4f}   {nit:4d}   {thist[-1] if thist else 0.0:11.4e}")
                    if lf >= 1.0 - 1e-15:
                        break
                    s += 1
                    if nit > self.cfg.iter_d + self.cfg.iter_buffer:
                        incr = incr * np.sqrt(self.cfg.iter_d / nit)
                    else:
                        incr = incr * self.cfg.incr_factor
                    incr = float(np.clip(incr, self.cfg.min_incr, self.cfg.max_incr))
                elif incr > self.cfg.min_incr * (1.0 + 1e-12):
                    if self.cfg.verbose:
                        print(f"  {s:4d}*  {lf:9.4f}   {nit:4d}   cutback -> {0.5 * incr:.4e}")
                    incr = max(0.5 * incr, self.cfg.min_incr)
                else:
                    converged_all = False
                    break
        else:
            raise ValueError(f"Unsupported scheme_type={self.cfg.scheme_type}")

        elapsed = time.perf_counter() - t0
        return MacroFE2Result(
            converged=converged_all,
            mode=self.mode,
            rot_angle=self.cfg.rot_angle,
            elapsed_seconds=elapsed,
            mesh=self.mesh,
            steps=steps,
        )
