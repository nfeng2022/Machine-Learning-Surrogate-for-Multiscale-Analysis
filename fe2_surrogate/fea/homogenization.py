"""Microscale finite-strain 1st-order computational homogenization solver.

Ports ``homogenization_analysis.m``, ``newt_raphson_unitcell.m``,
``assemble_micro_mesh.m``, ``assemble_element_matrices_micro.m``,
``RVE_analysis.m``, and ``Get_CS_from_FP.m`` in vectorized NumPy/SciPy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from fe2_surrogate.fea.elements import ElementKinematics, build_element_kinematics
from fe2_surrogate.fea.materials import NeoHookeanMaterial, neo_hookean_2d_batch
from fe2_surrogate.fea.rve_bc import PeriodicRVE, build_periodic_rve
from fe2_surrogate.io.mesh_reader import MeshData


@dataclass
class HomogenizationStep:
    """Converged microscale state at one incremental loading step."""

    load_ratio: float
    F_mac: np.ndarray        # (4,) [F11, F21, F12, F22]
    P_mac: np.ndarray        # (4,) [P11, P21, P12, P22]
    A_mac: Optional[np.ndarray]  # (4, 4) mixed homogenized tangent dP/dF
    u_micro: np.ndarray      # (nnodes, 2) microscopic nodal displacements
    num_iter: int


@dataclass
class HomogenizationResult:
    """Output of a deformation-driven microscale RVE homogenization solve."""

    converged: bool
    F_mac: np.ndarray        # (2, 2)
    P_mac: np.ndarray        # (4,) column-major [P11, P21, P12, P22]
    A_mac: np.ndarray        # (4, 4) column-major dP/dF
    u_micro: np.ndarray      # (nnodes, 2) converged micro displacements
    F_micro_elem: np.ndarray # (nele, lint, 2, 2) micro deformation gradients
    P_micro_elem: np.ndarray # (nele, lint, 2, 2) micro 1st PK stresses
    steps: List[HomogenizationStep] = field(default_factory=list)


def convert_fpa_to_cs_cm(
    F_vec: np.ndarray, P_vec: np.ndarray, A_mat: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert (F, P, A=dP/dF) to frame-invariant symmetric (C, S, dS_sym/dC_sym).

    Exact port of ``Get_CS_from_FP.m``:
        F_vec: (4,)   [F11, F21, F12, F22]
        P_vec: (4,)   [P11, P21, P12, P22]
        A_mat: (4, 4) dP_vec / dF_vec
    Returns:
        C_sym:       (3,) [C11, C21, C22]
        S_sym:       (3,) [S11, S21, S22]
        dSsym_dCsym: (9,) column-major flattened 3x3 Jacobian dS_sym/dC_sym
    """
    F = np.asarray(F_vec, dtype=np.float64).reshape((2, 2), order="F")
    P = np.asarray(P_vec, dtype=np.float64).reshape((2, 2), order="F")
    A = np.asarray(A_mat, dtype=np.float64).reshape(4, 4)

    I2 = np.eye(2, dtype=np.float64)
    ones2 = np.ones((2, 2), dtype=np.float64)

    C = F.T @ F
    Fi = np.linalg.inv(F)
    Ci = np.linalg.inv(C)
    S = Fi @ P

    Fi_m = np.kron(I2, Fi)
    CC = np.kron(ones2, Ci)
    SS = np.kron(S.T, ones2)
    Cm = Fi_m @ A @ Fi_m.T - CC * SS  # 2 * dS/dC (4x4)

    dSdC = 0.5 * Cm
    dS_dCsym = np.column_stack([dSdC[:, 0], dSdC[:, 1] + dSdC[:, 2], dSdC[:, 3]])
    dSsym_dCsym = np.vstack([dS_dCsym[0, :], 0.5 * (dS_dCsym[1, :] + dS_dCsym[2, :]), dS_dCsym[3, :]])

    C_sym = np.array([C[0, 0], C[1, 0], C[1, 1]], dtype=np.float64)
    S_sym = np.array([S[0, 0], S[1, 0], S[1, 1]], dtype=np.float64)
    return C_sym, S_sym, dSsym_dCsym.reshape(-1, order="F")


class HomogenizationSolver:
    """Vectorized 2D finite-strain periodic RVE homogenization solver."""

    def __init__(
        self,
        mesh: MeshData,
        materials: Sequence[NeoHookeanMaterial],
        rve_shape: str = "rectangular",
        int_pts: Optional[int] = None,
        thickness: float = 1.0,
        ini_incr: float = 0.2,
        min_incr: float = 1e-4,
        max_incr: float = 0.5,
        iter_d: int = 5,
        iter_buffer: int = 1,
        incr_factor: float = 1.5,
        max_iter: int = 10,
        tol_cr: float = 1e-12,
        tol_rforce: bool = False,
        disp_control_predictor: bool = True,
    ) -> None:
        self.mesh = mesh
        self.materials = list(materials)
        self.kin: ElementKinematics = build_element_kinematics(mesh, int_pts=int_pts, thickness=thickness)
        self.rve: PeriodicRVE = build_periodic_rve(mesh, rve_shape=rve_shape, thickness=thickness)

        self.ini_incr = ini_incr
        self.min_incr = min_incr
        self.max_incr = max_incr
        self.iter_d = iter_d
        self.iter_buffer = iter_buffer
        self.incr_factor = incr_factor
        self.max_iter = max_iter
        self.tol_cr = tol_cr
        self.tol_rforce = tol_rforce
        self.disp_control_predictor = disp_control_predictor

        # Precompute per-element material arrays (nele, lint)
        mat_ids = mesh.material_ids
        E_elem = np.array([self.materials[m].E for m in mat_ids], dtype=np.float64)
        nu_elem = np.array([self.materials[m].nu for m in mat_ids], dtype=np.float64)
        self.E_gp = np.broadcast_to(E_elem[:, None], (mesh.nele, self.kin.lint)).copy()
        self.nu_gp = np.broadcast_to(nu_elem[:, None], (mesh.nele, self.kin.lint)).copy()
        self.energy_id = self.materials[0].energy_id

        # Precompute sparse COO index arrays for global tangent stiffness assembly
        ele_ndof = 2 * self.kin.nel
        lm = self.kin.lm  # (nele, ele_ndof)
        self._k_rows = np.repeat(lm, ele_ndof, axis=1).reshape(-1)
        self._k_cols = np.tile(lm, (1, ele_ndof)).reshape(-1)
        self._f_rows = lm.reshape(-1)

        # Precompute static Lagrange-multiplier saddle-point blocks
        ndof = self.rve.ndof
        n_c1 = 2
        n_c2 = 2 * len(self.rve.all_pairs)
        self._M1 = self.rve.M1
        self._M2 = self.rve.M2
        self._M1T = self._M1.T.tocsc()
        self._M2T = self._M2.T.tocsc()

        # Precompute constant sparse matrix for off-diagonal constraint blocks in Jacobian
        self._K_constraints = sp.bmat(
            [
                [None, self._M1T, self._M2T],
                [self._M1, None, None],
                [self._M2, None, None],
            ],
            format="csc",
        )
        self._Lmat00_dense = self.rve.Lmat00.toarray()

    def _assemble(self, u_total: np.ndarray, F_mac_vec: np.ndarray) -> Tuple[sp.csc_matrix, np.ndarray, np.ndarray]:
        """Assemble enlarged Jacobian Kg, residual F_int, and external vector F_ext."""
        ndof = self.rve.ndof
        u_disp = u_total[:ndof]
        lam = u_total[ndof : ndof + 2]
        mu = u_total[ndof + 2 :]

        # Element nodal displacements: (nele, 2*nel)
        ue = u_disp[self.kin.lm]
        # Displacement gradient at Gauss points: (nele, lint, 4) in [dux/dx, duy/dx, dux/dy, duy/dy]
        grad_u = np.einsum("elji,ei->elj", self.kin.Bm, ue)
        F_vec = grad_u.copy()
        F_vec[:, :, 0] += 1.0
        F_vec[:, :, 3] += 1.0

        # Reshape to (nele, lint, 2, 2) with F11=0, F21=1, F12=2, F22=3
        F2 = np.empty((self.mesh.nele, self.kin.lint, 2, 2), dtype=np.float64)
        F2[:, :, 0, 0] = F_vec[:, :, 0]
        F2[:, :, 1, 0] = F_vec[:, :, 1]
        F2[:, :, 0, 1] = F_vec[:, :, 2]
        F2[:, :, 1, 1] = F_vec[:, :, 3]

        P_vec, A_mat = neo_hookean_2d_batch(F2, self.E_gp, self.nu_gp, energy_id=self.energy_id)

        # Element internal forces fe = sum_gp dvol * Bm^T @ P_vec -> (nele, ele_ndof)
        fe = np.einsum("el,elji,elj->ei", self.kin.dvol, self.kin.Bm, P_vec)
        # Element tangent stiffness ke = sum_gp dvol * Bm^T @ A_mat @ Bm -> (nele, ele_ndof, ele_ndof)
        AB = np.einsum("eljk,elki->elji", A_mat, self.kin.Bm)
        ke = np.einsum("el,elji,eljk->eik", self.kin.dvol, self.kin.Bm, AB)

        F_int_u = np.bincount(self._f_rows, weights=fe.reshape(-1), minlength=ndof)
        K_uu = sp.csc_matrix((ke.reshape(-1), (self._k_rows, self._k_cols)), shape=(ndof, ndof))

        # Enlarge K_uu into (ntotal, ntotal) and add constant constraint blocks
        ntotal = self.rve.ntotal
        K_uu_pad = sp.csc_matrix(
            (K_uu.data, K_uu.indices, np.concatenate([K_uu.indptr, np.full(ntotal - ndof, K_uu.nnz)])),
            shape=(ntotal, ntotal),
        )
        Kg = K_uu_pad + self._K_constraints

        F_int = np.concatenate(
            [
                F_int_u + self._M1T @ lam + self._M2T @ mu,
                self._M1 @ u_disp,
                self._M2 @ u_disp,
            ]
        )
        I2_vec = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float64)
        F_ext = -(self.rve.Lmat00 @ (F_mac_vec - I2_vec))
        return Kg, F_int, F_ext

    def _compute_micro_fields(self, u_disp: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute microscale deformation gradient and 1st PK stress at all Gauss points."""
        ue = u_disp[self.kin.lm]
        grad_u = np.einsum("elji,ei->elj", self.kin.Bm, ue)
        F_vec = grad_u.copy()
        F_vec[:, :, 0] += 1.0
        F_vec[:, :, 3] += 1.0
        F2 = np.empty((self.mesh.nele, self.kin.lint, 2, 2), dtype=np.float64)
        F2[:, :, 0, 0] = F_vec[:, :, 0]
        F2[:, :, 1, 0] = F_vec[:, :, 1]
        F2[:, :, 0, 1] = F_vec[:, :, 2]
        F2[:, :, 1, 1] = F_vec[:, :, 3]
        P_vec, _ = neo_hookean_2d_batch(F2, self.E_gp, self.nu_gp, energy_id=self.energy_id)
        P2 = np.empty_like(F2)
        P2[:, :, 0, 0] = P_vec[:, :, 0]
        P2[:, :, 1, 0] = P_vec[:, :, 1]
        P2[:, :, 0, 1] = P_vec[:, :, 2]
        P2[:, :, 1, 1] = P_vec[:, :, 3]
        return F2, P2

    def solve(
        self,
        F_mac: np.ndarray,
        record_all_steps: bool = False,
        compute_step_tangents: bool = False,
        max_incr_override: Optional[float] = None,
        ini_incr_override: Optional[float] = None,
    ) -> HomogenizationResult:
        """Solve periodic RVE BVP driven by macroscopic deformation gradient ``F_mac``.

        Args:
            F_mac: (2, 2) matrix or (4,) column-major vector [F11, F21, F12, F22].
            record_all_steps: if True, store every converged load step (used for data generation & animation).
            compute_step_tangents: if True, compute homogenized A_mac at every recorded step.
            max_incr_override: override adaptive maximum step increment.
            ini_incr_override: override initial step increment.
        """
        F_arr = np.asarray(F_mac, dtype=np.float64)
        if F_arr.shape == (2, 2):
            F_target = F_arr.reshape(-1, order="F")
            F_mat = F_arr.copy()
        else:
            F_target = F_arr.reshape(4)
            F_mat = F_target.reshape((2, 2), order="F")

        I2_vec = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float64)
        ndof = self.rve.ndof
        ntotal = self.rve.ntotal

        u_prev = np.zeros(ntotal, dtype=np.float64)
        F_prev = I2_vec.copy()
        load_ratio_prev = 0.0
        lu_prev: Optional[spla.SuperLU] = None

        max_incr = self.max_incr if max_incr_override is None else max_incr_override
        incr = self.ini_incr if ini_incr_override is None else ini_incr_override
        incr = min(incr, max_incr)

        steps: List[HomogenizationStep] = []
        if record_all_steps:
            # Record undeformed state (step 0) with exact initial tangent
            Kg0, _, _ = self._assemble(u_prev, I2_vec)
            lu0 = spla.splu(Kg0)
            lu_prev = lu0
            A0 = -(self._Lmat00_dense.T @ lu0.solve(self._Lmat00_dense)) / self.rve.volume if compute_step_tangents else None
            steps.append(
                HomogenizationStep(
                    load_ratio=0.0,
                    F_mac=I2_vec.copy(),
                    P_mac=np.zeros(4, dtype=np.float64),
                    A_mac=A0,
                    u_micro=np.zeros((self.mesh.nnodes, 2), dtype=np.float64),
                    num_iter=0,
                )
            )

        # Handle trivial undeformed input F == I
        if np.linalg.norm(F_target - I2_vec) < 1e-14:
            Kg0, _, _ = self._assemble(u_prev, I2_vec)
            lu0 = spla.splu(Kg0)
            A_mac = -(self._Lmat00_dense.T @ lu0.solve(self._Lmat00_dense)) / self.rve.volume
            F_mic, P_mic = self._compute_micro_fields(u_prev[:ndof])
            return HomogenizationResult(
                converged=True,
                F_mac=F_mat,
                P_mac=np.zeros(4, dtype=np.float64),
                A_mac=A_mac,
                u_micro=np.zeros((self.mesh.nnodes, 2), dtype=np.float64),
                F_micro_elem=F_mic,
                P_micro_elem=P_mic,
                steps=steps,
            )

        converged_all = False
        while True:
            load_ratio = min(load_ratio_prev + incr, 1.0)
            F_curr = I2_vec + (F_target - I2_vec) * load_ratio

            # Predictor step
            u_curr = u_prev.copy()
            if self.disp_control_predictor:
                if lu_prev is None:
                    Kg_pred, _, _ = self._assemble(u_prev, F_prev)
                    lu_prev = spla.splu(Kg_pred)
                rhs_pred = self.rve.Lmat00 @ (F_curr - F_prev)
                u_curr = u_curr - lu_prev.solve(rhs_pred)

            Kg, F_int, F_ext = self._assemble(u_curr, F_curr)
            R = F_int - F_ext
            ext_norm = float(np.linalg.norm(F_ext))

            step_ok = False
            num_iter = 0
            lu_curr: Optional[spla.SuperLU] = None
            if ext_norm > 0.0 and float(np.linalg.norm(R)) / ext_norm < 1e-8:
                step_ok = True
                lu_curr = spla.splu(Kg)
            else:
                for it in range(1, self.max_iter + 1):
                    num_iter = it
                    try:
                        lu_it = spla.splu(Kg)
                        du = -lu_it.solve(R)
                    except RuntimeError:
                        break
                    if not np.all(np.isfinite(du)):
                        break
                    u_curr = u_curr + du
                    Kg, F_int, F_ext = self._assemble(u_curr, F_curr)
                    R = F_int - F_ext
                    tol = float(np.linalg.norm(R)) if self.tol_rforce else abs(float(np.dot(du, R)))
                    if tol < self.tol_cr:
                        step_ok = True
                        lu_curr = spla.splu(Kg)
                        break

            if step_ok:
                u_prev = u_curr
                F_prev = F_curr
                load_ratio_prev = load_ratio
                lu_prev = lu_curr

                if record_all_steps:
                    mu_step = u_prev[ndof + 2 :]
                    P_step = (self.rve.Lmat.T @ mu_step) / self.rve.volume
                    A_step = (
                        -(self._Lmat00_dense.T @ lu_prev.solve(self._Lmat00_dense)) / self.rve.volume
                        if compute_step_tangents
                        else None
                    )
                    steps.append(
                        HomogenizationStep(
                            load_ratio=load_ratio,
                            F_mac=F_curr.copy(),
                            P_mac=P_step,
                            A_mac=A_step,
                            u_micro=u_prev[:ndof].reshape(self.mesh.nnodes, 2).copy(),
                            num_iter=num_iter,
                        )
                    )

                if load_ratio >= 1.0 - 1e-15:
                    converged_all = True
                    break

                if num_iter > self.iter_d + self.iter_buffer:
                    incr = incr * np.sqrt(self.iter_d / num_iter)
                else:
                    incr = min(incr * self.incr_factor, max_incr)
                incr = max(incr, self.min_incr)

            elif incr > self.min_incr * (1.0 + 1e-12):
                incr = max(0.5 * incr, self.min_incr)
            else:
                converged_all = False
                break

        # Compute homogenized P_mac and A_mac at final state (Paper Eqs. A10-A11)
        mu_final = u_prev[ndof + 2 :]
        P_mac = (self.rve.Lmat.T @ mu_final) / self.rve.volume
        if lu_prev is None:
            Kg_f, _, _ = self._assemble(u_prev, F_prev)
            lu_prev = spla.splu(Kg_f)
        A_mac = -(self._Lmat00_dense.T @ lu_prev.solve(self._Lmat00_dense)) / self.rve.volume
        F_mic, P_mic = self._compute_micro_fields(u_prev[:ndof])

        return HomogenizationResult(
            converged=converged_all,
            F_mac=F_mat,
            P_mac=P_mac,
            A_mac=A_mac,
            u_micro=u_prev[:ndof].reshape(self.mesh.nnodes, 2),
            F_micro_elem=F_mic,
            P_micro_elem=P_mic,
            steps=steps,
        )

    def solve_with_polar_decomposition(self, F_mac: np.ndarray) -> HomogenizationResult:
        """Solve RVE homogenization in the rotation-free frame U and push forward by R.

        Ports ``RVE_analysis.m``: F = R @ U => solve on U, then P = R P_U, A = R4 A_U R4^T.
        """
        F_mat = np.asarray(F_mac, dtype=np.float64).reshape((2, 2), order="F") if F_mac.size == 4 and F_mac.ndim == 1 else np.asarray(F_mac, dtype=np.float64).reshape(2, 2)
        eigvals, eigvecs = np.linalg.eigh(F_mat.T @ F_mat)
        U_mat = eigvecs @ np.diag(np.sqrt(np.maximum(eigvals, 1e-15))) @ eigvecs.T
        R_mat = F_mat @ np.linalg.inv(U_mat)

        res_U = self.solve(U_mat)
        R4 = np.kron(np.eye(2, dtype=np.float64), R_mat)
        P_rot = R4 @ res_U.P_mac
        A_rot = R4 @ res_U.A_mac @ R4.T

        return HomogenizationResult(
            converged=res_U.converged,
            F_mac=F_mat,
            P_mac=P_rot,
            A_mac=A_rot,
            u_micro=res_U.u_micro,
            F_micro_elem=res_U.F_micro_elem,
            P_micro_elem=res_U.P_micro_elem,
            steps=res_U.steps,
        )
