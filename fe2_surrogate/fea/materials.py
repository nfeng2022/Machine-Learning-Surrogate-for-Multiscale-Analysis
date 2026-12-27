"""Regularized compressible Neo-Hookean hyperelastic constitutive law (finite strain).

Ports ``mat_reg_neo_hookean_topopt.m``, ``pushr4f.m``, and ``strain_energy_uj.m``
from CPSSL-FEA in fully vectorized NumPy form.

Free energy density (Paper Eq. A9, energy_id=2):
    psi(C) = 0.5 * kappa * (J - 1)^2 + 0.5 * mu * (I1_bar - 3)
where:
    C = F^T F,  J = det(F),  I1_bar = J^{-2/3} tr(C),
    mu = E / (2 (1 + nu)),  kappa = E / (3 (1 - 2 nu)).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple
import numpy as np


@dataclass(frozen=True)
class NeoHookeanMaterial:
    """Parameters for a regularized compressible Neo-Hookean phase."""

    E: float
    nu: float
    energy_id: int = 2  # 2 => U(J) = 0.5 * kappa * (J - 1)^2

    @property
    def mu(self) -> float:
        return 0.5 * self.E / (1.0 + self.nu)

    @property
    def kappa(self) -> float:
        return self.E / (3.0 * (1.0 - 2.0 * self.nu))


def _volumetric_energy(
    kb: np.ndarray, J: np.ndarray, energy_id: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute volumetric energy U(J), U'(J), and U''(J) matching ``strain_energy_uj.m``."""
    if energy_id == 1:
        u = kb * (J**2 - 1.0 - 2.0 * np.log(J)) * 0.25
        uj = kb * (J - 1.0 / J) * 0.5
        ujj = kb * (1.0 + 1.0 / (J**2)) * 0.5
    elif energy_id == 2:
        u = 0.5 * kb * (J - 1.0) ** 2
        uj = kb * (J - 1.0)
        ujj = kb
    elif energy_id == 3:
        logJ = np.log(J)
        u = 0.5 * kb * logJ**2
        uj = kb * logJ / J
        ujj = (kb / J - uj) / J
    elif energy_id == 4:
        u = 2.0 * kb * (J - 1.0 - np.log(J))
        uj = kb * (2.0 - 1.0 / J)
        ujj = kb / (J**2)
    else:
        raise ValueError(f"Unsupported energy_id={energy_id}")
    return u, uj, ujj


def neo_hookean_3d(
    F: np.ndarray, E: float, nu: float, energy_id: int = 2
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Evaluate 3D regularized Neo-Hookean 1st PK stress P, tangent A=dP/dF, and energy.

    Args:
        F: (3, 3) deformation gradient.

    Returns:
        P: (3, 3) 1st Piola-Kirchhoff stress.
        A: (3, 3, 3, 3) mixed tangent moduli A[i, J, k, L] = dP[i, J] / dF[k, L].
        psi: scalar stored strain energy density.
    """
    F = np.asarray(F, dtype=np.float64).reshape(3, 3)
    mu = 0.5 * E / (1.0 + nu)
    kb = E / (3.0 * (1.0 - 2.0 * nu))

    I3 = np.eye(3, dtype=np.float64)
    C = F.T @ F
    Ci = np.linalg.inv(C)
    I1 = float(np.trace(C))
    J = abs(float(np.linalg.det(F)))

    c0 = mu * (J ** (-2.0 / 3.0))
    S_dev = c0 * (I3 - (I1 / 3.0) * Ci)

    u_vol, uj, ujj = _volumetric_energy(np.asarray(kb), np.asarray(J), energy_id)
    S_vol = float(J * uj) * Ci
    S = S_vol + S_dev
    P = F @ S

    # T_{ijkl} = d(C^{-1})_{ij} / dC_{kl} = -0.5 * (Ci_{ik} Ci_{jl} + Ci_{il} Ci_{jk})
    T = -0.5 * (np.einsum("ik,jl->ijkl", Ci, Ci) + np.einsum("il,jk->ijkl", Ci, Ci))
    Cit = np.einsum("ij,kl->ijkl", Ci, Ci)
    I3Ci = np.einsum("ij,kl->ijkl", I3, Ci)

    a0_v = 2.0 * J * float(uj)
    a0_d = -(2.0 / 3.0) * c0 * I1
    a1_v = J * float(uj) + (J**2) * float(ujj)
    a1_d = (2.0 / 9.0) * c0 * I1
    a2 = -(2.0 / 3.0) * c0

    C_mat = (a0_v + a0_d) * T + (a1_v + a1_d) * Cit + a2 * (I3Ci + np.einsum("ij,kl->ijkl", Ci, I3))

    # Push-forward A_{iJkL} = delta_{ik} S_{JL} + F_{ip} F_{kq} C_mat_{pJqL}
    A = np.einsum("ik,jl->ijkl", I3, S) + np.einsum("ip,kq,pjql->ijkl", F, F, C_mat)
    psi = float(u_vol) + 0.5 * (c0 * I1 - 3.0 * mu)
    return P, A, psi


def neo_hookean_2d_batch(
    F2: np.ndarray,
    E: np.ndarray,
    nu: np.ndarray,
    energy_id: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized plane-strain regularized Neo-Hookean stress & tangent for a batch of 2x2 F.

    Args:
        F2: (..., 2, 2) in-plane deformation gradients (F_33 = 1, F_13 = F_23 = 0).
        E:  (...,) or scalar Young's modulus broadcastable to F2.shape[:-2].
        nu: (...,) or scalar Poisson's ratio broadcastable to F2.shape[:-2].
        energy_id: volumetric energy selector (default 2: 0.5 * kappa * (J - 1)^2).

    Returns:
        P_vec: (..., 4)    column-major 1st PK stress [P11, P21, P12, P22].
        A_mat: (..., 4, 4) column-major mixed tangent d[P11, P21, P12, P22] / d[F11, F21, F12, F22].
    """
    batch_shape = F2.shape[:-2]
    F2_flat = F2.reshape(-1, 2, 2)
    n = F2_flat.shape[0]

    E_flat = np.broadcast_to(np.asarray(E, dtype=np.float64), batch_shape).reshape(n)
    nu_flat = np.broadcast_to(np.asarray(nu, dtype=np.float64), batch_shape).reshape(n)
    mu = 0.5 * E_flat / (1.0 + nu_flat)
    kb = E_flat / (3.0 * (1.0 - 2.0 * nu_flat))

    # Plane-strain kinematics: C = block_diag(C2, 1), det(F) = det(F2)
    C2 = np.einsum("nji,njk->nik", F2_flat, F2_flat)  # F2^T F2
    detF = F2_flat[:, 0, 0] * F2_flat[:, 1, 1] - F2_flat[:, 0, 1] * F2_flat[:, 1, 0]
    J = np.abs(detF)
    detC = C2[:, 0, 0] * C2[:, 1, 1] - C2[:, 0, 1] * C2[:, 1, 0]
    inv_detC = 1.0 / detC

    Ci2 = np.empty_like(C2)
    Ci2[:, 0, 0] = C2[:, 1, 1] * inv_detC
    Ci2[:, 1, 1] = C2[:, 0, 0] * inv_detC
    Ci2[:, 0, 1] = -C2[:, 0, 1] * inv_detC
    Ci2[:, 1, 0] = -C2[:, 1, 0] * inv_detC

    I1 = C2[:, 0, 0] + C2[:, 1, 1] + 1.0
    I2 = np.eye(2, dtype=np.float64)[None, :, :]

    c0 = mu * np.power(J, -2.0 / 3.0)
    _, uj, ujj = _volumetric_energy(kb, J, energy_id)

    S_dev = c0[:, None, None] * (I2 - (I1 / 3.0)[:, None, None] * Ci2)
    S_vol = (J * uj)[:, None, None] * Ci2
    S2 = S_vol + S_dev
    P2 = np.einsum("nij,njk->nik", F2_flat, S2)

    # 2x2x2x2 in-plane material tangent C_mat_{pqrs} (only indices 0,1 contribute to 2D push-forward)
    T2 = -0.5 * (
        np.einsum("nik,njl->nijkl", Ci2, Ci2) + np.einsum("nil,njk->nijkl", Ci2, Ci2)
    )
    Cit2 = np.einsum("nij,nkl->nijkl", Ci2, Ci2)
    I2Ci = np.einsum("nij,nkl->nijkl", np.broadcast_to(I2, (n, 2, 2)), Ci2)
    CiI2 = np.einsum("nij,nkl->nijkl", Ci2, np.broadcast_to(I2, (n, 2, 2)))

    a0 = (2.0 * J * uj - (2.0 / 3.0) * c0 * I1)[:, None, None, None, None]
    a1 = (J * uj + (J**2) * ujj + (2.0 / 9.0) * c0 * I1)[:, None, None, None, None]
    a2 = (-(2.0 / 3.0) * c0)[:, None, None, None, None]

    C_mat2 = a0 * T2 + a1 * Cit2 + a2 * (I2Ci + CiI2)

    # Push-forward A_{iJkL} = delta_{ik} S_{JL} + F_{ip} F_{kq} C_mat_{pJqL}
    A_geo = np.einsum("ik,njl->nijkl", np.eye(2, dtype=np.float64), S2)
    A_mat4 = A_geo + np.einsum("nip,nkq,npjql->nijkl", F2_flat, F2_flat, C_mat2)

    # Pack into column-major order [11, 21, 12, 22] => (i, j) in [(0,0), (1,0), (0,1), (1,1)]
    P_vec = np.stack([P2[:, 0, 0], P2[:, 1, 0], P2[:, 0, 1], P2[:, 1, 1]], axis=-1)
    # Transpose (n, i, j, k, l) -> (n, j, i, l, k) so C-order reshape gives column-major (i + 2*j, k + 2*l)
    A_mat = A_mat4.transpose(0, 2, 1, 4, 3).reshape(n, 4, 4)

    return P_vec.reshape(*batch_shape, 4), A_mat.reshape(*batch_shape, 4, 4)
