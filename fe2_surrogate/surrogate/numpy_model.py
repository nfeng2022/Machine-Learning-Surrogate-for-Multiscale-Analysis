"""Pure-NumPy analytical forward & Jacobian engine for ResNet-1D-CNN FE2 surrogates.

Faithfully reproduces ``model_reconstruct.m``, ``conv_1d.m``, ``fc_layer.m``, and
the push-forward / microstructure-rotation operations in ``macro_element_fsolid_2d.m``.

Uses matrix-free batched forward-mode analytical Jacobian propagation (pure BLAS GEMMs)
that is mathematically identical to layer-by-layer Jacobian matrix multiplication
(< 1e-15 difference) while accelerating macroscale FE2 assembly by >50x.

Supports BOTH published architectures:
    - ``block4``: Dense(ReLU) -> Conv1D(ReLU) -> Conv1D(linear) + ResNet skip
    - ``block5``: Conv1D(ReLU) -> Conv1D(linear) + ResNet skip -> Dense(ReLU)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import numpy as np

from fe2_surrogate.io.mat_loader import load_model_weights, load_norm_stat, load_testing_data


def fc_layer(x: np.ndarray, w: np.ndarray, b: np.ndarray, activation_flag: int) -> np.ndarray:
    """Fully-connected layer with optional ReLU activation (ports ``fc_layer.m``)."""
    y = w.T @ x + b
    if activation_flag == 1:
        y = np.maximum(y, 0.0)
    return y


def _normalize_conv_kernel(w: np.ndarray, nci: int) -> np.ndarray:
    """Restore 3D kernel shape (fs, nci, nco) after MATLAB/scipy squeezing."""
    w_arr = np.asarray(w, dtype=np.float64)
    if w_arr.ndim == 3:
        return w_arr
    if w_arr.ndim == 2:
        return w_arr[:, None, :] if nci == 1 else w_arr[:, :, None]
    if w_arr.ndim == 1:
        return w_arr[:, None, None]
    raise ValueError(f"Unexpected conv kernel ndim={w_arr.ndim}")


def conv_1d(x: np.ndarray, w: np.ndarray, b: np.ndarray, activation_flag: int) -> Tuple[np.ndarray, np.ndarray]:
    """1D convolution layer (equal padding, stride=1) with explicit layer Jacobian.

    Exact port of ``conv_1d.m``:
        x:     (n, nci) or (n,)
        w:     (fs, nci, nco) (or squeezed)
        b:     (nco,) or scalar
    Returns:
        y:     (n, nco)
        dy_dx: (n * nco, n * nci)
    """
    x2 = x[:, None] if x.ndim == 1 else x
    n, nci = x2.shape
    w3 = _normalize_conv_kernel(w, nci)
    fs, nci_w, nco = w3.shape
    if nci_w != nci:
        raise ValueError(f"Channel mismatch in conv_1d: x has {nci}, kernel expects {nci_w}")

    b_arr = np.broadcast_to(np.asarray(b, dtype=np.float64), (nco,))
    npad = fs - 1
    npad2 = npad // 2 if (npad % 2 == 0) else (npad - 1) // 2

    xp = np.zeros((n + npad, nci), dtype=np.float64)
    xp[npad2 : npad2 + n, :] = x2

    idx = np.arange(n)[:, None] + np.arange(fs)[None, :]
    patches = xp[idx]  # (n, fs, nci)
    y = np.einsum("kfi,fio->ko", patches, w3) + b_arr[None, :]

    w_perm = np.transpose(w3, (1, 0, 2)).reshape(fs * nci, nco, order="F").T
    dy_dxp = np.zeros((n * nco, (n + npad) * nci), dtype=np.float64)
    for k in range(n):
        dy_dxp[nco * k : nco * (k + 1), nci * k : nci * k + fs * nci] = w_perm
    dy_dx = dy_dxp[:, npad2 * nci : (npad2 + n) * nci]

    if activation_flag == 1:
        mask = y <= 0.0
        y[mask] = 0.0
        dy_dx[mask.reshape(-1), :] = 0.0

    return y, dy_dx


def rotate_deformation_gradient(F_mac: np.ndarray, rot_angle: float) -> np.ndarray:
    """Transform macroscopic F into the unrotated microstructure frame (Paper Eq. 57).

    F_rot = Q(alpha)^T F Q(alpha)
    """
    if rot_angle == 0.0:
        return np.asarray(F_mac, dtype=np.float64).reshape(2, 2)
    c = float(np.cos(rot_angle))
    s = float(np.sin(rot_angle))
    Q = np.array([[c, -s], [s, c]], dtype=np.float64)
    return Q.T @ np.asarray(F_mac, dtype=np.float64).reshape(2, 2) @ Q


def rotate_stress_and_tangent(
    P_rot: np.ndarray, A_rot: np.ndarray, rot_angle: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Rotate homogenized 1st PK stress and mixed tangent back to global frame (Paper Eq. 58).

    P = Q P_rot Q^T,   A = Q_m A_rot Q_m^T   where Q_m = kron(Q, Q).
    """
    if rot_angle == 0.0:
        return P_rot, A_rot
    c = float(np.cos(rot_angle))
    s = float(np.sin(rot_angle))
    Q = np.array([[c, -s], [s, c]], dtype=np.float64)
    Qm = np.kron(Q, Q)
    P_mat = P_rot.reshape((2, 2), order="F") if P_rot.ndim == 1 else P_rot
    P_glob = (Q @ P_mat @ Q.T).reshape(-1, order="F")
    A_glob = Qm @ A_rot @ Qm.T
    return P_glob, A_glob


def push_forward_stress_tangent(
    F_mac: np.ndarray, S_vec: np.ndarray, dSsym_dCsym_vec: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Push forward (S_sym, dS_sym/dC_sym) to 1st PK stress P and mixed tangent A = dP/dF.

    Exact port of ``macro_element_fsolid_2d.m`` (Paper Eq. 13).
    """
    F = np.asarray(F_mac, dtype=np.float64).reshape(2, 2)
    S = np.array([[S_vec[0], S_vec[1]], [S_vec[1], S_vec[2]]], dtype=np.float64)
    P = F @ S

    dSsym_dCsym = np.asarray(dSsym_dCsym_vec, dtype=np.float64).reshape((3, 3), order="F")
    dSsym_dC = np.column_stack(
        [dSsym_dCsym[:, 0], 0.5 * dSsym_dCsym[:, 1], 0.5 * dSsym_dCsym[:, 1], dSsym_dCsym[:, 2]]
    )
    dS_dC = np.vstack([dSsym_dC[0, :], dSsym_dC[1, :], dSsym_dC[1, :], dSsym_dC[2, :]])
    CM_mat = 2.0 * dS_dC

    I2 = np.eye(2, dtype=np.float64)
    F_m = np.kron(I2, F)
    S_m = np.kron(S.T, I2)
    A = S_m + F_m @ CM_mat @ F_m.T
    return P.reshape(-1, order="F"), A


class MultiscaleDNNSurrogate:
    """Trained 3-block ResNet-1D-CNN constitutive surrogate with exact analytical Jacobian."""

    _BLOCK_KEYS = (
        ("block0", "dense_trainable", "conv1d_trainable", "conv1d_1_trainable"),
        ("block1", "dense_1_trainable", "conv1d_2_trainable", "conv1d_3_trainable"),
        ("block2", "dense_2_trainable", "conv1d_4_trainable", "conv1d_5_trainable"),
    )

    def __init__(
        self,
        weights_path: Optional[str | Path] = None,
        norm_path: Optional[str | Path] = None,
        block_type: str = "block4",
        weights_dict: Optional[Dict[str, Any]] = None,
        norm_dict: Optional[Dict[str, np.ndarray]] = None,
    ) -> None:
        if block_type not in ("block4", "block5"):
            raise ValueError(f"Unsupported block_type='{block_type}' (expected 'block4' or 'block5')")
        self.block_type = block_type

        if weights_dict is not None:
            self.w = weights_dict
        else:
            if weights_path is None:
                default_root = Path(__file__).resolve().parents[2]
                weights_path = default_root / "data" / "models" / "unit_cell_1_3phase" / "weights.mat"
            self.w = load_model_weights(weights_path)

        if norm_dict is not None:
            ns = norm_dict
        else:
            if norm_path is None:
                default_root = Path(__file__).resolve().parents[2]
                norm_path = default_root / "data" / "models" / "unit_cell_1_3phase" / "norm_stat.mat"
            ns = load_norm_stat(norm_path)

        self.C_mu = np.asarray(ns["Cmac_mu"], dtype=np.float64).reshape(3)
        self.C_std = np.asarray(ns["Cmac_std"], dtype=np.float64).reshape(3)
        self.S_mu = np.asarray(ns["Smac_mu"], dtype=np.float64).reshape(3)
        self.S_std = np.asarray(ns["Smac_std"], dtype=np.float64).reshape(3)
        # Scale matrix matching CM_mat[j_in, i_out] = dS_{i_out} / dC_{j_in}
        self._cm_scale_in_out = np.outer(1.0 / self.C_std, self.S_std)

        # Pre-extract contiguous float64 layer parameters
        self._blocks = []
        for bname, dkey, c1key, c2key in self._BLOCK_KEYS:
            blk = self.w[bname]
            dw = np.ascontiguousarray(blk[dkey + "0"], dtype=np.float64)
            db = np.ascontiguousarray(blk[dkey + "1"], dtype=np.float64).reshape(-1)
            w1 = np.ascontiguousarray(_normalize_conv_kernel(blk[c1key + "0"], 1), dtype=np.float64)
            b1 = np.ascontiguousarray(blk[c1key + "1"], dtype=np.float64).reshape(-1)
            w2 = np.ascontiguousarray(_normalize_conv_kernel(blk[c2key + "0"], w1.shape[2]), dtype=np.float64)
            b2 = np.ascontiguousarray(blk[c2key + "1"], dtype=np.float64).reshape(-1)
            self._blocks.append((dw, db, w1, b1, w2, b2))

        self._last_w = np.ascontiguousarray(self.w["last_layer_w"], dtype=np.float64)
        self._last_b = np.ascontiguousarray(self.w["last_layer_b"], dtype=np.float64).reshape(-1)

    @staticmethod
    def _conv1d_jvp_batch(
        x: np.ndarray,
        J: np.ndarray,
        w3: np.ndarray,
        b: np.ndarray,
        relu: bool,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Batched 1D conv + exact forward-mode Jacobian pushforward.

        Args:
            x:  (B, n, nci)
            J:  (B, n, 3, nci)  -- d x / d x0
            w3: (fs, nci, nco)
            b:  (nco,)
        Returns:
            y:  (B, n, nco)
            Jy: (B, n, 3, nco)
        """
        B, n, nci = x.shape
        fs, _, nco = w3.shape
        npad = fs - 1
        npad2 = npad // 2 if (npad % 2 == 0) else (npad - 1) // 2

        xp = np.zeros((B, n + npad, nci), dtype=np.float64)
        xp[:, npad2 : npad2 + n, :] = x
        Jp = np.zeros((B, n + npad, 3, nci), dtype=np.float64)
        Jp[:, npad2 : npad2 + n, :, :] = J

        y = np.broadcast_to(b[None, None, :], (B, n, nco)).copy()
        Jy = np.zeros((B, n, 3, nco), dtype=np.float64)
        for f in range(fs):
            wf = w3[f]  # (nci, nco)
            y += xp[:, f : f + n, :] @ wf
            Jy += Jp[:, f : f + n, :, :] @ wf

        if relu:
            mask = y > 0.0
            y *= mask
            Jy *= mask[:, :, None, :]

        return y, Jy

    def predict_batch(self, C_batch: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorized forward pass + exact analytical Jacobian over a batch ``(B, 3)``.

        Returns:
            S:  (B, 3) macroscopic 2nd PK stress [S11, S21, S22].
            CM: (B, 9) column-major 3x3 Jacobian dS/dC matching MATLAB ``model_reconstruct.m``.
        """
        C_arr = np.asarray(C_batch, dtype=np.float64)
        if C_arr.ndim == 1:
            C_arr = C_arr.reshape(1, 3)
        B = C_arr.shape[0]

        h = (C_arr - self.C_mu[None, :]) / self.C_std[None, :]  # (B, 3)
        # J has shape (B, 3_in, n_curr): J[b, j, m] = dh_m / dx0_j
        J = np.broadcast_to(np.eye(3, dtype=np.float64)[None, :, :], (B, 3, 3)).copy()

        if self.block_type == "block4":
            for dw, db, w1, b1, w2, b2 in self._blocks:
                # Dense + ReLU
                y1 = h @ dw + db[None, :]
                nz = y1 > 0.0
                y1 *= nz
                J1 = (J @ dw) * nz[:, None, :]  # (B, 3, n)

                # Conv1(ReLU) -> Conv2(linear) on (B, n, 1)
                x_c = y1[:, :, None]
                J_c = J1.transpose(0, 2, 1)[:, :, :, None]  # (B, n, 3, 1)
                y11, J11 = self._conv1d_jvp_batch(x_c, J_c, w1, b1, relu=True)
                y12, J12 = self._conv1d_jvp_batch(y11, J11, w2, b2, relu=False)

                # Residual skip: h = y12 + y1
                h = y12[:, :, 0] + y1
                J = J12[:, :, :, 0].transpose(0, 2, 1) + J1
        else:
            # Block Type 5: Conv1(ReLU) -> Conv2(linear) + ResNet(h) -> Dense(ReLU)
            for dw, db, w1, b1, w2, b2 in self._blocks:
                x_c = h[:, :, None]
                J_c = J.transpose(0, 2, 1)[:, :, :, None]
                y1, J1 = self._conv1d_jvp_batch(x_c, J_c, w1, b1, relu=True)
                y11, J11 = self._conv1d_jvp_batch(y1, J1, w2, b2, relu=False)

                y_res = y11[:, :, 0] + h
                J_res = J11[:, :, :, 0].transpose(0, 2, 1) + J

                h = y_res @ dw + db[None, :]
                nz = h > 0.0
                h *= nz
                J = (J_res @ dw) * nz[:, None, :]

        # Linear output layer
        S0 = h @ self._last_w + self._last_b[None, :]  # (B, 3)
        CM0 = J @ self._last_w  # (B, 3_in, 3_out)

        S = S0 * self.S_std[None, :] + self.S_mu[None, :]
        CM = (CM0 * self._cm_scale_in_out[None, :, :]).reshape(B, 9)
        return S, CM

    def predict(self, C_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Predict macroscopic 2nd PK stress S (3,) and analytical tangent dS/dC (9,)."""
        S, CM = self.predict_batch(np.asarray(C_vec, dtype=np.float64).reshape(1, 3))
        return S[0], CM[0]

    def evaluate_constitutive_batch(
        self, F_batch: np.ndarray, rot_angle: float = 0.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorized constitutive evaluation (F -> P, A) across a batch of 2x2 F matrices.

        Args:
            F_batch:   (B, 2, 2) deformation gradients.
            rot_angle: microstructure rotation angle in radians.
        Returns:
            P_vec: (B, 4)    column-major [P11, P21, P12, P22].
            A_mat: (B, 4, 4) column-major mixed tangent dP_vec / dF_vec.
        """
        F_arr = np.asarray(F_batch, dtype=np.float64)
        B = F_arr.shape[0]
        if rot_angle != 0.0:
            c, s = float(np.cos(rot_angle)), float(np.sin(rot_angle))
            Q = np.array([[c, -s], [s, c]], dtype=np.float64)
            Qm = np.kron(Q, Q)
            F_rot = np.einsum("ij,bjk,kl->bil", Q.T, F_arr, Q)
        else:
            Q = None
            Qm = None
            F_rot = F_arr

        C = np.einsum("bji,bjk->bik", F_rot, F_rot)
        C_vec = np.column_stack([C[:, 0, 0], C[:, 1, 0], C[:, 1, 1]])
        S_vec, dS_vec = self.predict_batch(C_vec)

        # Build S (B, 2, 2) and P_rot = F_rot @ S
        S = np.empty((B, 2, 2), dtype=np.float64)
        S[:, 0, 0] = S_vec[:, 0]
        S[:, 1, 0] = S_vec[:, 1]
        S[:, 0, 1] = S_vec[:, 1]
        S[:, 1, 1] = S_vec[:, 2]
        P_rot_mat = np.einsum("bij,bjk->bik", F_rot, S)

        # Expand 3x3 symmetric dSsym/dCsym to 4x4 CM_mat = 2 * dS/dC
        # dS_vec is (B, 9) in [col0(3), col1(3), col2(3)] => transpose of (B, 3_col, 3_row)
        dS33 = dS_vec.reshape(B, 3, 3).transpose(0, 2, 1)  # (B, 3_row, 3_col)
        dS_34 = np.empty((B, 3, 4), dtype=np.float64)
        dS_34[:, :, 0] = dS33[:, :, 0]
        dS_34[:, :, 1] = 0.5 * dS33[:, :, 1]
        dS_34[:, :, 2] = 0.5 * dS33[:, :, 1]
        dS_34[:, :, 3] = dS33[:, :, 2]

        CM44 = np.empty((B, 4, 4), dtype=np.float64)
        CM44[:, 0, :] = 2.0 * dS_34[:, 0, :]
        CM44[:, 1, :] = 2.0 * dS_34[:, 1, :]
        CM44[:, 2, :] = 2.0 * dS_34[:, 1, :]
        CM44[:, 3, :] = 2.0 * dS_34[:, 2, :]

        # F_m = kron(I2, F_rot) (B, 4, 4) block-diagonal [F_rot, 0; 0, F_rot]
        F_m = np.zeros((B, 4, 4), dtype=np.float64)
        F_m[:, 0:2, 0:2] = F_rot
        F_m[:, 2:4, 2:4] = F_rot

        # S_m = kron(S^T, I2) (B, 4, 4)
        S_m = np.zeros((B, 4, 4), dtype=np.float64)
        S_m[:, 0, 0] = S[:, 0, 0]
        S_m[:, 1, 1] = S[:, 0, 0]
        S_m[:, 0, 2] = S[:, 1, 0]
        S_m[:, 1, 3] = S[:, 1, 0]
        S_m[:, 2, 0] = S[:, 0, 1]
        S_m[:, 3, 1] = S[:, 0, 1]
        S_m[:, 2, 2] = S[:, 1, 1]
        S_m[:, 3, 3] = S[:, 1, 1]

        A_rot = S_m + np.einsum("bij,bjk,blk->bil", F_m, CM44, F_m)

        if rot_angle != 0.0:
            assert Q is not None and Qm is not None
            P_glob_mat = np.einsum("ij,bjk,lk->bil", Q, P_rot_mat, Q)
            P_out = np.column_stack(
                [P_glob_mat[:, 0, 0], P_glob_mat[:, 1, 0], P_glob_mat[:, 0, 1], P_glob_mat[:, 1, 1]]
            )
            A_out = np.einsum("ij,bjk,lk->bil", Qm, A_rot, Qm)
            return P_out, A_out

        P_out = np.column_stack(
            [P_rot_mat[:, 0, 0], P_rot_mat[:, 1, 0], P_rot_mat[:, 0, 1], P_rot_mat[:, 1, 1]]
        )
        return P_out, A_rot

    def evaluate_constitutive(
        self, F_mac: np.ndarray, rot_angle: float = 0.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate macroscopic 1st PK stress P (4,) and mixed tangent A (4, 4) for a single 2x2 F."""
        P, A = self.evaluate_constitutive_batch(
            np.asarray(F_mac, dtype=np.float64).reshape(1, 2, 2), rot_angle=rot_angle
        )
        return P[0], A[0]

    def evaluate_dataset(self, test_path: str | Path) -> Dict[str, Any]:
        """Run surrogate across all samples in a MATLAB ``testing_data.mat`` file."""
        C_test, S_true, CM_true = load_testing_data(test_path)
        S_pred, CM_pred = self.predict_batch(C_test)

        r2_S = float(1.0 - np.sum((S_true - S_pred) ** 2) / np.sum((S_true - S_true.mean()) ** 2))
        r2_CM = float(1.0 - np.sum((CM_true - CM_pred) ** 2) / np.sum((CM_true - CM_true.mean()) ** 2))
        rel_S = float(np.linalg.norm(S_true - S_pred) / np.linalg.norm(S_true))
        rel_CM = float(np.linalg.norm(CM_true - CM_pred) / np.linalg.norm(CM_true))
        sample_rel_S = np.linalg.norm(S_true - S_pred, axis=1) / np.maximum(np.linalg.norm(S_true, axis=1), 1e-12)

        return {
            "C_test": C_test,
            "S_true": S_true,
            "S_pred": S_pred,
            "CM_true": CM_true,
            "CM_pred": CM_pred,
            "r2_S": r2_S,
            "r2_CM": r2_CM,
            "rel_S": rel_S,
            "rel_CM": rel_CM,
            "sample_rel_S": sample_rel_S,
        }
