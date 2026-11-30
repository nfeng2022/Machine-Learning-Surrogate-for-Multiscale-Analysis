"""Pure-NumPy mirror of the trained ResNet-1D-CNN multiscale constitutive surrogate.

Faithfully reproduces ``trained_model/model_reconstruct.m``, ``conv_1d.m``, and
``fc_layer.m`` directly from the archived MATLAB ``.mat`` weights and
normalization statistics — enabling zero-MATLAB evaluation, verification, and
integration into Python finite-element solvers.

Reference:
    N. Feng, G. Zhang, and K. Khandelwal,
    "Finite strain FE2 analysis with data-driven homogenization using deep
     neural networks", Computers & Structures, 263 (2022) 106742.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import scipy.io as sio

REPO_ROOT = Path(__file__).resolve().parents[1]


def fc_layer(x: np.ndarray, w: np.ndarray, b: np.ndarray, activation_flag: int) -> np.ndarray:
    """Fully-connected layer with optional ReLU activation.

    Matches ``trained_model/fc_layer.m``:
        x: (n_in,)
        w: (n_in, n_out)
        b: (n_out,)
    """
    y = w.T @ x + b
    if activation_flag == 1:
        y = np.maximum(y, 0.0)
    return y


def conv_1d(x: np.ndarray, w: np.ndarray, b: np.ndarray, activation_flag: int) -> Tuple[np.ndarray, np.ndarray]:
    """1D convolution layer (same padding, stride=1) with exact analytical Jacobian.

    Matches ``trained_model/conv_1d.m``:
        x: (n, nci) or (n,)
        w: (fs, nci, nco) or squeezed when nci==1 or nco==1
        b: (nco,) or scalar
    Returns:
        y: (n, nco)
        dy_dx: (n * nco, n * nci)
    """
    x2 = x[:, None] if x.ndim == 1 else x
    n, nci = x2.shape

    # Restore 3D kernel shape (fs, nci, nco) after scipy simplify_cells squeezing
    w_arr = np.asarray(w, dtype=np.float64)
    if w_arr.ndim == 2:
        if nci == 1:
            w3 = w_arr[:, None, :]
        else:
            w3 = w_arr[:, :, None]
    elif w_arr.ndim == 1:
        w3 = w_arr[:, None, None]
    else:
        w3 = w_arr

    fs, nci_w, nco = w3.shape
    assert nci_w == nci, f"Channel mismatch: x has {nci}, w expects {nci_w}"
    b_arr = np.broadcast_to(np.asarray(b, dtype=np.float64), (nco,))

    npad = fs - 1
    npad2 = npad // 2 if (npad % 2 == 0) else (npad - 1) // 2

    xp = np.zeros((n + npad, nci), dtype=np.float64)
    xp[npad2 : npad2 + n, :] = x2

    y = np.zeros((n, nco), dtype=np.float64)
    dy_dxp = np.zeros((n * nco, (n + npad) * nci), dtype=np.float64)

    # Local Jacobian block (nco, fs * nci) matching reshape(permute(w,[2 1 3]), fs*nci, nco)'
    # MATLAB permute(w, [2, 1, 3]) has shape (nci, fs, nco); Fortran-order reshape puts nci fastest!
    w_perm = np.transpose(w3, (1, 0, 2)).reshape(fs * nci, nco, order="F").T

    for k in range(n):
        patch = xp[k : k + fs, :]  # (fs, nci)
        y[k, :] = np.tensordot(patch, w3, axes=([0, 1], [0, 1])) + b_arr
        dy_dxp[nco * k : nco * (k + 1), nci * k : nci * k + fs * nci] = w_perm

    # Slice out padding columns corresponding to dxp_dx
    dy_dx = dy_dxp[:, npad2 * nci : (npad2 + n) * nci]

    if activation_flag == 1:
        mask = y <= 0.0
        y[mask] = 0.0
        # Row-wise flattening matches MATLAB idx = (y <= 0)'; dy_dx(idx(:), :) = 0
        dy_dx[mask.reshape(-1), :] = 0.0

    return y, dy_dx


class MultiscaleDNNSurrogate:
    """Trained 3-block ResNet-1D-CNN constitutive model for finite-strain FE2."""

    def __init__(
        self,
        weights_path: str | Path = REPO_ROOT / "trained_model" / "final_constrained_model_weights.mat",
        norm_path: str | Path = REPO_ROOT / "trained_model" / "normalization_statistics.mat",
    ) -> None:
        mw = sio.loadmat(str(weights_path), simplify_cells=True)["model_weights"]
        ns = sio.loadmat(str(norm_path), simplify_cells=True)["norm_stat"]
        self.w = mw
        self.C_mu = np.asarray(ns["Cmac_mu"], dtype=np.float64).reshape(3)
        self.C_std = np.asarray(ns["Cmac_std"], dtype=np.float64).reshape(3)
        self.S_mu = np.asarray(ns["Smac_mu"], dtype=np.float64).reshape(3)
        self.S_std = np.asarray(ns["Smac_std"], dtype=np.float64).reshape(3)

    def predict(self, C_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Predict macroscopic 2nd Piola-Kirchhoff stress S and tangent CM = dS/dC.

        Args:
            C_vec: 3-component Right Cauchy-Green deformation vector [C11, C21, C22].

        Returns:
            S:  (3,) macroscopic 2nd PK stress [S11, S21, S22].
            CM: (9,) flattened 3x3 Jacobian dS/dC in column-major order matching MATLAB
                [CM1111, CM2111, CM2211, CM1112, CM2112, CM2212, CM1122, CM2122, CM2222].
        """
        x = np.asarray(C_vec, dtype=np.float64).reshape(3)
        x0 = (x - self.C_mu) / self.C_std

        # --- Block 0 ---
        b0 = self.w["block0"]
        y1 = fc_layer(x0, b0["dense_trainable0"], b0["dense_trainable1"], 1)
        dy1_dx0 = np.zeros((y1.size, x0.size), dtype=np.float64)
        nz = y1 != 0.0
        dy1_dx0[nz, :] = b0["dense_trainable0"][:, nz].T
        y11, dy11_dy1 = conv_1d(y1, b0["conv1d_trainable0"], b0["conv1d_trainable1"], 1)
        y12, dy12_dy11 = conv_1d(y11, b0["conv1d_1_trainable0"], b0["conv1d_1_trainable1"], 0)
        y13 = y12.reshape(-1) + y1
        dy13_dx0 = dy12_dy11 @ dy11_dy1 @ dy1_dx0 + dy1_dx0

        # --- Block 1 ---
        b1 = self.w["block1"]
        y2 = fc_layer(y13, b1["dense_1_trainable0"], b1["dense_1_trainable1"], 1)
        dy2_dy13 = np.zeros((y2.size, y13.size), dtype=np.float64)
        nz = y2 != 0.0
        dy2_dy13[nz, :] = b1["dense_1_trainable0"][:, nz].T
        y21, dy21_dy2 = conv_1d(y2, b1["conv1d_2_trainable0"], b1["conv1d_2_trainable1"], 1)
        y22, dy22_dy21 = conv_1d(y21, b1["conv1d_3_trainable0"], b1["conv1d_3_trainable1"], 0)
        y23 = y22.reshape(-1) + y2
        dy23_dy13 = dy22_dy21 @ dy21_dy2 @ dy2_dy13 + dy2_dy13

        # --- Block 2 ---
        b2 = self.w["block2"]
        y3 = fc_layer(y23, b2["dense_2_trainable0"], b2["dense_2_trainable1"], 1)
        dy3_dy23 = np.zeros((y3.size, y23.size), dtype=np.float64)
        nz = y3 != 0.0
        dy3_dy23[nz, :] = b2["dense_2_trainable0"][:, nz].T
        y31, dy31_dy3 = conv_1d(y3, b2["conv1d_4_trainable0"], b2["conv1d_4_trainable1"], 1)
        y32, dy32_dy31 = conv_1d(y31, b2["conv1d_5_trainable0"], b2["conv1d_5_trainable1"], 0)
        y33 = y32.reshape(-1) + y3
        dy33_dy23 = dy32_dy31 @ dy31_dy3 @ dy3_dy23 + dy3_dy23

        # --- Output layer & exact analytical backpropagation ---
        S0 = fc_layer(y33, self.w["last_layer_w"], self.w["last_layer_b"], 0)
        dS0_dy33 = self.w["last_layer_w"].T
        CM0 = (dS0_dy33 @ dy33_dy23) @ (dy23_dy13 @ dy13_dx0)

        # Un-normalize physical stress S and material tangent CM = dS/dC
        S = S0 * self.S_std + self.S_mu
        scale = np.outer(self.S_std, 1.0 / self.C_std)
        CM_mat = CM0 * scale
        CM = CM_mat.reshape(-1, order="F")
        return S, CM

    def evaluate_dataset(
        self, test_path: str | Path = REPO_ROOT / "testing_data" / "testing_data.mat"
    ) -> Dict[str, np.ndarray | float]:
        """Run surrogate across all samples in ``testing_data.mat`` and return metrics."""
        td = sio.loadmat(str(test_path))
        C_test = np.asarray(td["Cmac_test"], dtype=np.float64)
        S_true = np.asarray(td["Smac_test"], dtype=np.float64)
        CM_true = np.asarray(td["CMmac_test"], dtype=np.float64)

        S_pred = np.zeros_like(S_true)
        CM_pred = np.zeros_like(CM_true)
        for i in range(len(C_test)):
            S_pred[i], CM_pred[i] = self.predict(C_test[i])

        r2_S = float(1.0 - np.sum((S_true - S_pred) ** 2) / np.sum((S_true - S_true.mean()) ** 2))
        r2_CM = float(1.0 - np.sum((CM_true - CM_pred) ** 2) / np.sum((CM_true - CM_true.mean()) ** 2))
        rel_S = float(np.linalg.norm(S_true - S_pred) / np.linalg.norm(S_true))
        rel_CM = float(np.linalg.norm(CM_true - CM_pred) / np.linalg.norm(CM_true))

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
        }


if __name__ == "__main__":
    model = MultiscaleDNNSurrogate()
    res = model.evaluate_dataset()
    print(f"Evaluated {len(res['C_test'])} finite-strain test states (Python NumPy mirror):")
    print(f"  Macroscopic Stress S      : R^2 = {res['r2_S']:.6f} | Rel. L2 Error = {100.0 * res['rel_S']:.4f}%")
    print(f"  Material Tangent CM=dS/dC : R^2 = {res['r2_CM']:.6f} | Rel. L2 Error = {100.0 * res['rel_CM']:.4f}%")
