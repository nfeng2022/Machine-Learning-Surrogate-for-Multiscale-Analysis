"""Regular MSE and Sobolev (H1) training for FE2 constitutive DNN surrogates.

Ports the TensorFlow 1.x Sobolev training scripts
(``3denseconv_derivative_constraint_every1res2.py`` and
``3denseconv_derivative_constraint_every1res_normal_scale5.py``) to modern PyTorch 2.x.

Implements Paper Section 3.3–3.5 and Section 4.1.3–4.1.4:
    - Regular training: MSE loss on normalized stress S_hat
    - Sobolev training + Scaling Strategy 1: full-dataset normalization of Jacobian dS/dC (Eq. 43)
    - Sobolev training + Scaling Strategy 2: mini-batch normalization of Jacobian dS/dC (Eq. 45)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from fe2_surrogate.surrogate.architectures import ConstitutiveDNN


@dataclass
class TrainingConfig:
    """Hyperparameters matching Paper Section 4."""

    block_type: str = "block5"
    num_blocks: int = 3
    hidden_dim: int = 80
    num_filters: int = 32
    kernel_size: int = 2
    sobolev: bool = True
    scaling_strategy: int = 2  # 1: full-dataset stats (Eq. 43), 2: mini-batch stats (Eq. 45)
    lambda_p: float = 8e-4
    lr: float = 1e-3
    betas: tuple[float, float] = (0.9, 0.999)
    batch_size: int = 1024
    epochs: int = 200
    lr_factor: float = 0.9
    lr_patience: int = 50
    min_lr: float = 1e-8
    dtype: str = "float64"
    seed: int = 42
    device: str = "cpu"


@dataclass
class TrainingResult:
    """Trained PyTorch model, normalization statistics, and loss history."""

    model: ConstitutiveDNN
    norm_stat: Dict[str, np.ndarray]
    train_loss: List[float] = field(default_factory=list)
    val_loss: List[float] = field(default_factory=list)
    train_mse: List[float] = field(default_factory=list)
    val_mse: List[float] = field(default_factory=list)


def compute_batch_jacobian_colmajor(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Compute exact batched Jacobian dy/dx flattened in column-major order (B, 9).

    Matches the exact ordering of MATLAB ``CM``:
        [dS1/dC1, dS2/dC1, dS3/dC1, dS1/dC2, dS2/dC2, dS3/dC2, dS1/dC3, dS2/dC3, dS3/dC3]
    """
    x_req = x.detach().requires_grad_(True)
    y = model(x_req)
    grads = []
    for out_i in range(y.shape[1]):
        g_i = torch.autograd.grad(
            outputs=y[:, out_i].sum(),
            inputs=x_req,
            create_graph=True,
            retain_graph=True,
        )[0]  # (B, 3): [dy_i/dx_0, dy_i/dx_1, dy_i/dx_2]
        grads.append(g_i)
    # Stack -> (B, 3_out, 3_in), transpose -> (B, 3_in, 3_out), flatten -> column-major (B, 9)
    J = torch.stack(grads, dim=1).transpose(1, 2).reshape(x.shape[0], -1)
    return y, J


def train_constitutive_surrogate(
    C_train: np.ndarray,
    S_train: np.ndarray,
    CM_train: Optional[np.ndarray] = None,
    C_val: Optional[np.ndarray] = None,
    S_val: Optional[np.ndarray] = None,
    CM_val: Optional[np.ndarray] = None,
    config: Optional[TrainingConfig] = None,
    verbose: bool = False,
) -> TrainingResult:
    """Train a constitutive DNN surrogate with Regular or Sobolev loss."""
    cfg = TrainingConfig() if config is None else config
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    dtype = torch.float64 if cfg.dtype == "float64" else torch.float32
    device = torch.device(cfg.device)

    C_tr = np.asarray(C_train, dtype=np.float64)
    S_tr = np.asarray(S_train, dtype=np.float64)

    # Automatic 9:1 train/val split if validation data is not explicitly provided (Paper Section 4.1.1)
    if C_val is None or S_val is None:
        n = len(C_tr)
        perm = np.random.default_rng(cfg.seed).permutation(n)
        n_val = max(1, int(0.1 * n))
        val_idx, tr_idx = perm[:n_val], perm[n_val:]
        C_va, S_va = C_tr[val_idx], S_tr[val_idx]
        C_tr, S_tr = C_tr[tr_idx], S_tr[tr_idx]
        if CM_train is not None:
            CM_arr = np.asarray(CM_train, dtype=np.float64)
            CM_va, CM_tr = CM_arr[val_idx], CM_arr[tr_idx]
        else:
            CM_tr = CM_va = None
    else:
        C_va = np.asarray(C_val, dtype=np.float64)
        S_va = np.asarray(S_val, dtype=np.float64)
        CM_tr = None if CM_train is None else np.asarray(CM_train, dtype=np.float64)
        CM_va = None if CM_val is None else np.asarray(CM_val, dtype=np.float64)

    if cfg.sobolev and CM_tr is None:
        raise ValueError("Sobolev training requires CM_train (dS/dC derivatives).")

    # Z-score statistics on training split (Paper Eqs. 41-42)
    C_mu = C_tr.mean(axis=0)
    C_std = np.maximum(C_tr.std(axis=0), 1e-12)
    S_mu = S_tr.mean(axis=0)
    S_std = np.maximum(S_tr.std(axis=0), 1e-12)

    norm_stat = {
        "Cmac_mu": C_mu.astype(np.float64),
        "Cmac_std": C_std.astype(np.float64),
        "Smac_mu": S_mu.astype(np.float64),
        "Smac_std": S_std.astype(np.float64),
    }

    C_tr_n = (C_tr - C_mu) / C_std
    S_tr_n = (S_tr - S_mu) / S_std
    C_va_n = (C_va - C_mu) / C_std
    S_va_n = (S_va - S_mu) / S_std

    # Chain-rule recovery factor matching scale_vec in TF scripts: outer(S_std, 1/C_std) column-major
    scale_vec = np.outer(S_std, 1.0 / C_std).reshape(-1, order="F")
    scale_t = torch.tensor(scale_vec, dtype=dtype, device=device)

    if cfg.sobolev:
        CM_mu = CM_tr.mean(axis=0)
        CM_std = np.maximum(CM_tr.std(axis=0), 1e-12)
        CM_mu_t = torch.tensor(CM_mu, dtype=dtype, device=device)
        CM_std_t = torch.tensor(CM_std, dtype=dtype, device=device)
        ds_tr = TensorDataset(
            torch.tensor(C_tr_n, dtype=dtype),
            torch.tensor(S_tr_n, dtype=dtype),
            torch.tensor(CM_tr, dtype=dtype),
        )
        ds_va = TensorDataset(
            torch.tensor(C_va_n, dtype=dtype),
            torch.tensor(S_va_n, dtype=dtype),
            torch.tensor(CM_va, dtype=dtype),
        )
    else:
        CM_mu_t = CM_std_t = None
        ds_tr = TensorDataset(
            torch.tensor(C_tr_n, dtype=dtype),
            torch.tensor(S_tr_n, dtype=dtype),
        )
        ds_va = TensorDataset(
            torch.tensor(C_va_n, dtype=dtype),
            torch.tensor(S_va_n, dtype=dtype),
        )

    loader_tr = DataLoader(ds_tr, batch_size=min(cfg.batch_size, len(ds_tr)), shuffle=True)
    loader_va = DataLoader(ds_va, batch_size=min(cfg.batch_size, len(ds_va)), shuffle=False)

    model = ConstitutiveDNN(
        block_type=cfg.block_type,
        num_blocks=cfg.num_blocks,
        hidden_dim=cfg.hidden_dim,
        num_filters=cfg.num_filters,
        kernel_size=cfg.kernel_size,
    ).to(device=device, dtype=dtype)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, betas=cfg.betas, eps=1e-8)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=cfg.lr_factor, patience=cfg.lr_patience, min_lr=cfg.min_lr
    )

    def _batch_loss(batch, is_train: bool):
        bx = batch[0].to(device)
        by = batch[1].to(device)
        if not cfg.sobolev:
            pred = model(bx)
            mse = torch.mean((pred - by) ** 2)
            return mse, mse

        bCM = batch[2].to(device)
        if is_train:
            pred, J_norm = compute_batch_jacobian_colmajor(model, bx)
        else:
            with torch.enable_grad():
                pred, J_norm = compute_batch_jacobian_colmajor(model, bx)

        mse = torch.mean((pred - by) ** 2)
        J_phys = J_norm * scale_t

        if cfg.scaling_strategy == 1:
            # Strategy 1 (Paper Eq. 43): full-dataset derivative normalization
            J_pred_s = (J_phys - CM_mu_t) / CM_std_t
            J_true_s = (bCM - CM_mu_t) / CM_std_t
            reg_loss = cfg.lambda_p * torch.mean((J_pred_s - J_true_s) ** 2)
        elif cfg.scaling_strategy == 2:
            # Strategy 2 (Paper Eq. 45): mini-batch derivative normalization
            b_mu = torch.mean(bCM, dim=0, keepdim=True)
            b_std = torch.sqrt(torch.var(bCM, dim=0, unbiased=False, keepdim=True) + 1e-20)
            J_pred_s = (J_phys - b_mu) / b_std
            J_true_s = (bCM - b_mu) / b_std
            reg_loss = cfg.lambda_p * torch.mean((J_pred_s - J_true_s) ** 2)
        else:
            raise ValueError(f"Unsupported scaling_strategy={cfg.scaling_strategy} (expected 1 or 2)")

        return mse + reg_loss, mse

    result = TrainingResult(model=model, norm_stat=norm_stat)
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_mse_sum = 0.0
        n_tr_batches = 0
        for batch in loader_tr:
            optimizer.zero_grad()
            loss, mse = _batch_loss(batch, is_train=True)
            loss.backward()
            optimizer.step()
            tr_loss_sum += float(loss.detach().cpu())
            tr_mse_sum += float(mse.detach().cpu())
            n_tr_batches += 1

        tr_loss_avg = tr_loss_sum / max(n_tr_batches, 1)
        tr_mse_avg = tr_mse_sum / max(n_tr_batches, 1)
        scheduler.step(tr_loss_avg)

        model.eval()
        va_loss_sum = 0.0
        va_mse_sum = 0.0
        n_va_batches = 0
        with torch.no_grad():
            for batch in loader_va:
                loss, mse = _batch_loss(batch, is_train=False)
                va_loss_sum += float(loss.detach().cpu())
                va_mse_sum += float(mse.detach().cpu())
                n_va_batches += 1

        va_loss_avg = va_loss_sum / max(n_va_batches, 1)
        va_mse_avg = va_mse_sum / max(n_va_batches, 1)

        result.train_loss.append(tr_loss_avg)
        result.val_loss.append(va_loss_avg)
        result.train_mse.append(tr_mse_avg)
        result.val_mse.append(va_mse_avg)

        if verbose and (epoch == 1 or epoch % max(1, cfg.epochs // 10) == 0):
            print(
                f"Epoch {epoch:4d}/{cfg.epochs} | train_loss={tr_loss_avg:.4e} "
                f"(mse={tr_mse_avg:.4e}) | val_loss={va_loss_avg:.4e} (mse={va_mse_avg:.4e})"
            )

    return result
