"""Regular MSE and Sobolev (H1) PyTorch training & evaluation for FE2 constitutive DNN surrogates.

Ports the complete TensorFlow 1.x Sobolev training and post-processing pipeline
(``3denseconv_derivative_constraint_every1res2.py``,
``3denseconv_derivative_constraint_every1res_normal_final_rev1.py``, and
``post_process_trained_model_constraint.py``) to modern PyTorch 2.x.

Implements Paper Sections 3.3–3.5 and 4.1.3–4.5:
    - Regular training: MSE loss on Z-score normalized 2nd PK stress S_hat
    - Sobolev training + Scaling Strategy 1: full-dataset normalization of dS/dC (Eq. 43)
    - Sobolev training + Scaling Strategy 2: mini-batch normalization of dS/dC (Eq. 45)
    - Optional stress-free reference constraint at C_0 = [1, 0, 1] -> S(C_0) = 0
    - Best-model tracking, periodic checkpointing & resume, early stopping, CSV logging
    - Paper Table 3–6 relative-error threshold evaluation, MATLAB/NumPy weight export, & plots
"""

from __future__ import annotations

import copy
import csv
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy.io as sio
import torch
from torch.utils.data import DataLoader, TensorDataset

from fe2_surrogate.surrogate.architectures import ConstitutiveDNN
from fe2_surrogate.surrogate.numpy_model import MultiscaleDNNSurrogate


@dataclass
class TrainingConfig:
    """Hyperparameters matching Paper Section 4."""

    block_type: str = "block5"
    num_blocks: int = 3
    hidden_dim: int = 80
    num_filters: int = 32
    kernel_size: int = 2
    sobolev: bool = True
    scaling_strategy: int = 2          # 1: full-dataset stats (Eq. 43), 2: mini-batch stats (Eq. 45)
    lambda_p: float = 8e-4             # derivative penalty weight (Paper Section 4.5)
    lambda_zero: float = 0.0           # optional stress-free reference constraint weight at C=[1,0,1]
    lr: float = 1e-3
    betas: tuple[float, float] = (0.9, 0.999)
    batch_size: int = 1024
    epochs: int = 3000
    lr_factor: float = 0.9
    lr_patience: int = 50
    min_lr: float = 1e-8
    early_stopping_patience: Optional[int] = None
    restore_best_weights: bool = True
    checkpoint_dir: Optional[str] = None
    checkpoint_every: int = 50
    resume_from: Optional[str] = None
    dtype: str = "float64"
    seed: int = 42
    device: str = "cpu"


@dataclass
class TrainingResult:
    """Trained PyTorch model, normalization statistics, best metrics, and loss history."""

    model: ConstitutiveDNN
    norm_stat: Dict[str, np.ndarray]
    train_loss: List[float] = field(default_factory=list)
    val_loss: List[float] = field(default_factory=list)
    train_mse: List[float] = field(default_factory=list)
    val_mse: List[float] = field(default_factory=list)
    lr_history: List[float] = field(default_factory=list)
    best_epoch: int = 0
    best_val_loss: float = float("inf")
    elapsed_seconds: float = 0.0
    config: Optional[TrainingConfig] = None


def resolve_device_and_dtype(device_req: str, dtype_req: str) -> Tuple[torch.device, torch.dtype]:
    """Resolve torch device ('auto'|'cpu'|'cuda'|'mps') and floating-point precision."""
    if device_req == "auto":
        if torch.cuda.is_available():
            dev = torch.device("cuda")
        elif dtype_req == "float32" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            dev = torch.device("mps")
        else:
            dev = torch.device("cpu")
    else:
        dev = torch.device(device_req)

    if dev.type == "mps" and dtype_req == "float64":
        # Apple MPS backend only supports float32; fall back cleanly to CPU to preserve float64 parity
        dev = torch.device("cpu")

    dt = torch.float64 if dtype_req == "float64" else torch.float32
    return dev, dt


def compute_batch_jacobian_colmajor(model: torch.nn.Module, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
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
    """Train a constitutive DNN surrogate with Regular MSE or Sobolev H1 loss."""
    cfg = TrainingConfig() if config is None else config
    t0 = time.perf_counter()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    device, dtype = resolve_device_and_dtype(cfg.device, cfg.dtype)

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

    if cfg.sobolev and (CM_tr is None or CM_va is None):
        raise ValueError("Sobolev training requires CM_train and CM_val (dS/dC derivatives).")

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

    # Normalized undeformed reference state C0 = [1, 0, 1] -> S0 = [0, 0, 0]
    C0_n = torch.tensor(((np.array([1.0, 0.0, 1.0]) - C_mu) / C_std)[None, :], dtype=dtype, device=device)
    S0_n = torch.tensor(((np.zeros(3) - S_mu) / S_std)[None, :], dtype=dtype, device=device)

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

    start_epoch = 1
    best_val_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())

    if cfg.resume_from is not None:
        ckpt = torch.load(cfg.resume_from, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        best_epoch = int(ckpt.get("best_epoch", 0))
        best_state = copy.deepcopy(model.state_dict())

    ckpt_dir: Optional[Path] = None
    csv_file = None
    csv_writer = None
    if cfg.checkpoint_dir is not None:
        ckpt_dir = Path(cfg.checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        csv_file = open(ckpt_dir / "training_history.csv", "w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(["epoch", "train_loss", "val_loss", "train_mse", "val_mse", "lr"])

    def _batch_loss(batch, is_train: bool) -> Tuple[torch.Tensor, torch.Tensor]:
        bx = batch[0].to(device)
        by = batch[1].to(device)

        if not cfg.sobolev:
            pred = model(bx)
            mse = torch.mean((pred - by) ** 2)
            total = mse
        else:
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
            total = mse + reg_loss

        if cfg.lambda_zero > 0.0:
            pred0 = model(C0_n)
            total = total + cfg.lambda_zero * torch.mean((pred0 - S0_n) ** 2)

        return total, mse

    result = TrainingResult(model=model, norm_stat=norm_stat, config=cfg)
    epochs_without_improvement = 0

    try:
        for epoch in range(start_epoch, cfg.epochs + 1):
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
            cur_lr = float(optimizer.param_groups[0]["lr"])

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
            result.lr_history.append(cur_lr)

            if csv_writer is not None:
                csv_writer.writerow([epoch, f"{tr_loss_avg:.8e}", f"{va_loss_avg:.8e}", f"{tr_mse_avg:.8e}", f"{va_mse_avg:.8e}", f"{cur_lr:.6e}"])

            if va_loss_avg < best_val_loss:
                best_val_loss = va_loss_avg
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                epochs_without_improvement = 0
                if ckpt_dir is not None:
                    torch.save(
                        {
                            "epoch": epoch,
                            "best_epoch": best_epoch,
                            "best_val_loss": best_val_loss,
                            "config": asdict(cfg),
                            "norm_stat": norm_stat,
                            "model_state_dict": best_state,
                            "optimizer_state_dict": optimizer.state_dict(),
                        },
                        ckpt_dir / "best_model.pt",
                    )
            else:
                epochs_without_improvement += 1

            if ckpt_dir is not None and cfg.checkpoint_every > 0 and epoch % cfg.checkpoint_every == 0:
                torch.save(
                    {
                        "epoch": epoch,
                        "best_epoch": best_epoch,
                        "best_val_loss": best_val_loss,
                        "config": asdict(cfg),
                        "norm_stat": norm_stat,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                    },
                    ckpt_dir / f"checkpoint_epoch_{epoch:04d}.pt",
                )

            if verbose and (epoch == start_epoch or epoch == cfg.epochs or epoch % max(1, cfg.epochs // 10) == 0):
                print(
                    f"Epoch {epoch:4d}/{cfg.epochs} | lr={cur_lr:.2e} | "
                    f"train_loss={tr_loss_avg:.4e} (mse={tr_mse_avg:.4e}) | "
                    f"val_loss={va_loss_avg:.4e} (mse={va_mse_avg:.4e})"
                )

            if cfg.early_stopping_patience is not None and epochs_without_improvement >= cfg.early_stopping_patience:
                if verbose:
                    print(f"Early stopping triggered at epoch {epoch} (best epoch {best_epoch}, val_loss={best_val_loss:.4e}).")
                break
    finally:
        if csv_file is not None:
            csv_file.close()

    if cfg.restore_best_weights:
        model.load_state_dict(best_state)

    result.best_epoch = best_epoch
    result.best_val_loss = best_val_loss
    result.elapsed_seconds = time.perf_counter() - t0
    return result


def evaluate_trained_model(
    model: ConstitutiveDNN,
    norm_stat: Dict[str, np.ndarray],
    C_test: np.ndarray,
    S_test: np.ndarray,
    CM_test: Optional[np.ndarray] = None,
    batch_size: int = 4096,
) -> Dict[str, Any]:
    """Evaluate trained PyTorch constitutive surrogate with Paper Tables 3–6 metrics."""
    model.eval()
    param = next(model.parameters())
    device, dtype = param.device, param.dtype

    C_mu = np.asarray(norm_stat["Cmac_mu"], dtype=np.float64)
    C_std = np.asarray(norm_stat["Cmac_std"], dtype=np.float64)
    S_mu = np.asarray(norm_stat["Smac_mu"], dtype=np.float64)
    S_std = np.asarray(norm_stat["Smac_std"], dtype=np.float64)
    scale_vec = np.outer(S_std, 1.0 / C_std).reshape(-1, order="F")

    C_arr = np.asarray(C_test, dtype=np.float64)
    S_arr = np.asarray(S_test, dtype=np.float64)
    C_norm = (C_arr - C_mu) / C_std

    S_preds: List[np.ndarray] = []
    CM_preds: List[np.ndarray] = []
    n = len(C_arr)
    for start in range(0, n, batch_size):
        bx = torch.tensor(C_norm[start : start + batch_size], dtype=dtype, device=device)
        if CM_test is not None:
            with torch.enable_grad():
                by_n, bJ_n = compute_batch_jacobian_colmajor(model, bx)
            S_preds.append(by_n.detach().cpu().numpy() * S_std + S_mu)
            CM_preds.append(bJ_n.detach().cpu().numpy() * scale_vec[None, :])
        else:
            with torch.no_grad():
                by_n = model(bx)
            S_preds.append(by_n.detach().cpu().numpy() * S_std + S_mu)

    S_pred = np.vstack(S_preds)
    # Paper Eq. (39): sample-wise relative L2 error (%) evaluated over nonzero stress states
    norms_S = np.linalg.norm(S_arr, axis=1)
    nonzero_mask = norms_S > 1e-6
    if np.any(nonzero_mask):
        sample_rel_err_pct = 100.0 * np.linalg.norm(S_pred[nonzero_mask] - S_arr[nonzero_mask], axis=1) / norms_S[nonzero_mask]
    else:
        sample_rel_err_pct = np.zeros(n, dtype=np.float64)

    ss_res_S = float(np.sum((S_pred - S_arr) ** 2))
    ss_tot_S = float(np.sum((S_arr - S_arr.mean(axis=0)) ** 2))
    r2_S = 1.0 - ss_res_S / max(ss_tot_S, 1e-30)
    rel_l2_S = float(np.linalg.norm(S_pred - S_arr) / max(np.linalg.norm(S_arr), 1e-30))

    metrics: Dict[str, Any] = {
        "n_samples": n,
        "n_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "mse_S": float(np.mean((S_pred - S_arr) ** 2)),
        "r2_S": r2_S,
        "rel_l2_S_pct": 100.0 * rel_l2_S,
        "pct_below_5": float(100.0 * np.mean(sample_rel_err_pct < 5.0)),
        "pct_below_2": float(100.0 * np.mean(sample_rel_err_pct < 2.0)),
        "pct_below_1": float(100.0 * np.mean(sample_rel_err_pct < 1.0)),
        "pct_below_05": float(100.0 * np.mean(sample_rel_err_pct < 0.5)),
        "p25_err_pct": float(np.percentile(sample_rel_err_pct, 25)),
        "median_err_pct": float(np.median(sample_rel_err_pct)),
        "p75_err_pct": float(np.percentile(sample_rel_err_pct, 75)),
        "max_err_pct": float(np.max(sample_rel_err_pct)),
        "S_pred": S_pred,
        "sample_rel_err_pct": sample_rel_err_pct,
    }

    if CM_test is not None:
        CM_arr = np.asarray(CM_test, dtype=np.float64)
        CM_pred = np.vstack(CM_preds)
        ss_res_C = float(np.sum((CM_pred - CM_arr) ** 2))
        ss_tot_C = float(np.sum((CM_arr - CM_arr.mean(axis=0)) ** 2))
        metrics["r2_CM"] = 1.0 - ss_res_C / max(ss_tot_C, 1e-30)
        metrics["rel_l2_CM_pct"] = float(100.0 * np.linalg.norm(CM_pred - CM_arr) / max(np.linalg.norm(CM_arr), 1e-30))
        metrics["CM_pred"] = CM_pred

    return metrics


def export_training_artifacts(
    result: TrainingResult,
    output_dir: str | Path,
    C_test: Optional[np.ndarray] = None,
    S_test: Optional[np.ndarray] = None,
    CM_test: Optional[np.ndarray] = None,
    save_plots: bool = True,
) -> Dict[str, Any]:
    """Export PyTorch checkpoint, CSV/NPZ history, MATLAB/NumPy weights, evaluation metrics & plots."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Save PyTorch checkpoint
    torch.save(
        {
            "best_epoch": result.best_epoch,
            "best_val_loss": result.best_val_loss,
            "config": asdict(result.config) if result.config is not None else {},
            "norm_stat": result.norm_stat,
            "model_state_dict": result.model.state_dict(),
        },
        out / "best_model.pt",
    )

    # 2. Save loss history (.npz & .csv)
    np.savez(
        out / "training_history.npz",
        train_loss=np.array(result.train_loss),
        val_loss=np.array(result.val_loss),
        train_mse=np.array(result.train_mse),
        val_mse=np.array(result.val_mse),
        lr=np.array(result.lr_history),
    )
    with open(out / "training_history.csv", "w", newline="", encoding="utf-8") as cf:
        w = csv.writer(cf)
        w.writerow(["epoch", "train_loss", "val_loss", "train_mse", "val_mse", "lr"])
        for i in range(len(result.train_loss)):
            lr_v = result.lr_history[i] if i < len(result.lr_history) else 0.0
            w.writerow([i + 1, f"{result.train_loss[i]:.8e}", f"{result.val_loss[i]:.8e}", f"{result.train_mse[i]:.8e}", f"{result.val_mse[i]:.8e}", f"{lr_v:.6e}"])

    # 3. Export MATLAB / NumPy weights for Block 4 & Block 5
    summary: Dict[str, Any] = {"output_dir": str(out), "numpy_exported": False}
    if result.model.block_type in ("block4", "block5") and result.model.num_blocks == 3:
        weights_dict = result.model.export_numpy_weights()
        sio.savemat(str(out / "weights.mat"), {"model_weights": weights_dict})
        sio.savemat(str(out / "norm_stat.mat"), {"norm_stat": result.norm_stat})
        summary["numpy_exported"] = True
        if C_test is not None and len(C_test) > 0:
            surr = MultiscaleDNNSurrogate(
                weights_dict=weights_dict,
                norm_dict=result.norm_stat,
                block_type=result.model.block_type,
            )
            S_np, CM_np = surr.predict_batch(C_test[: min(16, len(C_test))])
            # Verify analytical tangent against central finite difference at first test point
            c0 = np.asarray(C_test[0], dtype=np.float64)
            _, cm0 = surr.predict(c0)
            eps_fd = 1e-6
            cm_fd = np.zeros((3, 3), dtype=np.float64)
            for j in range(3):
                cp, cm = c0.copy(), c0.copy()
                cp[j] += eps_fd
                cm[j] -= eps_fd
                sp, _ = surr.predict(cp)
                sm, _ = surr.predict(cm)
                cm_fd[:, j] = (sp - sm) / (2.0 * eps_fd)
            fd_err = float(np.linalg.norm(cm0 - cm_fd.reshape(-1, order="F")) / max(np.linalg.norm(cm_fd), 1e-12))
            summary["fd_tangent_rel_err"] = fd_err
            summary["numpy_sample_S"] = S_np
            summary["numpy_sample_CM"] = CM_np

    # 4. Evaluate on test split & archive predictions_and_history.mat (matching original TF script output)
    eval_metrics: Optional[Dict[str, Any]] = None
    if C_test is not None and S_test is not None and len(C_test) > 0:
        eval_metrics = evaluate_trained_model(result.model, result.norm_stat, C_test, S_test, CM_test)
        mat_payload: Dict[str, Any] = {
            "predict_data": eval_metrics["S_pred"],
            "actual_data": np.asarray(S_test, dtype=np.float64),
            "hist_train_data": np.asarray(result.train_loss, dtype=np.float64),
            "hist_val_data": np.asarray(result.val_loss, dtype=np.float64),
        }
        if "CM_pred" in eval_metrics and CM_test is not None:
            mat_payload["CM_predict"] = eval_metrics["CM_pred"]
            mat_payload["CM_actual"] = np.asarray(CM_test, dtype=np.float64)
        sio.savemat(str(out / "predictions_and_history.mat"), mat_payload)
        summary["metrics"] = eval_metrics

    # 5. Optional diagnostic plots
    if save_plots and len(result.train_loss) > 0:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        epochs = np.arange(1, len(result.train_loss) + 1)
        fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=150)
        ax.semilogy(epochs, result.train_loss, lw=1.8, color="#2563EB", label="Train Total Loss")
        ax.semilogy(epochs, result.val_loss, lw=1.8, color="#DC2626", ls="--", label="Val Total Loss")
        ax.semilogy(epochs, result.train_mse, lw=1.3, color="#059669", alpha=0.8, label="Train Stress MSE")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss (log scale)")
        ax.set_title(f"Training Convergence ({result.model.block_type}, best epoch={result.best_epoch})")
        ax.grid(True, which="both", ls=":", alpha=0.5)
        ax.legend(fontsize=8.5)
        fig.tight_layout()
        fig.savefig(out / "training_curves.png", dpi=150)
        plt.close(fig)

        if eval_metrics is not None:
            ncols = 2 if "CM_pred" in eval_metrics else 1
            fig, axes = plt.subplots(1, ncols, figsize=(5.5 * ncols, 4.6), dpi=150)
            if ncols == 1:
                axes = [axes]
            S_pred = eval_metrics["S_pred"]
            lo, hi = float(np.min(S_test)), float(np.max(S_test))
            axes[0].plot([lo, hi], [lo, hi], "k--", lw=1.1, alpha=0.6)
            axes[0].scatter(np.asarray(S_test).ravel(), S_pred.ravel(), s=10, alpha=0.6, color="#1D4ED8")
            axes[0].set_title(f"Stress S (R²={eval_metrics['r2_S']:.6f}, Rel L2={eval_metrics['rel_l2_S_pct']:.3f}%)")
            axes[0].set_xlabel("True S")
            axes[0].set_ylabel("Predicted S")
            axes[0].grid(True, ls=":", alpha=0.5)
            if ncols == 2 and CM_test is not None:
                CM_pred = eval_metrics["CM_pred"]
                lo_c, hi_c = float(np.min(CM_test)), float(np.max(CM_test))
                axes[1].plot([lo_c, hi_c], [lo_c, hi_c], "k--", lw=1.1, alpha=0.6)
                axes[1].scatter(np.asarray(CM_test).ravel(), CM_pred.ravel(), s=8, alpha=0.45, color="#7C3AED")
                axes[1].set_title(f"Tangent dS/dC (R²={eval_metrics['r2_CM']:.6f}, Rel L2={eval_metrics['rel_l2_CM_pct']:.2f}%)")
                axes[1].set_xlabel("True dS/dC")
                axes[1].set_ylabel("Predicted dS/dC")
                axes[1].grid(True, ls=":", alpha=0.5)
            fig.tight_layout()
            fig.savefig(out / "evaluation_parity.png", dpi=150)
            plt.close(fig)

    return summary
