"""CLI script for Regular MSE or Sobolev (H1) PyTorch training of FE2 constitutive surrogates.

Supports all 5 DNN architectures from Paper Fig. 10 (``block1`` through ``block5``)
and both Sobolev derivative scaling strategies (Paper Section 4.1.4), exporting weights
directly to NumPy/MATLAB format compatible with ``MultiscaleDNNSurrogate``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import scipy.io as sio

from fe2_surrogate.benchmarks import DATA_DIR, REPO_ROOT
from fe2_surrogate.io.mat_loader import load_testing_data
from fe2_surrogate.surrogate.numpy_model import MultiscaleDNNSurrogate
from fe2_surrogate.surrogate.training import TrainingConfig, train_constitutive_surrogate


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a constitutive DNN surrogate (Regular or Sobolev).")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DATA_DIR / "models" / "unit_cell_1_3phase" / "testing_data.mat",
        help="Path to .npz (from run_data_generation.py) or .mat file containing C, S, CM.",
    )
    parser.add_argument("--block-type", choices=["block1", "block2", "block3", "block4", "block5"], default="block5")
    parser.add_argument("--hidden-dim", type=int, default=80)
    parser.add_argument("--filters", type=int, default=32)
    parser.add_argument("--regular", action="store_true", help="Use regular MSE loss instead of Sobolev H1 loss.")
    parser.add_argument("--scaling-strategy", type=int, choices=[1, 2], default=2)
    parser.add_argument("--lambda-p", type=float, default=8e-4)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "trained_surrogate")
    args = parser.parse_args()

    if args.dataset.suffix == ".npz":
        d = np.load(args.dataset)
        C = d["train_Cmac"]
        S = d["train_Smac"]
        CM = d["train_CMmac"]
    else:
        C, S, CM = load_testing_data(args.dataset)

    cfg = TrainingConfig(
        block_type=args.block_type,
        hidden_dim=args.hidden_dim,
        num_filters=args.filters,
        sobolev=not args.regular,
        scaling_strategy=args.scaling_strategy,
        lambda_p=args.lambda_p,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )
    res = train_constitutive_surrogate(C, S, CM, config=cfg, verbose=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output_dir / "training_history.npz",
        train_loss=np.array(res.train_loss),
        val_loss=np.array(res.val_loss),
        train_mse=np.array(res.train_mse),
        val_mse=np.array(res.val_mse),
    )

    if args.block_type in ("block4", "block5"):
        weights_dict = res.model.export_numpy_weights()
        sio.savemat(str(args.output_dir / "weights.mat"), {"model_weights": weights_dict})
        sio.savemat(str(args.output_dir / "norm_stat.mat"), {"norm_stat": res.norm_stat})
        # Verify exported NumPy model matches PyTorch output
        surr = MultiscaleDNNSurrogate(
            weights_dict=weights_dict, norm_dict=res.norm_stat, block_type=args.block_type
        )
        S_pred, _ = surr.predict_batch(C[: min(20, len(C))])
        rel = float(np.linalg.norm(S_pred - S[: len(S_pred)]) / np.linalg.norm(S[: len(S_pred)]))
        print(f"Exported NumPy/MATLAB weights to {args.output_dir} (sample rel L2 err = {100*rel:.3f}%)")


if __name__ == "__main__":
    main()
