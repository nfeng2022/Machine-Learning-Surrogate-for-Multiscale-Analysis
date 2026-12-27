"""Production PyTorch training & evaluation CLI for FE2 constitutive DNN surrogates.

Modernizes the TensorFlow 1.x Sobolev training and post-processing pipeline from
Feng, Zhang & Khandelwal (Computers & Structures 263, 2022, 106742):
    - Supports all 5 DNN block architectures from Paper Fig. 10 (``block1``–``block5``)
    - Supports Regular MSE and Sobolev H1 training with Scaling Strategy 1 (Eq. 43)
      and Scaling Strategy 2 (Eq. 45), plus optional stress-free reference constraint
    - Loads MATLAB v7.3 HDF5 training archives (e.g. ``rve_3phase_CSCM.mat``),
      MATLAB v5 ``.mat`` files, or NumPy ``.npz`` datasets from ``run_data_generation.py``
    - Provides a ``--quick-demo`` mode for immediate end-to-end training verification
    - Exports PyTorch checkpoints (``best_model.pt``), CSV/NPZ history, MATLAB/NumPy
      weights (``weights.mat``, ``norm_stat.mat``) compatible with ``MultiscaleDNNSurrogate``
      and ``trained_model/model_reconstruct.m``, Paper Table 3–6 error statistics, and plots.

Examples
--------
Full paper-scale Sobolev training on a MATLAB v7.3 HDF5 dataset:
    python scripts/train_surrogate.py \\
        --dataset /path/to/rve_3phase_CSCM.mat \\
        --block-type block5 --scaling-strategy 2 --lambda-p 8e-4 \\
        --epochs 3000 --batch-size 1024 --output-dir results/uc1_block5_sobolev

Train on a dataset generated with ``scripts/run_data_generation.py``:
    python scripts/train_surrogate.py \\
        --dataset results/uc1_dataset.npz --block-type block5 \\
        --scaling-strategy 2 --epochs 500 --output-dir results/uc1_trained

Quick end-to-end smoke run on archived Unit Cell 1 states:
    python scripts/train_surrogate.py --quick-demo --unit-cell uc1 --epochs 80
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from fe2_surrogate.benchmarks import DATA_DIR, REPO_ROOT
from fe2_surrogate.io.mat_loader import load_testing_data, load_training_dataset
from fe2_surrogate.surrogate.training import (
    TrainingConfig,
    export_training_artifacts,
    train_constitutive_surrogate,
)


def _print_evaluation_report(metrics: dict, fd_err: float | None = None) -> None:
    print("\n" + "=" * 72)
    print("Test Set Evaluation Report (Paper Eq. 39 & Tables 3–6 Metrics)")
    print("=" * 72)
    print(f"  Samples evaluated : {metrics['n_samples']:,}   |   Trainable params: {metrics['n_params']:,}")
    print(f"  Stress S          : R^2 = {metrics['r2_S']:.6f} | Rel L2 = {metrics['rel_l2_S_pct']:.4f}% | MSE = {metrics['mse_S']:.4e}")
    if "r2_CM" in metrics:
        print(f"  Tangent dS/dC     : R^2 = {metrics['r2_CM']:.6f} | Rel L2 = {metrics['rel_l2_CM_pct']:.4f}%")
    print(
        f"  Error thresholds  : <5%: {metrics['pct_below_5']:.2f}% | "
        f"<2%: {metrics['pct_below_2']:.2f}% | <1%: {metrics['pct_below_1']:.2f}% | "
        f"<0.5%: {metrics['pct_below_05']:.2f}%"
    )
    print(
        f"  Error percentiles : 25th={metrics['p25_err_pct']:.3f}% | "
        f"median={metrics['median_err_pct']:.3f}% | 75th={metrics['p75_err_pct']:.3f}% | "
        f"max={metrics['max_err_pct']:.3f}%"
    )
    if fd_err is not None:
        print(f"  NumPy analytical vs. central FD tangent rel error : {fd_err:.3e}")
    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a finite-strain FE2 constitutive DNN surrogate (Regular MSE or Sobolev H1).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Path to MATLAB .mat (v5 or v7.3 HDF5) or .npz dataset containing C, S, CM arrays.",
    )
    parser.add_argument(
        "--quick-demo",
        action="store_true",
        help="Run a quick demonstration on archived Unit Cell testing states.",
    )
    parser.add_argument(
        "--unit-cell",
        choices=["uc1", "uc2"],
        default="uc1",
        help="Unit cell used when --quick-demo is set or when --dataset is omitted.",
    )
    parser.add_argument(
        "--test-dataset",
        type=Path,
        default=None,
        help="Optional separate testing_data.mat / .npz file for post-training evaluation.",
    )
    parser.add_argument("--block-type", choices=["block1", "block2", "block3", "block4", "block5"], default="block5")
    parser.add_argument("--num-blocks", type=int, default=3)
    parser.add_argument("--hidden-dim", type=int, default=80)
    parser.add_argument("--filters", type=int, default=32)
    parser.add_argument("--kernel-size", type=int, default=2)
    parser.add_argument("--regular", action="store_true", help="Use regular MSE loss instead of Sobolev H1 loss.")
    parser.add_argument("--scaling-strategy", type=int, choices=[1, 2], default=2)
    parser.add_argument("--lambda-p", type=float, default=8e-4, help="Sobolev derivative penalty weight (Paper Section 4.5).")
    parser.add_argument("--lambda-zero", type=float, default=0.0, help="Optional stress-free constraint weight at C=[1,0,1].")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--beta1", type=float, default=0.9, help="Adam beta1 (0.9 in paper, 0.99 in legacy TF scripts).")
    parser.add_argument("--lr-factor", type=float, default=0.9)
    parser.add_argument("--lr-patience", type=int, default=50)
    parser.add_argument("--early-stopping", type=int, default=None, help="Early stopping patience (epochs).")
    parser.add_argument("--checkpoint-every", type=int, default=50)
    parser.add_argument("--resume", type=Path, default=None, help="Resume training from a .pt checkpoint.")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Optional cap on training samples.")
    parser.add_argument("--max-eval-samples", type=int, default=None, help="Optional cap on val/test samples.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--dtype", choices=["float64", "float32"], default="float64")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "trained_surrogate")
    args = parser.parse_args()

    if args.dataset is None or args.quick_demo:
        uc_folder = "unit_cell_1_3phase" if args.unit_cell == "uc1" else "unit_cell_2_hex_flower"
        ds_path = DATA_DIR / "models" / uc_folder / "testing_data.mat"
        print(f"Using archived {args.unit_cell.upper()} dataset ({ds_path}) for quick training demo.")
        ds = load_training_dataset(ds_path, max_train_samples=args.max_train_samples)
        if args.batch_size > len(ds.C_train):
            args.batch_size = max(16, len(ds.C_train) // 4)
    else:
        ds = load_training_dataset(
            args.dataset,
            max_train_samples=args.max_train_samples,
            max_eval_samples=args.max_eval_samples,
        )

    C_test, S_test, CM_test = ds.C_test, ds.S_test, ds.CM_test
    if args.test_dataset is not None:
        if args.test_dataset.suffix == ".npz":
            tds = load_training_dataset(args.test_dataset, max_train_samples=args.max_eval_samples)
            C_test, S_test, CM_test = tds.C_train, tds.S_train, tds.CM_train
        else:
            C_test, S_test, CM_test = load_testing_data(args.test_dataset)
    elif C_test is None:
        C_test, S_test, CM_test = ds.C_train, ds.S_train, ds.CM_train

    print(
        f"Training {args.block_type} | mode={'Regular MSE' if args.regular else f'Sobolev H1 (Strategy {args.scaling_strategy}, lambda_p={args.lambda_p})'} | "
        f"train={len(ds.C_train):,}, val={'auto 10%' if ds.C_val is None else f'{len(ds.C_val):,}'}, "
        f"test={len(C_test):,} | dtype={args.dtype} | device={args.device}"
    )

    cfg = TrainingConfig(
        block_type=args.block_type,
        num_blocks=args.num_blocks,
        hidden_dim=args.hidden_dim,
        num_filters=args.filters,
        kernel_size=args.kernel_size,
        sobolev=not args.regular,
        scaling_strategy=args.scaling_strategy,
        lambda_p=args.lambda_p,
        lambda_zero=args.lambda_zero,
        lr=args.lr,
        betas=(args.beta1, 0.999),
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr_factor=args.lr_factor,
        lr_patience=args.lr_patience,
        early_stopping_patience=args.early_stopping,
        checkpoint_dir=str(args.output_dir),
        checkpoint_every=args.checkpoint_every,
        resume_from=str(args.resume) if args.resume is not None else None,
        dtype=args.dtype,
        seed=args.seed,
        device=args.device,
    )

    res = train_constitutive_surrogate(
        ds.C_train,
        ds.S_train,
        ds.CM_train,
        C_val=ds.C_val,
        S_val=ds.S_val,
        CM_val=ds.CM_val,
        config=cfg,
        verbose=True,
    )

    summary = export_training_artifacts(
        res,
        output_dir=args.output_dir,
        C_test=C_test,
        S_test=S_test,
        CM_test=CM_test,
        save_plots=not args.no_plots,
    )

    if "metrics" in summary:
        _print_evaluation_report(summary["metrics"], fd_err=summary.get("fd_tangent_rel_err"))

    print(
        f"Finished in {res.elapsed_seconds:.2f}s (best epoch={res.best_epoch}, "
        f"best val_loss={res.best_val_loss:.4e}). Artifacts saved to: {args.output_dir}"
    )
    if summary["numpy_exported"]:
        print(f"  Ready for FE2 solver: {args.output_dir / 'weights.mat'} & {args.output_dir / 'norm_stat.mat'}")


if __name__ == "__main__":
    main()
